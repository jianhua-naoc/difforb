"""Weak-reference site-state cache for orbit determination."""

from __future__ import annotations

import hashlib
from typing import ClassVar
from weakref import WeakKeyDictionary

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from difforb.astrometry.data import ObservationData
from difforb.body.ephbody import EphemerisBody
from difforb.body.site import Site
from difforb.core.batch import BatchableObject
from difforb.core.constants import DAY_S
from difforb.core.state.frame import BCRS, GCRS, Frame
from difforb.core.state.state import State
from difforb.core.time.tdb import tt_to_tdb
from difforb.core.time.timedelta import TimeDelta
from difforb.core.time.timescale import TDBView, Time
from difforb.core.time.ut1 import tt_to_ut1
from difforb.core.time.utils import ut1_fraction
from difforb.report.text import build_repr

jax.config.update("jax_enable_x64", True)

# Local Chebyshev approximation window around each radar receive epoch:
# 0.25 days covers round-trip light time out to ~21.6 au; 15 nodes achieves
# ~2e-16 au BCRS position accuracy and ~2e-6 Hz X-band Doppler accuracy.
_RADAR_CHEB_NODES = 15
_RADAR_WINDOW_BACK_DAYS = 0.25
_RADAR_WINDOW_FWD_DAYS = 0.02
_RADAR_CHEB_K = np.arange(_RADAR_CHEB_NODES, dtype=np.float64)
_RADAR_CHEB_THETA = np.pi * (2.0 * _RADAR_CHEB_K + 1.0) / (2.0 * _RADAR_CHEB_NODES)
_RADAR_CHEB_U = np.cos(_RADAR_CHEB_THETA)
_RADAR_CHEB_COS = np.cos(np.outer(_RADAR_CHEB_K, _RADAR_CHEB_THETA))


def _chebyshev_fit_batch(values: np.ndarray) -> Array:
    """Fit degree-(N-1) Chebyshev coefficients (high-to-low) along axis 1 of ``(M, N, ...)``."""
    coeffs = (2.0 / _RADAR_CHEB_NODES) * np.einsum("jn,mn...->mj...", _RADAR_CHEB_COS, values)
    coeffs[:, 0] *= 0.5
    return jnp.asarray(coeffs[:, ::-1], dtype=jnp.float64)


def _eval_clenshaw(u: Array, coeffs_hi_to_lo: Array) -> Array:
    """Evaluate a Chebyshev polynomial stored high-to-low via Clenshaw recurrence."""
    two_u = 2.0 * u

    def _body(carry, ck):
        b1, b2 = carry
        return (ck + two_u * b1 - b2, b1), None

    zero = jnp.zeros_like(coeffs_hi_to_lo[0])
    (b1, b2), _ = jax.lax.scan(_body, (zero, zero), coeffs_hi_to_lo[:-1])
    return coeffs_hi_to_lo[-1] + u * b1 - b2


class PrecomputedSite(BatchableObject):
    """Precomputed BCRS observer states exposed through the ``Site.state`` interface."""

    bcrs_state: State

    def state(
        self, t_obs: Time, frame: Frame = BCRS, *,
        sun: EphemerisBody | None = None, earth: EphemerisBody | None = None, grid: bool = False,
    ) -> State:
        """Return precomputed BCRS state so ``.to(BCRS)`` in light-time reduction short-circuits."""
        return self.bcrs_state

    def _tdb_to_tdb_view(self, tdb_jd1: Array, tdb_jd2: Array, template_time: Time) -> TDBView:
        """Build a ``TDBView`` directly without running iterative ``TDB -> TT`` inversion."""
        return TDBView(tdb_jd1, tdb_jd2, template_time)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.bcrs_state.shape

    def __repr__(self) -> str:
        return build_repr(self.__class__.__name__, [("shape", str(self.shape))])


class _CachedGCRSState(State):
    """GCRS site state carrying its precomputed BCRS counterpart so ``.to(BCRS)`` short-circuits."""

    bcrs_state: State

    def __init__(self, tdb: TDBView, gcrs_pos: Array, gcrs_vel: Array, bcrs_state: State) -> None:
        super().__init__(tdb=tdb, pos=gcrs_pos, vel=gcrs_vel, frame=GCRS)
        self.bcrs_state = bcrs_state

    def to(
        self,
        frame: Frame,
        *,
        sun: EphemerisBody | None = None,
        earth: EphemerisBody | None = None,
    ) -> State:
        if frame == BCRS:
            return self.bcrs_state
        if frame == GCRS:
            return State(tdb=self.tdb, pos=self.pos, vel=self.vel, frame=GCRS)
        return self.bcrs_state.to(frame, sun=sun, earth=earth)


def _concat_sites(sites: list[Site]) -> Site:
    """Concatenate 1-D :class:`Site` batches along axis 0 for a single ``Site.state`` call."""
    return Site(
        kind_ids=jnp.concatenate([s.kind_ids for s in sites], axis=0),
        itrs_pos=jnp.concatenate([s.itrs_pos for s in sites], axis=0),
        itrs_lon=jnp.concatenate([s.itrs_lon for s in sites], axis=0),
        gcrs_pos=jnp.concatenate([s.gcrs_pos for s in sites], axis=0),
        gcrs_vel=jnp.concatenate([s.gcrs_vel for s in sites], axis=0),
    )


class PrecomputedRadarSite(BatchableObject):
    """Ground radar site with precomputed local Chebyshev BCRS/GCRS state and ``TDB-TT`` tables.

    Replaces Earth rotation (IAU 2006/2000A, EOP polar motion, ERA/UT1), Fairhead-Bretagnon
    ``TT -> TDB``, Earth SPK, and ``GCRS -> BCRS`` transforms inside light-time iterations with
    compact Clenshaw evaluations over ``[t_rec - 0.25d, t_rec + 0.02d]``.
    """

    tt_jd1: Float[Array, "..."]
    mid_tt_jd2: Float[Array, "..."]
    half_span: Float[Array, "..."]
    bcrs_pos_offset: Float[Array, "... 3"]
    c_state: Float[Array, "... N 9"]
    c_dtdb_sec: Float[Array, "... N"]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.tt_jd1.shape

    def _scaled_u(self, tt_jd1: Array, tt_jd2: Array) -> Array:
        dt2 = (tt_jd1 - self.tt_jd1) + tt_jd2
        return (dt2 - self.mid_tt_jd2) / self.half_span

    def state(
        self,
        t: Time,
        frame: Frame = GCRS,
        *,
        sun: EphemerisBody | None = None,
        earth: EphemerisBody | None = None,
        grid: bool = False,
    ) -> State:
        """Evaluate GCRS/BCRS radar site state using cached local Chebyshev tables."""
        u = self._scaled_u(t._tt_jd1, t._tt_jd2)
        packed = _eval_clenshaw(u, self.c_state)
        dtdb_sec = _eval_clenshaw(u, self.c_dtdb_sec)
        tdb = TDBView(t._tt_jd1, t._tt_jd2 + dtdb_sec / DAY_S, t)
        bcrs_state = State(tdb=tdb, pos=self.bcrs_pos_offset + packed[:3], vel=packed[3:6], frame=BCRS)
        if frame == BCRS:
            return bcrs_state
        if frame == GCRS:
            return _CachedGCRSState(tdb=tdb, gcrs_pos=packed[6:9], gcrs_vel=jnp.zeros_like(packed[6:9]), bcrs_state=bcrs_state)
        return bcrs_state.to(frame, sun=sun, earth=earth)

    def _tdb_to_tdb_view(self, tdb_jd1: Array, tdb_jd2: Array, template_time: Time) -> TDBView:
        """Invert ``TDB -> TT`` in two Clenshaw evaluations without tracing ``tdb_to_tt``."""
        dtdb0 = _eval_clenshaw(self._scaled_u(tdb_jd1, tdb_jd2), self.c_dtdb_sec) / DAY_S
        tt_jd2_est = tdb_jd2 - dtdb0
        dtdb1 = _eval_clenshaw(self._scaled_u(tdb_jd1, tt_jd2_est), self.c_dtdb_sec) / DAY_S
        tt_jd2 = tdb_jd2 - dtdb1
        t_tt = eqx.tree_at(lambda tm: (tm._tt_jd1, tm._tt_jd2), template_time, (tdb_jd1, tt_jd2))
        return TDBView(tdb_jd1, tdb_jd2, t_tt)

    @classmethod
    def _build_nodes(cls, radar_t: Time) -> tuple[np.ndarray, np.ndarray, np.ndarray, Array, Array]:
        num_rad = int(radar_t.shape[0])
        tt1 = np.asarray(radar_t._tt_jd1, dtype=np.float64)
        tt2 = np.asarray(radar_t._tt_jd2, dtype=np.float64)
        lo = tt2 - _RADAR_WINDOW_BACK_DAYS
        hi = tt2 + _RADAR_WINDOW_FWD_DAYS
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        nodes_tt2 = mid[:, None] + half[:, None] * _RADAR_CHEB_U[None, :]
        nodes_tt1 = np.broadcast_to(tt1[:, None], (num_rad, _RADAR_CHEB_NODES))
        flat_tt1 = jnp.asarray(nodes_tt1.reshape(-1), dtype=jnp.float64)
        flat_tt2 = jnp.asarray(nodes_tt2.reshape(-1), dtype=jnp.float64)
        return tt1, mid, half, flat_tt1, flat_tt2

    @classmethod
    def _from_evaluated_states(
        cls,
        *,
        num_rad: int,
        tt1: np.ndarray,
        mid: np.ndarray,
        half: np.ndarray,
        flat_tt1: Array,
        flat_tt2: Array,
        radar_t: Time,
        site_flat: Site,
        st_gcrs_pos: Array,
        st_bcrs_pos: Array,
        st_bcrs_vel: Array,
        ufrac: Array,
    ) -> "PrecomputedRadarSite":
        b_pos = np.asarray(st_bcrs_pos, dtype=np.float64).reshape(num_rad, _RADAR_CHEB_NODES, 3)
        b_vel = np.asarray(st_bcrs_vel, dtype=np.float64).reshape(num_rad, _RADAR_CHEB_NODES, 3)
        g_pos = np.asarray(st_gcrs_pos, dtype=np.float64).reshape(num_rad, _RADAR_CHEB_NODES, 3)
        b_offset = np.mean(b_pos, axis=1)
        packed = np.concatenate([b_pos - b_offset[:, None, :], b_vel, g_pos], axis=-1)

        flat_tt_sum = flat_tt1 + flat_tt2
        zero_jd2 = jnp.zeros_like(flat_tt_sum)
        lon = site_flat.itrs_lon
        u_km = jnp.linalg.norm(site_flat.itrs_pos[..., :2], axis=-1) / 1000.0
        v_km = site_flat.itrs_pos[..., 2] / 1000.0
        _, delta_days = tt_to_tdb(lon, u_km, v_km, flat_tt_sum, zero_jd2, ufrac)
        dtdb_sec = np.asarray(delta_days * DAY_S, dtype=np.float64).reshape(num_rad, _RADAR_CHEB_NODES)

        return cls(
            tt_jd1=jnp.asarray(tt1, dtype=jnp.float64),
            mid_tt_jd2=jnp.asarray(mid, dtype=jnp.float64),
            half_span=jnp.asarray(half, dtype=jnp.float64),
            bcrs_pos_offset=jnp.asarray(b_offset, dtype=jnp.float64),
            c_state=_chebyshev_fit_batch(packed),
            c_dtdb_sec=_chebyshev_fit_batch(dtdb_sec),
        )

    @classmethod
    def build_pair(
        cls,
        radar_t: Time,
        rx_site: Site,
        tx_site: Site,
        earth: EphemerisBody,
        *,
        precomputed_gcrs_pos: tuple[Array, Array] | None = None,
        precomputed_bcrs_pv: tuple[tuple[Array, Array], tuple[Array, Array]] | None = None,
    ) -> tuple["PrecomputedRadarSite", "PrecomputedRadarSite"]:
        """Build local Chebyshev proxies for radar receive and transmit ground sites."""
        num_rad = int(radar_t.shape[0])
        tt1, mid, half, flat_tt1, flat_tt2 = cls._build_nodes(radar_t)
        ut1_1, ut1_2 = tt_to_ut1(flat_tt1, flat_tt2, radar_t.eop)
        ufrac = ut1_fraction(ut1_1, ut1_2)
        repeat_idx = np.repeat(np.arange(num_rad), _RADAR_CHEB_NODES)
        same_site = bool(np.array_equal(np.asarray(rx_site.itrs_pos), np.asarray(tx_site.itrs_pos)))
        rx_flat = rx_site[repeat_idx]

        if precomputed_gcrs_pos is not None and precomputed_bcrs_pv is not None:
            rx_g_pos, tx_g_pos = precomputed_gcrs_pos
            (rx_b_pos, rx_b_vel), (tx_b_pos, tx_b_vel) = precomputed_bcrs_pv
        else:
            t_nodes = Time.from_tt_jd(flat_tt1, flat_tt2, eop=radar_t.eop, gregorian_start=radar_t.gregorian_start)
            if same_site:
                st_gcrs = rx_flat.state(t_nodes, frame=GCRS)
                st_bcrs = st_gcrs.to(BCRS, earth=earth)
                rx_g_pos = tx_g_pos = st_gcrs.pos
                rx_b_pos = tx_b_pos = st_bcrs.pos
                rx_b_vel = tx_b_vel = st_bcrs.vel
            else:
                tx_flat = tx_site[repeat_idx]
                both_sites = _concat_sites([rx_flat, tx_flat])
                both_t = Time.from_tt_jd(
                    jnp.concatenate([flat_tt1, flat_tt1], axis=0),
                    jnp.concatenate([flat_tt2, flat_tt2], axis=0),
                    eop=radar_t.eop,
                    gregorian_start=radar_t.gregorian_start,
                )
                st_gcrs = both_sites.state(both_t, frame=GCRS)
                st_bcrs = st_gcrs.to(BCRS, earth=earth)
                m = num_rad * _RADAR_CHEB_NODES
                rx_g_pos, tx_g_pos = st_gcrs.pos[:m], st_gcrs.pos[m:]
                rx_b_pos, tx_b_pos = st_bcrs.pos[:m], st_bcrs.pos[m:]
                rx_b_vel, tx_b_vel = st_bcrs.vel[:m], st_bcrs.vel[m:]

        rx_proxy = cls._from_evaluated_states(
            num_rad=num_rad, tt1=tt1, mid=mid, half=half, flat_tt1=flat_tt1, flat_tt2=flat_tt2,
            radar_t=radar_t, site_flat=rx_flat, st_gcrs_pos=rx_g_pos,
            st_bcrs_pos=rx_b_pos, st_bcrs_vel=rx_b_vel, ufrac=ufrac,
        )
        if same_site:
            return rx_proxy, rx_proxy
        tx_flat = tx_site[repeat_idx]
        tx_proxy = cls._from_evaluated_states(
            num_rad=num_rad, tt1=tt1, mid=mid, half=half, flat_tt1=flat_tt1, flat_tt2=flat_tt2,
            radar_t=radar_t, site_flat=tx_flat, st_gcrs_pos=tx_g_pos,
            st_bcrs_pos=tx_b_pos, st_bcrs_vel=tx_b_vel, ufrac=ufrac,
        )
        return rx_proxy, tx_proxy

    def __repr__(self) -> str:
        return build_repr(self.__class__.__name__, [("shape", str(self.shape))])


class SiteCache(eqx.Module):
    """Cached geometric observer states and observation metadata for one dataset."""

    _cache: ClassVar[WeakKeyDictionary[ObservationData, dict[tuple[tuple, tuple, bytes | None], SiteCache]]] = (
        WeakKeyDictionary()
    )

    t_start: TDBView
    t_end: TDBView
    optical_t: Time
    optical_rx: PrecomputedSite
    optical_photocenter_mask: Bool[Array, "N_optical"]
    radar_t: Time
    radar_rx: Site | PrecomputedRadarSite
    radar_tx: Site | PrecomputedRadarSite
    radar_tx_freq: Float[Array, "N_radar"]
    radar_types: Int[Array, "N_radar"]
    sun: EphemerisBody
    earth: EphemerisBody

    @staticmethod
    def _time_bias_digest(optical_time_bias: np.ndarray | None) -> bytes | None:
        if optical_time_bias is None:
            return None
        arr = np.ascontiguousarray(np.asarray(optical_time_bias, dtype=np.float64))
        if arr.size == 0 or not np.any(arr != 0.0):
            return None
        return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()

    @staticmethod
    def _ephemeris_key(body: EphemerisBody) -> tuple[int, str, float]:
        eph = getattr(body, "eph", None)
        eph_id = id(eph) if eph is not None else id(body)
        return (eph_id, str(getattr(body, "name", "")), float(getattr(body, "gm", 0.0)))

    @classmethod
    def get_or_build(
        cls,
        observations: ObservationData,
        *,
        sun: EphemerisBody,
        earth: EphemerisBody,
        optical_time_bias: np.ndarray | None = None,
    ) -> SiteCache:
        """Return a cached :class:`SiteCache` for ``observations`` or build one on cache miss."""
        key = (cls._ephemeris_key(sun), cls._ephemeris_key(earth), cls._time_bias_digest(optical_time_bias))
        bucket = cls._cache.setdefault(observations, {})
        if key not in bucket:
            bucket[key] = cls._build(observations, sun=sun, earth=earth, optical_time_bias=optical_time_bias)
        return bucket[key]

    @classmethod
    def _build(
        cls,
        observations: ObservationData,
        *,
        sun: EphemerisBody,
        earth: EphemerisBody,
        optical_time_bias: np.ndarray | None = None,
    ) -> SiteCache:
        optical, radar = observations.optical, observations.radar
        optical_t = optical.t
        if optical_time_bias is not None and len(optical) > 0:
            time_bias_s = np.asarray(optical_time_bias, dtype=float)
            if np.any(time_bias_s != 0.0):
                optical_t = optical_t - TimeDelta.from_seconds(time_bias_s)

        opt_sites = Site.from_code(optical.rx_codes)
        raw_radar_rx = Site.from_code(radar.rx_codes).require_ground()
        raw_radar_tx = Site.from_code(radar.tx_codes).require_ground()
        n_opt = len(optical)
        n_rad = len(radar)

        if (
            n_opt > 0
            and n_rad > 0
            and optical_t.eop is radar.t.eop
            and float(optical_t.gregorian_start) == float(radar.t.gregorian_start)
        ):
            # Batch optical epochs and radar Chebyshev nodes into one Site.state call so
            # XLA compiles Site.state / State.to only once during ObservationPredictor.build.
            _, _, _, flat_tt1, flat_tt2 = PrecomputedRadarSite._build_nodes(radar.t)
            repeat_idx = np.repeat(np.arange(n_rad), _RADAR_CHEB_NODES)
            same_site = bool(np.array_equal(np.asarray(raw_radar_rx.itrs_pos), np.asarray(raw_radar_tx.itrs_pos)))
            m = n_rad * _RADAR_CHEB_NODES
            site_parts = [opt_sites, raw_radar_rx[repeat_idx]]
            tt1_parts = [optical_t._tt_jd1, flat_tt1]
            tt2_parts = [optical_t._tt_jd2, flat_tt2]
            if not same_site:
                site_parts.append(raw_radar_tx[repeat_idx])
                tt1_parts.append(flat_tt1)
                tt2_parts.append(flat_tt2)
            all_t = Time.from_tt_jd(
                jnp.concatenate(tt1_parts, axis=0),
                jnp.concatenate(tt2_parts, axis=0),
                eop=optical_t.eop,
                gregorian_start=optical_t.gregorian_start,
            )
            all_gcrs = _concat_sites(site_parts).state(all_t, frame=GCRS)
            all_bcrs = all_gcrs.to(BCRS, earth=earth)
            opt_tdb = TDBView(all_bcrs.tdb.jd1[:n_opt], all_bcrs.tdb.jd2[:n_opt], optical_t)
            optical_rx = PrecomputedSite(
                State(tdb=opt_tdb, pos=all_bcrs.pos[:n_opt], vel=all_bcrs.vel[:n_opt], frame=BCRS)
            )
            rx_sl = slice(n_opt, n_opt + m)
            tx_sl = rx_sl if same_site else slice(n_opt + m, n_opt + 2 * m)
            radar_rx, radar_tx = PrecomputedRadarSite.build_pair(
                radar.t,
                raw_radar_rx,
                raw_radar_tx,
                earth,
                precomputed_gcrs_pos=(all_gcrs.pos[rx_sl], all_gcrs.pos[tx_sl]),
                precomputed_bcrs_pv=(
                    (all_bcrs.pos[rx_sl], all_bcrs.vel[rx_sl]),
                    (all_bcrs.pos[tx_sl], all_bcrs.vel[tx_sl]),
                ),
            )
        else:
            optical_rx = PrecomputedSite(opt_sites.state(optical_t, frame=BCRS, earth=earth))
            if n_rad > 0:
                radar_rx, radar_tx = PrecomputedRadarSite.build_pair(radar.t, raw_radar_rx, raw_radar_tx, earth)
            else:
                radar_rx, radar_tx = raw_radar_rx, raw_radar_tx

        return cls(
            t_start=observations.t_start.tdb(),
            t_end=observations.t_end.tdb(),
            optical_t=optical_t,
            optical_rx=optical_rx,
            optical_photocenter_mask=jnp.asarray(np.array(["e" not in str(c) for c in optical.note_codes], dtype=bool)),
            radar_t=radar.t,
            radar_rx=radar_rx,
            radar_tx=radar_tx,
            radar_tx_freq=jnp.asarray(radar.tx_freq, dtype=jnp.float64),
            radar_types=jnp.where(radar.is_delay, 0, 1),
            sun=sun,
            earth=earth,
        )

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_optical", str(self.optical_rx.shape[0])), ("num_radar", str(self.radar_types.shape[0]))],
        )
