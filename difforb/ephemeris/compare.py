"""Read-only multi-trajectory ephemeris comparison utility."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd

from difforb.astrometry.reduction.refraction import WeatherParams
from difforb.body.ephbody import EphemerisBody
from difforb.body.site import Site
from difforb.core.constants import AU_KM, DAY_S
from difforb.core.time.timescale import TDBView, Time
from difforb.core.validate import validate_timeview
from difforb.ephemeris.generator import EphemerisGenerator
from difforb.report.text import build_repr


def _as_tdb_view(epoch: Time | TDBView, name: str) -> TDBView:
    if isinstance(epoch, TDBView):
        return epoch
    if isinstance(epoch, Time):
        return epoch.tdb()
    raise TypeError(f"`{name}` must be a Time or TDBView, got {type(epoch).__name__}.")


def _as_scalar_tdb(epoch: Time | TDBView, name: str) -> TDBView:
    tdb = _as_tdb_view(epoch, name)
    if tdb.shape != ():
        raise ValueError(f"`{name}` must be a scalar epoch, got shape {tdb.shape}.")
    return tdb


def _validate_scalar_tdb_span(t_start: Time | TDBView, t_end: Time | TDBView) -> tuple[TDBView, TDBView]:
    start_tdb = _as_scalar_tdb(t_start, "t_start")
    end_tdb = _as_scalar_tdb(t_end, "t_end")
    if _time_diff_seconds(
        float(end_tdb.jd1), float(end_tdb.jd2), float(start_tdb.jd1), float(start_tdb.jd2),
    ) <= 0.0:
        raise ValueError("`t_start` must be strictly earlier than `t_end`.")
    return start_tdb, end_tdb


def _as_scalar_site(site: Site | str, name: str) -> Site:
    site_obj = Site.from_code(site) if isinstance(site, str) else site
    if not isinstance(site_obj, Site):
        raise TypeError(f"`{name}` must be a Site or observatory code string, got {type(site).__name__}.")
    if site_obj.shape != ():
        raise ValueError(f"`{name}` must be a scalar Site, got shape {site_obj.shape}.")
    return site_obj


def _as_body(body: EphemerisBody | str) -> EphemerisBody:
    if isinstance(body, str):
        return EphemerisBody(body)
    if not isinstance(body, EphemerisBody):
        raise TypeError(f"`center` must be an EphemerisBody or body name string, got {type(body).__name__}.")
    return body


def _wrap_angle_deg(delta_deg: float) -> float:
    return float((delta_deg + 180.0) % 360.0 - 180.0)


def _angular_offsets_arcsec(
    lon_deg: float,
    lat_deg: float,
    ref_lon_deg: float,
    ref_lat_deg: float,
    *,
    is_reference: bool = False,
) -> tuple[float, float, float]:
    """Compute wrapped (dlon*cos(lat_ref), dlat, spherical separation) in arcsec."""
    if not (
        np.isfinite(lon_deg)
        and np.isfinite(lat_deg)
        and np.isfinite(ref_lon_deg)
        and np.isfinite(ref_lat_deg)
    ):
        return float("nan"), float("nan"), float("nan")
    if is_reference:
        return 0.0, 0.0, 0.0

    dlon_deg = _wrap_angle_deg(lon_deg - ref_lon_deg)
    dlat_deg = lat_deg - ref_lat_deg
    cos_lat = float(np.cos(np.deg2rad(lat_deg)))
    cos_ref_lat = float(np.cos(np.deg2rad(ref_lat_deg)))
    d_lon_arcsec = float(dlon_deg * cos_ref_lat * 3600.0)
    d_lat_arcsec = float(dlat_deg * 3600.0)

    sin_dlat = float(np.sin(0.5 * np.deg2rad(dlat_deg)))
    sin_dlon = float(np.sin(0.5 * np.deg2rad(dlon_deg)))
    hav = min(max(sin_dlat * sin_dlat + cos_lat * cos_ref_lat * sin_dlon * sin_dlon, 0.0), 1.0)
    d_sep_arcsec = float(np.rad2deg(2.0 * np.arctan2(np.sqrt(hav), np.sqrt(1.0 - hav))) * 3600.0)
    return d_lon_arcsec, d_lat_arcsec, d_sep_arcsec


def _match_events_to_reference(events_jd: np.ndarray, ref_jd: np.ndarray) -> list[int | None]:
    """Greedily match each event epoch 1-to-1 to the nearest reference event epoch."""
    n_ev, n_ref = int(events_jd.size), int(ref_jd.size)
    matches: list[int | None] = [None] * n_ev
    if n_ev == 0 or n_ref == 0:
        return matches

    pairs = sorted(
        (abs(float(events_jd[i] - ref_jd[j])), i, j)
        for i in range(n_ev)
        for j in range(n_ref)
    )
    used_ev: set[int] = set()
    used_ref: set[int] = set()
    for _, i, j in pairs:
        if i not in used_ev and j not in used_ref:
            matches[i] = j
            used_ev.add(i)
            used_ref.add(j)
    return matches


def _time_diff_seconds(jd1: float, jd2: float, ref_jd1: float, ref_jd2: float) -> float:
    return float(((jd1 - ref_jd1) + (jd2 - ref_jd2)) * float(DAY_S))


def _iso_array(time_obj: Time | TDBView) -> np.ndarray:
    iso = time_obj.iso_string if isinstance(time_obj, TDBView) else time_obj.ut.iso_string
    return np.asarray(iso, dtype=str).reshape(-1)


class EphemerisComparison(Mapping[str, EphemerisGenerator]):
    """Side-by-side comparison of multiple :class:`EphemerisGenerator` objects.

    Mirrors the 6 query methods of :class:`EphemerisGenerator` across labeled
    trajectories and returns :class:`pandas.DataFrame` tables containing each
    trajectory's predictions together with shifts relative to ``reference``.

    Parameters
    ----------
    generators : Mapping[str, EphemerisGenerator]
        Non-empty mapping from trajectory labels to scalar-target
        :class:`EphemerisGenerator` instances.
    reference : str, optional
        Label of the reference generator used as the zero baseline for all
        ``delta_*`` columns. Defaults to the first key in ``generators``.
    """

    def __init__(
        self,
        generators: Mapping[str, EphemerisGenerator],
        *,
        reference: str | None = None,
    ) -> None:
        if not generators:
            raise ValueError("`generators` must contain at least one labeled EphemerisGenerator.")
        for label, gen in generators.items():
            if not isinstance(gen, EphemerisGenerator):
                raise TypeError(f"Entry {label!r} must be an EphemerisGenerator, got {type(gen).__name__}.")
            if gen.target.shape != ():
                raise ValueError(
                    f"Entry {label!r} must wrap a scalar-target SmallBody, got shape {gen.target.shape}."
                )

        self._generators: dict[str, EphemerisGenerator] = dict(generators)
        if reference is not None and reference not in self._generators:
            raise KeyError(
                f"Reference label {reference!r} not found in generators: {list(self._generators)}."
            )
        self.reference_label = reference if reference is not None else next(iter(self._generators))

    def __len__(self) -> int:
        return len(self._generators)

    def __getitem__(self, label: str) -> EphemerisGenerator:
        return self._generators[label]

    def __iter__(self) -> Iterator[str]:
        return iter(self._generators)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return comparison trajectory labels in insertion order."""
        return tuple(self._generators.keys())

    @property
    def reference(self) -> EphemerisGenerator:
        """Return the reference :class:`EphemerisGenerator`."""
        return self._generators[self.reference_label]

    def optical_table(
        self,
        t_obs: Time,
        observer: Site | str,
        apply_refraction: bool = False,
        weather: WeatherParams = WeatherParams(),
        *,
        reduction: Literal["astrometric", "apparent"] = "astrometric",
    ) -> pd.DataFrame:
        """Compare optical astrometry, pointing, and range relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.optical_table` over every labeled
        trajectory.

        Parameters
        ----------
        t_obs : Time
            Observation epochs at the observer (``t_iso`` is formatted in UT).
        observer : Site or str
            Scalar observing site or MPC observatory code (for example
            ``Site.from_code("327")`` or ``"500"`` for the geocenter).
        apply_refraction : bool, default=False
            If ``True``, apply atmospheric refraction for ground observers to
            apparent coordinates and azimuth/elevation.
        weather : WeatherParams, default=WeatherParams()
            Weather model used by the refraction correction.
        reduction : {"astrometric", "apparent"}, default="astrometric"
            Reduction level reported in ``ra_deg`` and ``dec_deg``.

        Returns
        -------
        pandas.DataFrame
            Predicted ``ra_deg``, ``dec_deg``, topocentric ``azimuth_deg`` /
            ``elevation_deg``, and observer distance ``range_au``, together
            with shifts relative to ``reference``.
        """
        validate_timeview(t_obs, Time, "t_obs")
        if reduction not in ("astrometric", "apparent"):
            raise ValueError(f"`reduction` must be 'astrometric' or 'apparent', got {reduction!r}.")
        obs_site = _as_scalar_site(observer, "observer")

        t_jds = np.asarray(t_obs.tdb().jd, dtype=float).reshape(-1)
        columns = [
            "t_iso", "label",
            "ra_deg", "delta_ra_arcsec", "dec_deg", "delta_dec_arcsec", "delta_sky_arcsec",
            "azimuth_deg", "elevation_deg", "delta_pointing_arcsec",
            "range_au", "delta_range_km",
        ]
        if t_jds.size == 0:
            return pd.DataFrame(columns=columns)

        t_iso = _iso_array(t_obs)
        predictions = {}
        for label, eph in self._generators.items():
            tbl = eph.optical_table(
                t_obs, observer=obs_site, apply_refraction=apply_refraction, weather=weather,
            )
            ra = tbl.apparent_ra if reduction == "apparent" else tbl.astrometric_ra
            dec = tbl.apparent_dec if reduction == "apparent" else tbl.astrometric_dec
            predictions[label] = (
                np.asarray(ra, dtype=float).reshape(-1),
                np.asarray(dec, dtype=float).reshape(-1),
                np.asarray(tbl.azimuth, dtype=float).reshape(-1),
                np.asarray(tbl.elevation, dtype=float).reshape(-1),
                np.asarray(tbl.delta, dtype=float).reshape(-1),
            )

        ref_ra, ref_dec, ref_az, ref_el, ref_delta = predictions[self.reference_label]
        records = []
        for i in range(t_jds.size):
            for label, (ra, dec, az, el, delta) in predictions.items():
                is_ref = label == self.reference_label
                d_ra, d_dec, d_sky = _angular_offsets_arcsec(
                    float(ra[i]), float(dec[i]), float(ref_ra[i]), float(ref_dec[i]), is_reference=is_ref,
                )
                _, _, d_pt = _angular_offsets_arcsec(
                    float(az[i]), float(el[i]), float(ref_az[i]), float(ref_el[i]), is_reference=is_ref,
                )
                d_rng = 0.0 if is_ref else float((delta[i] - ref_delta[i]) * float(AU_KM))
                records.append({
                    "t_iso": str(t_iso[i]),
                    "label": label,
                    "ra_deg": float(ra[i]),
                    "delta_ra_arcsec": d_ra,
                    "dec_deg": float(dec[i]),
                    "delta_dec_arcsec": d_dec,
                    "delta_sky_arcsec": d_sky,
                    "azimuth_deg": float(az[i]),
                    "elevation_deg": float(el[i]),
                    "delta_pointing_arcsec": d_pt,
                    "range_au": float(delta[i]),
                    "delta_range_km": d_rng,
                })
        return pd.DataFrame(records, columns=columns)

    def radar_table(
        self,
        t: Time,
        rx: Site | str,
        tx: Site | str | None = None,
        tx_freq: float = 0.0,
        epoch_at: Literal["receive", "transmit"] = "receive",
    ) -> pd.DataFrame:
        """Compare radar delay, Doppler shift, and tx/rx pointing relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.radar_table` over every labeled
        trajectory.

        Parameters
        ----------
        t : Time
            Reference epochs (``t_iso`` is formatted in UT). Interpreted as
            receive epochs at ``rx`` when ``epoch_at="receive"``, or transmit
            epochs at ``tx`` when ``epoch_at="transmit"``.
        rx : Site or str
            Scalar receiver radar site or MPC code.
        tx : Site or str, optional
            Scalar transmitter radar site or MPC code. Defaults to ``rx``
            (monostatic).
        tx_freq : float, default=0.0
            Scalar transmitter carrier frequency in ``Hz``.
        epoch_at : {"receive", "transmit"}, default="receive"
            Signal-path endpoint represented by ``t``.

        Returns
        -------
        pandas.DataFrame
            Predicted ``delay_us``, ``doppler_hz``, transmitter and receiver
            azimuth/elevation pointing in degrees, and shifts relative to
            ``reference``.
        """
        validate_timeview(t, Time, "t")
        if epoch_at not in ("receive", "transmit"):
            raise ValueError(f"`epoch_at` must be 'receive' or 'transmit', got {epoch_at!r}.")
        rx_site = _as_scalar_site(rx, "rx")
        tx_site = rx_site if tx is None else _as_scalar_site(tx, "tx")
        freq = jnp.asarray(tx_freq, dtype=jnp.float64)
        if freq.shape != ():
            raise ValueError(f"`tx_freq` must be a scalar frequency in Hz, got shape {freq.shape}.")

        t_jds = np.asarray(t.tdb().jd, dtype=float).reshape(-1)
        columns = [
            "t_iso", "label",
            "delay_us", "delta_delay_us", "doppler_hz", "delta_doppler_hz",
            "tx_azimuth_deg", "tx_elevation_deg", "delta_tx_pointing_arcsec",
            "rx_azimuth_deg", "rx_elevation_deg", "delta_rx_pointing_arcsec",
        ]
        if t_jds.size == 0:
            return pd.DataFrame(columns=columns)

        t_iso = _iso_array(t)
        predictions = {}
        for label, eph in self._generators.items():
            tbl = eph.radar_table(t, rx=rx_site, tx=tx_site, tx_freq=freq, epoch_at=epoch_at)
            predictions[label] = (
                np.asarray(tbl.radar_delay, dtype=float).reshape(-1),
                np.asarray(tbl.radar_doppler, dtype=float).reshape(-1),
                np.asarray(tbl.tx_azimuth, dtype=float).reshape(-1),
                np.asarray(tbl.tx_elevation, dtype=float).reshape(-1),
                np.asarray(tbl.rx_azimuth, dtype=float).reshape(-1),
                np.asarray(tbl.rx_elevation, dtype=float).reshape(-1),
            )

        ref_delay, ref_doppler, ref_tx_az, ref_tx_el, ref_rx_az, ref_rx_el = predictions[self.reference_label]
        records = []
        for i in range(t_jds.size):
            for label, (delay, doppler, tx_az, tx_el, rx_az, rx_el) in predictions.items():
                is_ref = label == self.reference_label
                _, _, d_tx_pt = _angular_offsets_arcsec(
                    float(tx_az[i]), float(tx_el[i]), float(ref_tx_az[i]), float(ref_tx_el[i]), is_reference=is_ref,
                )
                _, _, d_rx_pt = _angular_offsets_arcsec(
                    float(rx_az[i]), float(rx_el[i]), float(ref_rx_az[i]), float(ref_rx_el[i]), is_reference=is_ref,
                )
                records.append({
                    "t_iso": str(t_iso[i]),
                    "label": label,
                    "delay_us": float(delay[i]),
                    "delta_delay_us": 0.0 if is_ref else float(delay[i] - ref_delay[i]),
                    "doppler_hz": float(doppler[i]),
                    "delta_doppler_hz": 0.0 if is_ref else float(doppler[i] - ref_doppler[i]),
                    "tx_azimuth_deg": float(tx_az[i]),
                    "tx_elevation_deg": float(tx_el[i]),
                    "delta_tx_pointing_arcsec": d_tx_pt,
                    "rx_azimuth_deg": float(rx_az[i]),
                    "rx_elevation_deg": float(rx_el[i]),
                    "delta_rx_pointing_arcsec": d_rx_pt,
                })
        return pd.DataFrame(records, columns=columns)

    def vector_table(
        self,
        t_obs: Time,
        observer: Site | str,
        *,
        reduction: Literal["geometric", "astrometric", "apparent"] = "astrometric",
    ) -> pd.DataFrame:
        """Compare observer-relative Cartesian state vectors relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.vector_table` over every labeled
        trajectory.

        Parameters
        ----------
        t_obs : Time
            Observation epochs at the observer (``t_iso`` is formatted in UT).
        observer : Site or str
            Scalar observing site or MPC observatory code (for example
            ``Site.from_code("327")`` or ``"500"`` for the geocenter).
        reduction : {"geometric", "astrometric", "apparent"}, default="astrometric"
            Vector reduction level extracted from each :class:`~difforb.ephemeris.core.VectorTable`.

        Returns
        -------
        pandas.DataFrame
            Relative ICRS position (``au``), velocity (``au / day``), range
            (``au``), and shifts (``delta_range_km``, ``delta_r_km``,
            ``delta_v_mm_s``) relative to ``reference``.
        """
        validate_timeview(t_obs, Time, "t_obs")
        if reduction not in ("geometric", "astrometric", "apparent"):
            raise ValueError(
                f"`reduction` must be 'geometric', 'astrometric', or 'apparent', got {reduction!r}."
            )
        obs_site = _as_scalar_site(observer, "observer")

        t_jds = np.asarray(t_obs.tdb().jd, dtype=float).reshape(-1)
        columns = [
            "t_iso", "label",
            "x_au", "y_au", "z_au", "vx_au_d", "vy_au_d", "vz_au_d",
            "range_au", "delta_range_km", "delta_r_km", "delta_v_mm_s",
        ]
        if t_jds.size == 0:
            return pd.DataFrame(columns=columns)

        t_iso = _iso_array(t_obs)
        vel_scale = float(AU_KM) * 1e6 / float(DAY_S)
        predictions = {}
        for label, eph in self._generators.items():
            tbl = eph.vector_table(t_obs, observer=obs_site)
            rel = getattr(tbl, reduction)
            pos = np.asarray(rel.pos, dtype=float).reshape(-1, 3)
            vel = np.asarray(rel.vel, dtype=float).reshape(-1, 3)
            predictions[label] = (pos, vel, np.linalg.norm(pos, axis=-1))

        ref_pos, ref_vel, ref_rng = predictions[self.reference_label]
        records = []
        for i in range(t_jds.size):
            for label, (pos, vel, rng) in predictions.items():
                is_ref = label == self.reference_label
                records.append({
                    "t_iso": str(t_iso[i]),
                    "label": label,
                    "x_au": float(pos[i, 0]),
                    "y_au": float(pos[i, 1]),
                    "z_au": float(pos[i, 2]),
                    "vx_au_d": float(vel[i, 0]),
                    "vy_au_d": float(vel[i, 1]),
                    "vz_au_d": float(vel[i, 2]),
                    "range_au": float(rng[i]),
                    "delta_range_km": 0.0 if is_ref else float((rng[i] - ref_rng[i]) * float(AU_KM)),
                    "delta_r_km": 0.0 if is_ref else float(np.linalg.norm((pos[i] - ref_pos[i]) * float(AU_KM))),
                    "delta_v_mm_s": 0.0 if is_ref else float(np.linalg.norm((vel[i] - ref_vel[i]) * vel_scale)),
                })
        return pd.DataFrame(records, columns=columns)

    def elements_table(self, tdb: Time | TDBView) -> pd.DataFrame:
        """Compare osculating heliocentric Keplerian elements relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.elements_table` over every labeled
        trajectory (ecliptic-of-J2000.0 elements).

        Parameters
        ----------
        tdb : Time or TDBView
            Evaluation epochs (converted to ``TDB`` if a :class:`Time` is
            given; ``t_iso`` is formatted in TDB).

        Returns
        -------
        pandas.DataFrame
            Osculating semi-latus rectum ``p_au``, eccentricity ``e``, and
            orbital angles in degrees, together with shifts relative to
            ``reference`` (``delta_p_km``, ``delta_e``, and wrapped angle
            offsets in arcseconds).
        """
        tdb_view = _as_tdb_view(tdb, "tdb")
        t_jds = np.asarray(tdb_view.jd, dtype=float).reshape(-1)
        columns = [
            "t_iso", "label",
            "p_au", "delta_p_km", "e", "delta_e",
            "inc_deg", "delta_inc_arcsec",
            "node_deg", "delta_node_arcsec",
            "peri_deg", "delta_peri_arcsec",
            "m_deg", "delta_m_arcsec",
        ]
        if t_jds.size == 0:
            return pd.DataFrame(columns=columns)

        t_iso = _iso_array(tdb_view)
        predictions = {}
        for label, eph in self._generators.items():
            el = eph.elements_table(tdb_view)
            predictions[label] = (
                np.asarray(el.p, dtype=float).reshape(-1),
                np.asarray(el.e, dtype=float).reshape(-1),
                np.rad2deg(np.asarray(el.inc, dtype=float).reshape(-1)),
                np.rad2deg(np.asarray(el.node, dtype=float).reshape(-1)),
                np.rad2deg(np.asarray(el.peri, dtype=float).reshape(-1)),
                np.rad2deg(np.asarray(el.m, dtype=float).reshape(-1)),
            )

        ref_p, ref_e, ref_inc, ref_node, ref_peri, ref_m = predictions[self.reference_label]
        records = []
        for i in range(t_jds.size):
            for label, (p, e, inc, node, peri, m) in predictions.items():
                is_ref = label == self.reference_label
                records.append({
                    "t_iso": str(t_iso[i]),
                    "label": label,
                    "p_au": float(p[i]),
                    "delta_p_km": 0.0 if is_ref else float((p[i] - ref_p[i]) * float(AU_KM)),
                    "e": float(e[i]),
                    "delta_e": 0.0 if is_ref else float(e[i] - ref_e[i]),
                    "inc_deg": float(inc[i]),
                    "delta_inc_arcsec": 0.0 if is_ref else _wrap_angle_deg(float(inc[i] - ref_inc[i])) * 3600.0,
                    "node_deg": float(node[i]),
                    "delta_node_arcsec": 0.0 if is_ref else _wrap_angle_deg(float(node[i] - ref_node[i])) * 3600.0,
                    "peri_deg": float(peri[i]),
                    "delta_peri_arcsec": 0.0 if is_ref else _wrap_angle_deg(float(peri[i] - ref_peri[i])) * 3600.0,
                    "m_deg": float(m[i]),
                    "delta_m_arcsec": 0.0 if is_ref else _wrap_angle_deg(float(m[i] - ref_m[i])) * 3600.0,
                })
        return pd.DataFrame(records, columns=columns)

    def find_apsides(
        self,
        t_start: Time | TDBView,
        t_end: Time | TDBView,
        center: EphemerisBody | str,
        max_events: int = 5,
    ) -> pd.DataFrame:
        """Compare periapsis and apoapsis passages relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.find_apsides` over every labeled
        trajectory. Valid events are matched 1-to-1 within each ``event_type``
        to the nearest reference event epoch.

        Parameters
        ----------
        t_start, t_end : Time or TDBView
            Scalar search interval boundaries (converted to ``TDB`` if needed;
            ``t_iso`` is formatted in TDB).
        center : EphemerisBody or str
            Central body or body name (for example ``"sun"``).
        max_events : int, default=5
            Maximum number of events located per trajectory.

        Returns
        -------
        pandas.DataFrame
            Detected apsides events with ``t_tdb_jd``, ``t_iso`` (TDB),
            ``distance_au``, and shifts ``delta_t_s`` and ``delta_distance_km``
            relative to ``reference``.
        """
        start_tdb, end_tdb = _validate_scalar_tdb_span(t_start, t_end)

        center_body = _as_body(center)
        columns = [
            "event_index", "event_type", "label",
            "t_tdb_jd", "t_iso", "delta_t_s", "distance_au", "delta_distance_km",
        ]

        per_gen: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for label, eph in self._generators.items():
            tbl = eph.find_apsides(start_tdb, end_tdb, center_body, max_events=max_events).valid
            ev_types = np.asarray(tbl.event_type, dtype=int).reshape(-1)
            jds = np.asarray(tbl.t_apsides.jd, dtype=float).reshape(-1)
            jd1s = np.asarray(tbl.t_apsides.jd1, dtype=float).reshape(-1)
            jd2s = np.asarray(tbl.t_apsides.jd2, dtype=float).reshape(-1)
            dists = np.asarray(tbl.distance, dtype=float).reshape(-1)
            isos = _iso_array(tbl.t_apsides) if jds.size > 0 else np.array([], dtype=str)

            by_type: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for code, name in ((0, "periapsis"), (1, "apoapsis")):
                mask = ev_types == code
                order = np.argsort(jds[mask], kind="stable")
                by_type[name] = (
                    jds[mask][order],
                    jd1s[mask][order],
                    jd2s[mask][order],
                    dists[mask][order],
                    isos[mask][order],
                )
            per_gen[label] = by_type

        records = []
        for ev_name in ("periapsis", "apoapsis"):
            ref_jds, ref_jd1s, ref_jd2s, ref_dists, _ = per_gen[self.reference_label][ev_name]
            next_unmatched = int(ref_jds.size)
            for label in self._generators:
                jds, jd1s, jd2s, dists, isos = per_gen[label][ev_name]
                is_ref = label == self.reference_label
                matches = list(range(jds.size)) if is_ref else _match_events_to_reference(jds, ref_jds)
                for idx in range(jds.size):
                    m_idx = matches[idx]
                    if is_ref:
                        ev_idx, dt_s, dd_km = idx, 0.0, 0.0
                    elif m_idx is not None:
                        ev_idx = m_idx
                        dt_s = _time_diff_seconds(
                            float(jd1s[idx]), float(jd2s[idx]),
                            float(ref_jd1s[m_idx]), float(ref_jd2s[m_idx]),
                        )
                        dd_km = float((dists[idx] - ref_dists[m_idx]) * float(AU_KM))
                    else:
                        ev_idx = next_unmatched
                        next_unmatched += 1
                        dt_s, dd_km = float("nan"), float("nan")
                    records.append({
                        "event_index": ev_idx,
                        "event_type": ev_name,
                        "label": label,
                        "t_tdb_jd": float(jds[idx]),
                        "t_iso": str(isos[idx]),
                        "delta_t_s": dt_s,
                        "distance_au": float(dists[idx]),
                        "delta_distance_km": dd_km,
                    })
        if not records:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(records, columns=columns)
        label_rank = {lbl: i for i, lbl in enumerate(self._generators)}
        df["_sort_t"] = df.groupby(["event_type", "event_index"])["t_tdb_jd"].transform("min")
        df["_sort_lbl"] = df["label"].map(label_rank)
        df = df.sort_values(["_sort_t", "event_type", "event_index", "_sort_lbl"], kind="stable")
        return df.drop(columns=["_sort_t", "_sort_lbl"]).reset_index(drop=True)

    def find_close_approaches(
        self,
        t_start: Time | TDBView,
        t_end: Time | TDBView,
        center: EphemerisBody | str,
        max_distance: float = 0.5,
        max_events: int = 5,
    ) -> pd.DataFrame:
        """Compare planetary close approaches relative to ``reference``.

        Mirrors :meth:`EphemerisGenerator.find_close_approaches` over every
        labeled trajectory. Valid events are matched 1-to-1 to the nearest
        reference close-approach epoch.

        Parameters
        ----------
        t_start, t_end : Time or TDBView
            Scalar search interval boundaries (converted to ``TDB`` if needed;
            ``t_iso`` is formatted in TDB).
        center : EphemerisBody or str
            Target planet or body name (for example ``"earth"``).
        max_distance : float, default=0.5
            Maximum close-approach distance threshold in ``au``.
        max_events : int, default=5
            Maximum number of events located per trajectory.

        Returns
        -------
        pandas.DataFrame
            Detected close approaches with ``t_tdb_jd``, ``t_iso`` (TDB),
            ``distance_au``, ``relative_velocity_km_s``, and shifts
            (``delta_t_s``, ``delta_distance_km``, ``delta_velocity_mm_s``)
            relative to ``reference``.
        """
        start_tdb, end_tdb = _validate_scalar_tdb_span(t_start, t_end)

        center_body = _as_body(center)
        vel_km_s_scale = float(AU_KM) / float(DAY_S)
        vel_mm_s_scale = float(AU_KM) * 1e6 / float(DAY_S)
        columns = [
            "event_index", "label",
            "t_tdb_jd", "t_iso", "delta_t_s",
            "distance_au", "delta_distance_km",
            "relative_velocity_km_s", "delta_velocity_mm_s",
        ]

        per_gen = {}
        for label, eph in self._generators.items():
            tbl = eph.find_close_approaches(
                start_tdb, end_tdb, center_body, max_distance=max_distance, max_events=max_events,
            ).valid
            jds = np.asarray(tbl.t_close.jd, dtype=float).reshape(-1)
            jd1s = np.asarray(tbl.t_close.jd1, dtype=float).reshape(-1)
            jd2s = np.asarray(tbl.t_close.jd2, dtype=float).reshape(-1)
            dists = np.asarray(tbl.distance, dtype=float).reshape(-1)
            vels = np.asarray(tbl.relative_velocity, dtype=float).reshape(-1)
            isos = _iso_array(tbl.t_close) if jds.size > 0 else np.array([], dtype=str)
            order = np.argsort(jds, kind="stable")
            per_gen[label] = (jds[order], jd1s[order], jd2s[order], dists[order], vels[order], isos[order])

        ref_jds, ref_jd1s, ref_jd2s, ref_dists, ref_vels, _ = per_gen[self.reference_label]
        next_unmatched = int(ref_jds.size)
        records = []
        for label in self._generators:
            jds, jd1s, jd2s, dists, vels, isos = per_gen[label]
            is_ref = label == self.reference_label
            matches = list(range(jds.size)) if is_ref else _match_events_to_reference(jds, ref_jds)
            for idx in range(jds.size):
                m_idx = matches[idx]
                if is_ref:
                    ev_idx, dt_s, dd_km, dv_mm_s = idx, 0.0, 0.0, 0.0
                elif m_idx is not None:
                    ev_idx = m_idx
                    dt_s = _time_diff_seconds(
                        float(jd1s[idx]), float(jd2s[idx]),
                        float(ref_jd1s[m_idx]), float(ref_jd2s[m_idx]),
                    )
                    dd_km = float((dists[idx] - ref_dists[m_idx]) * float(AU_KM))
                    dv_mm_s = float((vels[idx] - ref_vels[m_idx]) * vel_mm_s_scale)
                else:
                    ev_idx = next_unmatched
                    next_unmatched += 1
                    dt_s, dd_km, dv_mm_s = float("nan"), float("nan"), float("nan")
                records.append({
                    "event_index": ev_idx,
                    "label": label,
                    "t_tdb_jd": float(jds[idx]),
                    "t_iso": str(isos[idx]),
                    "delta_t_s": dt_s,
                    "distance_au": float(dists[idx]),
                    "delta_distance_km": dd_km,
                    "relative_velocity_km_s": float(vels[idx] * vel_km_s_scale),
                    "delta_velocity_mm_s": dv_mm_s,
                })
        if not records:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(records, columns=columns)
        label_rank = {lbl: i for i, lbl in enumerate(self._generators)}
        df["_sort_t"] = df.groupby("event_index")["t_tdb_jd"].transform("min")
        df["_sort_lbl"] = df["label"].map(label_rank)
        df = df.sort_values(["_sort_t", "event_index", "_sort_lbl"], kind="stable")
        return df.drop(columns=["_sort_t", "_sort_lbl"]).reset_index(drop=True)

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_generators", str(len(self._generators))), ("reference", repr(self.reference_label))],
        )
