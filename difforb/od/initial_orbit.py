"""Initial orbit determination reusing SiteCache and Double-r triplet solving."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from jax import Array
from jaxtyping import Float, Int

from difforb.astrometry.data import ObservationData
from difforb.body.ephbody import EphemerisBody
from difforb.core.constants import C, RAD_TO_ARCSEC
from difforb.core.state.frame import BCRS, HELIO_ICRS
from difforb.core.state.state import State
from difforb.core.time.timescale import Time
from difforb.core.validate import normalize_scalar_float, normalize_scalar_int
from difforb.dynamics.two_body import kepler_propagate
from difforb.od._cache import SiteCache
from difforb.od.iod.double_r import DoubleRIODResult, double_r_iod
from difforb.od.iod.sampling import (
    IODSamplingWindow,
    OpticalIODInputs,
    build_triplet_batch,
    resolve_sampling_window,
    sample_triplet_indices,
)
from difforb.report.text import build_repr, format_float_array, format_int_array
from difforb.utils import sph2car

jax.config.update("jax_enable_x64", True)

DEFAULT_IOD_SEED = 116
_IOD_RANGE_FLOOR_AU = 1.0e-4


class IODResult(eqx.Module):
    """Immutable result of angle-only Double-r initial orbit determination.

    Attributes
    ----------
    orbit : State
        Best-scoring BCRS initial orbit state.
    score : Array
        RMS angular residual over the optical sampling window (radians).
    iterations : Array
        Number of Double-r iterations taken by the winning triplet.
    triplet_indices : Array, shape (3,)
        Stable ``indices`` of the three optical observations forming
        the winning triplet.
    """

    orbit: State
    score: Float[Array, ""]
    iterations: Int[Array, ""]
    triplet_indices: Int[Array, "3"]

    def report(self) -> str:
        """Return a concise human-readable summary of the IOD solution."""
        score_rad = float(self.score)
        triplets = [int(i) for i in np.asarray(self.triplet_indices).reshape(-1)]
        return "\n".join(
            [
                "Initial Orbit Determination (Double-r)",
                f"  Epoch (TDB JD):  {float(self.orbit.tdb.jd):.6f}",
                f"  Frame:           {self.orbit.frame.name}",
                f"  Window RMS:      {score_rad * float(RAD_TO_ARCSEC):.3f} arcsec ({score_rad:.3e} rad)",
                f"  Triplet indices: {triplets}",
                f"  Position (au):   {np.array2string(np.asarray(self.orbit.pos), precision=8)}",
                f"  Velocity (au/d): {np.array2string(np.asarray(self.orbit.vel), precision=8)}",
            ]
        )

    def __str__(self) -> str:
        return self.report()

    def __repr__(self) -> str:
        score_str = format_float_array(
            float(self.score) * float(RAD_TO_ARCSEC), precision=3, scientific=False, signed=False,
        )
        return build_repr(
            self.__class__.__name__,
            [("score_arcsec", score_str), ("triplet_indices", format_int_array(self.triplet_indices))],
        )


def _optical_inputs_from_cache(observations: ObservationData, site_cache: SiteCache) -> OpticalIODInputs:
    optical = observations.optical
    tdb_view = site_cache.optical_t.tdb()
    jd1 = np.asarray(tdb_view.jd1, dtype=np.float64)
    jd2 = np.asarray(tdb_view.jd2, dtype=np.float64)
    jd = jd1 + jd2
    order = np.argsort(jd, kind="stable")
    order_idx = jnp.asarray(order, dtype=jnp.int64)
    helio_pos = site_cache.optical_rx.bcrs_state.to(HELIO_ICRS, sun=site_cache.sun).pos
    los = sph2car(jnp.asarray(optical.values[:, 0], dtype=jnp.float64), jnp.asarray(optical.values[:, 1], dtype=jnp.float64))
    return OpticalIODInputs(
        tdb_jd1=jnp.asarray(jd1[order], dtype=jnp.float64),
        tdb_jd2=jnp.asarray(jd2[order], dtype=jnp.float64),
        tdb_jd=jnp.asarray(jd[order], dtype=jnp.float64),
        site_pos=helio_pos[order_idx],
        los_unit=los[order_idx],
        indices=jnp.asarray(optical.indices[order], dtype=jnp.int64),
    )


def _score_candidates(
    candidate_result: DoubleRIODResult, optical_inputs: OpticalIODInputs, window: IODSamplingWindow, mu: Array,
) -> Float[Array, "M"]:
    sl = slice(window.start_idx, window.end_idx + 1)
    win_jd, win_site, win_los = optical_inputs.tdb_jd[sl], optical_inputs.site_pos[sl], optical_inputs.los_unit[sl]

    valid = (
        jnp.all(jnp.isfinite(candidate_result.pos_t2), axis=-1)
        & jnp.all(jnp.isfinite(candidate_result.vel_t2), axis=-1)
        & jnp.isfinite(candidate_result.residual_norm)
    )
    safe_pos = jnp.where(valid[:, None], candidate_result.pos_t2, jnp.asarray([1.0, 0.0, 0.0]))
    safe_vel = jnp.where(valid[:, None], candidate_result.vel_t2, jnp.asarray([0.0, jnp.sqrt(mu), 0.0]))
    dt = win_jd[None, :] - (candidate_result.epoch_tdb_jd1 + candidate_result.epoch_tdb_jd2)[:, None]
    n_cand, n_obs = dt.shape

    def _prop(dt_grid):
        pos, _ = kepler_propagate(
            jnp.broadcast_to(safe_pos[:, None, :], (n_cand, n_obs, 3)).reshape(-1, 3),
            jnp.broadcast_to(safe_vel[:, None, :], (n_cand, n_obs, 3)).reshape(-1, 3),
            dt_grid.reshape(-1),
            mu=mu,
        )
        return pos.reshape(n_cand, n_obs, 3)

    light_time = jnp.zeros_like(dt)
    for _ in range(3):
        topo = _prop(dt - light_time) - win_site[None, :, :]
        dist = jnp.linalg.norm(topo, axis=-1, keepdims=True)
        finite_dist = jnp.isfinite(dist) & (dist > 0.0)
        light_time = jnp.where(finite_dist[..., 0], dist[..., 0] / C, light_time)

    pred_los = topo / jnp.where(finite_dist, dist, 1.0)
    dot = jnp.sum(pred_los * win_los[None, :, :], axis=-1)
    cross_norm = jnp.linalg.norm(jnp.cross(pred_los, win_los[None, :, :], axis=-1), axis=-1)
    angular_residual = jnp.arctan2(cross_norm, jnp.clip(dot, -1.0, 1.0))
    rms = jnp.sqrt(jnp.mean(angular_residual * angular_residual, axis=-1))
    ok = valid & jnp.all(jnp.isfinite(angular_residual), axis=-1) & jnp.all(finite_dist[..., 0], axis=-1)
    return jnp.where(ok, rms, jnp.inf)


def determine_initial_orbit(
    observations: ObservationData,
    *,
    sun: EphemerisBody | None = None,
    earth: EphemerisBody | None = None,
    arc_days: float = 1.0,
    max_candidates: int = 10,
    initial_rho: tuple[float, float] = (1.0, 1.0),
    max_iters: int = 30,
    tol: float = 1e-10,
    seed: int = DEFAULT_IOD_SEED,
) -> IODResult:
    """Solve angle-only IOD from optical observations, reusing cached BCRS site states."""
    if observations.num_optical < 3:
        raise ValueError(f"IOD requires at least 3 optical observations, got {observations.num_optical}.")
    resolved_arc = normalize_scalar_float("arc_days", arc_days)
    resolved_tol = normalize_scalar_float("tol", tol)
    resolved_candidates = normalize_scalar_int("max_candidates", max_candidates)
    resolved_iters = normalize_scalar_int("max_iters", max_iters)
    if not math.isfinite(resolved_arc) or resolved_arc <= 0.0:
        raise ValueError(f"`arc_days` must be finite and positive, got {resolved_arc}.")
    if not math.isfinite(resolved_tol) or resolved_tol <= 0.0:
        raise ValueError(f"`tol` must be finite and positive, got {resolved_tol}.")
    if resolved_candidates < 1 or resolved_iters < 1:
        raise ValueError("`max_candidates` and `max_iters` must be at least 1.")

    resolved_sun = sun if sun is not None else EphemerisBody("sun")
    resolved_earth = earth if earth is not None else EphemerisBody("earth")
    optical_inputs = _optical_inputs_from_cache(
        observations, SiteCache.get_or_build(observations, sun=resolved_sun, earth=resolved_earth),
    )
    window = resolve_sampling_window(optical_inputs.tdb_jd, resolved_arc)
    triplets = build_triplet_batch(optical_inputs, sample_triplet_indices(window, resolved_candidates, jrandom.PRNGKey(seed)))

    candidates = double_r_iod(
        triplets.site_pos, triplets.los_unit, triplets.tdb_jd1, triplets.tdb_jd2,
        mu=resolved_sun.gm,
        init_rho=jnp.broadcast_to(jnp.asarray(initial_rho, dtype=jnp.float64), (resolved_candidates, 2)),
        min_rho=_IOD_RANGE_FLOOR_AU, max_iter=resolved_iters, tol=resolved_tol,
    )
    scores = _score_candidates(candidates, optical_inputs, window, resolved_sun.gm)
    best_idx = jnp.argmin(jnp.where(jnp.isfinite(scores), scores, jnp.inf))
    best_score = scores[best_idx]
    if not bool(jnp.isfinite(best_score)):
        raise RuntimeError("Initial orbit determination failed to produce any valid candidate orbit.")

    best_jd1, best_jd2 = candidates.epoch_tdb_jd1[best_idx], candidates.epoch_tdb_jd2[best_idx]
    rounded_jd = jnp.round((best_jd1 + best_jd2) * 2.0) / 2.0
    sol_jd1 = jnp.floor(rounded_jd)
    sol_jd2 = rounded_jd - sol_jd1
    dt = (sol_jd1 - best_jd1) + (sol_jd2 - best_jd2)

    sol_pos, sol_vel = kepler_propagate(
        candidates.pos_t2[best_idx][None, :],
        candidates.vel_t2[best_idx][None, :],
        jnp.atleast_1d(dt),
        mu=resolved_sun.gm,
    )
    sol_bcrs = State(
        Time.from_tdb_jd(sol_jd1, sol_jd2).tdb(), sol_pos[0], sol_vel[0], HELIO_ICRS,
    ).to(BCRS, sun=resolved_sun)
    return IODResult(
        orbit=sol_bcrs,
        score=best_score,
        iterations=candidates.iter_num,
        triplet_indices=triplets.indices[best_idx],
    )
