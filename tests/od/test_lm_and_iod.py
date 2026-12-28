import jax
import jax.numpy as jnp
import numpy as np

from difforb.astrometry.data import (
    ObsMode,
    ObservationData,
    OpticalObservationData,
    RadarObservationData,
)
from difforb.astrometry.debias import NoDebiasPolicy
from difforb.astrometry.reduction.lt import LightTimeContext
from difforb.astrometry.reduction.optical import compute_astrometric_vector, correct_light_bending
from difforb.astrometry.reduction.radar import compute_radar_obs
from difforb.astrometry.weight import WeightResult
from difforb.body.ephbody import EphemerisBody
from difforb.body.site import Site
from difforb.body.smallbody import SmallBody
from difforb.core.constants import ARCSEC_TO_DEG
from difforb.core.state.frame import BCRS, HELIO_ICRS
from difforb.core.state.state import State
from difforb.core.time.timescale import Time
from difforb.dynamics.force_model import (
    EmpiricalYarkovskyEffect,
    ForceModel,
    NewtonianGravity,
)
from difforb.integrator import GaussRadauIntegrator
from difforb.od.block import ObservationBlock
from difforb.od.initial_orbit import determine_initial_orbit
from difforb.od.lm import LevenbergMarquardt
from difforb.od.params import ParameterSpec
from difforb.od.policies import CarpinoOutlierPolicy, GaussianPrior
from difforb.od.predict import ObservationPredictor
from difforb.utils import car2sph


def _generate_synthetic_campaign(default_ephemeris, *, inject_blunder: bool = False):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)
    epoch = Time.from_tdb_jd(2460100.5, 0.0).tdb()
    true_state = State.from_array(
        epoch,
        jnp.array([1.25, 0.35, 0.12, -0.0055, 0.0145, 0.0022], dtype=jnp.float64),
        HELIO_ICRS,
    ).to(BCRS, sun=sun)

    fm = ForceModel([NewtonianGravity((sun, earth))])
    integrator = GaussRadauIntegrator(order=15)
    t_start = Time.from_tdb_jd(2460060.5, 0.0).tdb()
    t_end = Time.from_tdb_jd(2460140.5, 0.0).tdb()
    target = SmallBody.create(true_state).propagate(t_start, t_end, fm, integrator, grid=False)

    opt_jd = np.linspace(2460085.5, 2460115.5, 10)
    opt_t = Time.from_ut_jd(opt_jd, np.zeros_like(opt_jd))
    opt_codes = np.array(["G96"] * 5 + ["W74"] * 5, dtype=str)
    opt_site = Site.from_code(opt_codes)
    opt_ctx = LightTimeContext(sun=sun, earth=earth, shapiro_bodies=(sun,))
    astro_path = compute_astrometric_vector(opt_t, opt_site, target, opt_ctx)
    bent_pos = correct_light_bending(sun, astro_path)
    ra, dec = car2sph(bent_pos)
    opt_values = np.array(jnp.stack([ra, dec], axis=1), copy=True)
    if inject_blunder:
        opt_values[3, 1] += np.deg2rad(30.0 * ARCSEC_TO_DEG)

    rad_jd = np.array([2460098.5, 2460102.5])
    rad_t = Time.from_ut_jd(rad_jd, np.zeros_like(rad_jd))
    rad_codes = np.array(["253", "253"], dtype=str)
    rad_site = Site.from_code(rad_codes).require_ground()
    rad_freq = jnp.full(2, 8560e6, dtype=jnp.float64)
    rad_ctx = LightTimeContext(sun=sun, earth=earth, atmos_cor_enable=True, corona_cor_enable=True, shapiro_bodies=(sun,))
    rad_obs = compute_radar_obs(rad_t, target, rad_site, rad_site, rad_freq, rad_ctx)
    rad_values = np.array([float(rad_obs.delay[0]), float(rad_obs.doppler_shift[1])], dtype=float)

    sigma_opt = np.deg2rad(0.5 * ARCSEC_TO_DEG)
    opt = OpticalObservationData(
        t=opt_t,
        trk_ids=np.array([f"t{i}" for i in range(10)], dtype=str),
        obs_mode_ids=np.full(10, ObsMode.CCD.id, dtype=int),
        values=opt_values,
        uncertainties=np.full((10, 2), sigma_opt, dtype=float),
        correlations=np.zeros(10, dtype=float),
        time_uncertainties=np.full(10, np.nan, dtype=float),
        rx_codes=opt_codes,
        program_codes=np.full(10, "", dtype=str),
        catalog_codes=np.full(10, "V", dtype=str),
        note_codes=np.full(10, "", dtype=str),
        magnitudes=np.full(10, 18.0, dtype=float),
        band_codes=np.full(10, "V", dtype=str),
        sub_frames=np.full(10, "", dtype=str),
        indices=np.arange(10, dtype=int),
    )
    rad = RadarObservationData(
        t=rad_t,
        obs_mode_ids=np.array([ObsMode.DELAY_CENTER.id, ObsMode.DOPPLER_CENTER.id], dtype=int),
        values=rad_values,
        uncertainties=np.array([1.0, 0.5], dtype=float),
        rx_codes=rad_codes,
        tx_codes=rad_codes,
        tx_freq=np.full(2, 8560e6, dtype=float),
        indices=np.array([10, 11], dtype=int),
    )
    data = ObservationData("SYNTH_LM", opt, rad)
    wr = WeightResult(
        optical_uncertainties=np.full((10, 2), sigma_opt, dtype=float),
        radar_uncertainties=np.array([1.0, 0.5], dtype=float),
        optical_sources=np.array(["TEST"] * 10),
        radar_sources=np.array(["TEST"] * 2),
        optical_correlations=np.zeros(10, dtype=float),
        optical_time_uncertainties=np.full(10, np.nan, dtype=float),
    )
    return data, wr, true_state, fm, integrator, sun, earth


def test_lm_host_vs_jit_parity_with_callbacks_and_outliers(default_ephemeris):
    data, wr, true_state, fm, integrator, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=True,
    )
    spec = ParameterSpec(BCRS, true_state.tdb, fm, None, sun=sun, earth=earth)
    predictor = ObservationPredictor.build(
        data, debias_policy=NoDebiasPolicy(), integrator=integrator, sun=sun, earth=earth,
    )
    block = ObservationBlock.from_weights(data, wr)

    perturbed_orbit = State.from_array(
        true_state.tdb,
        true_state.array + jnp.array([1e-4, -1e-4, 5e-5, 1e-6, -1e-6, 5e-7]),
        BCRS,
    )
    theta0 = spec.pack(perturbed_orbit)

    # Manually force radar index 11 out while protecting radar index 10
    policy = CarpinoOutlierPolicy(max_iters=5).force_outlier(11).force_inlier(10)

    host_events: list[tuple[str, dict]] = []
    jit_events: list[tuple[str, dict]] = []

    sol_host = LevenbergMarquardt(max_iters=15, solver_jit=False).solve(
        theta0, predictor, block, spec, outlier_policy=policy,
        verbose=lambda ev, pl: host_events.append((ev, pl)),
    )
    sol_jit = LevenbergMarquardt(max_iters=15, solver_jit=True).solve(
        theta0, predictor, block, spec, outlier_policy=policy,
        verbose=lambda ev, pl: jit_events.append((ev, pl)),
    )

    assert bool(sol_host.history.converged)
    assert bool(sol_jit.history.converged)

    # Host vs JIT numerical parity
    np.testing.assert_allclose(np.asarray(sol_host.parameters), np.asarray(sol_jit.parameters), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sol_host.chi2), np.asarray(sol_jit.chi2), rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(np.asarray(sol_host.inlier_mask), np.asarray(sol_jit.inlier_mask))

    # True orbit recovered despite 30" blunder on optical row 3 (tol=1e-3 stops within 0.001*sigma ~ 1e-9 au)
    np.testing.assert_allclose(np.asarray(sol_host.parameters), np.asarray(true_state.array), rtol=1e-6, atol=1e-9)
    # Optical row 3 auto-rejected, radar row 11 manually excluded, radar row 10 kept
    assert not bool(sol_host.inlier_mask[3])
    assert bool(sol_host.inlier_mask[10])
    assert not bool(sol_host.inlier_mask[11])
    # Excluded & rejected rows STILL have finite residuals and Carpino chi2!
    assert np.isfinite(float(sol_host.chi2[3])) and float(sol_host.chi2[3]) > 100.0
    assert np.isfinite(float(sol_host.chi2[11])) and float(sol_host.chi2[11]) < 1.0

    # Both host AND solver_jit=True emitted structured events!
    assert any(ev == "lm_step" for ev, _ in host_events)
    assert any(ev == "outlier_iteration" for ev, _ in host_events)
    assert any(ev == "lm_step" for ev, _ in jit_events)
    assert any(ev == "outlier_iteration" for ev, _ in jit_events)


def test_lm_with_gaussian_prior_regularizes_a2(default_ephemeris):
    data, wr, true_state, fm_base, integrator, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=False,
    )
    fm_a2 = ForceModel([*fm_base.forces, EmpiricalYarkovskyEffect(sun=sun, A2=1e-13)])
    spec = ParameterSpec(BCRS, true_state.tdb, fm_a2, None, sun=sun, earth=earth)
    predictor = ObservationPredictor.build(
        data, debias_policy=NoDebiasPolicy(), integrator=integrator, sun=sun, earth=earth,
    )
    block = ObservationBlock.from_weights(data, wr)
    theta0 = spec.pack(true_state)

    a2_name = fm_a2.get_all_estimated_param_names()[0]
    tight_prior = GaussianPrior(parameters={a2_name: (0.0, 1e-15)}).bind(spec)

    sol_free = LevenbergMarquardt(max_iters=15).solve(theta0, predictor, block, spec)
    sol_prior = LevenbergMarquardt(max_iters=15).solve(
        theta0, predictor, block, spec, bound_prior=tight_prior,
    )

    sigma_free = float(np.sqrt(sol_free.covariance_prior[-1, -1]))
    sigma_prior = float(np.sqrt(sol_prior.covariance_prior[-1, -1]))
    assert sigma_prior <= 1.01e-15
    assert sigma_prior < sigma_free


def test_initial_orbit_determination_reusing_site_cache(default_ephemeris):
    data, _, true_state, _, _, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=False,
    )
    iod_res = determine_initial_orbit(data, sun=sun, earth=earth, arc_days=20.0, max_candidates=8)
    assert iod_res.orbit.frame == BCRS
    assert np.isfinite(float(iod_res.score))
    assert float(iod_res.score) < 1e-2  # two-body Kepler IOD over a 20-day Earth-perturbed arc
    assert "Initial Orbit Determination" in iod_res.report()


def test_review_edge_case_regressions(default_ephemeris):
    import pytest
    from difforb.od.lm import TerminationCode

    data, wr, true_state, fm, integrator, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=False,
    )
    spec = ParameterSpec(BCRS, true_state.tdb, fm, None, sun=sun, earth=earth)
    predictor = ObservationPredictor.build(
        data, debias_policy=NoDebiasPolicy(), integrator=integrator, sun=sun, earth=earth,
    )
    block = ObservationBlock.from_weights(data, wr)
    theta0 = spec.pack(true_state)

    # 1. All observations forced out -> must NOT report converged=True
    all_excl = CarpinoOutlierPolicy(enable_auto=False).force_outlier(data.indices)
    sol_empty = LevenbergMarquardt(max_iters=5).solve(theta0, predictor, block, spec, outlier_policy=all_excl)
    assert not bool(sol_empty.history.converged)
    assert int(sol_empty.history.termination_code) == TerminationCode.INSUFFICIENT_OBSERVATIONS

    # 2. bool / str rejected in force_outlier
    with pytest.raises(TypeError):
        CarpinoOutlierPolicy().force_outlier(True)
    with pytest.raises(TypeError):
        CarpinoOutlierPolicy().force_outlier("12")

    # 3. Non-PD GaussianPrior raises cleanly at bind()
    bad_prior = GaussianPrior.from_covariance(
        mean=np.zeros(2),
        covariance=np.array([[1.0, 2.0], [2.0, 1.0]]),
        names=("x", "y"),
    )
    with pytest.raises(ValueError, match="positive definite"):
        bad_prior.bind(spec)

    # 4. Pre-1962 ISO date filter works via Time.from_ut_date
    assert len(data.select(before="1950-01-01")) == 0
    assert len(data.select(after="1950-01-01")) == len(data)
