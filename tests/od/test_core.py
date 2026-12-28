import gc
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import difforb.od as od
from difforb.astrometry.data import (
    ObsMode,
    ObservationData,
    OpticalObservationData,
    RadarObservationData,
)
from difforb.astrometry.debias import DebiasPolicy, DebiasResult, NoDebiasPolicy
from difforb.astrometry.reduction.lt import LightTimeContext
from difforb.astrometry.reduction.optical import compute_astrometric_vector, correct_light_bending
from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
from difforb.astrometry.weight import WeightResult
from difforb.body.ephbody import EphemerisBody
from difforb.body.site import Site
from difforb.body.smallbody import SmallBody
from difforb.core.constants import DAY_S
from difforb.core.element import KepElement
from difforb.core.state.frame import BCRS, HELIO_ICRS
from difforb.core.state.state import State
from difforb.core.time.timescale import Time
from difforb.dynamics.force_model import (
    EmpiricalYarkovskyEffect,
    ForceModel,
    NewtonianGravity,
)
from difforb.integrator import GaussRadauIntegrator
from difforb.od._cache import SiteCache
from difforb.od.block import ObservationBlock
from difforb.od.params import ParameterSpec
from difforb.od.policies import CarpinoOutlierPolicy, GaussianPrior
from difforb.od.predict import ObservationPredictor
from difforb.utils import car2sph


def _synthetic_obs() -> tuple[ObservationData, WeightResult]:
    opt_jd = np.array([2460000.5, 2460005.5, 2460010.5, 2460015.5])
    opt_t = Time.from_ut_jd(opt_jd, np.zeros_like(opt_jd))
    opt = OpticalObservationData(
        t=opt_t,
        trk_ids=np.array(["t0", "t1", "t2", "t3"], dtype=str),
        obs_mode_ids=np.full(4, ObsMode.CCD.id, dtype=int),
        values=np.array([[1.1, 0.2], [1.12, 0.21], [1.15, 0.22], [1.18, 0.23]], dtype=float),
        uncertainties=np.full((4, 2), 2e-6, dtype=float),
        correlations=np.array([0.0, 0.35, -0.25, 0.1], dtype=float),
        time_uncertainties=np.array([1.0, 2.5, np.nan, 0.5], dtype=float),
        rx_codes=np.array(["G96", "F51", "W74", "G96"], dtype=str),
        program_codes=np.full(4, "", dtype=str),
        catalog_codes=np.full(4, "V", dtype=str),
        note_codes=np.array(["", "e", "", ""], dtype=str),
        magnitudes=np.full(4, 18.0, dtype=float),
        band_codes=np.full(4, "V", dtype=str),
        sub_frames=np.full(4, "", dtype=str),
        indices=np.array([0, 2, 3, 5], dtype=int),
    )

    rad_jd = np.array([2460008.5, 2460012.5])
    rad_t = Time.from_ut_jd(rad_jd, np.zeros_like(rad_jd))
    rad = RadarObservationData(
        t=rad_t,
        obs_mode_ids=np.array([ObsMode.DELAY_CENTER.id, ObsMode.DOPPLER_CENTER.id], dtype=int),
        values=np.array([5.0e6, -1200.0], dtype=float),
        uncertainties=np.array([1.5, 0.8], dtype=float),
        rx_codes=np.array(["253", "253"], dtype=str),
        tx_codes=np.array(["253", "253"], dtype=str),
        tx_freq=np.full(2, 8560e6, dtype=float),
        indices=np.array([1, 4], dtype=int),
    )

    data = ObservationData("SYNTH", opt, rad)
    wr = WeightResult(
        optical_uncertainties=np.array([[2e-6, 3e-6], [1.5e-6, 2.0e-6], [2.5e-6, 2.5e-6], [1.0e-6, 1.2e-6]]),
        radar_uncertainties=np.array([1.5, 0.8]),
        optical_sources=np.array(["VFCC17"] * 4),
        radar_sources=np.array(["ADES"] * 2),
        optical_correlations=np.array([0.0, 0.35, -0.25, 0.1]),
        optical_time_uncertainties=np.array([1.0, 2.5, np.nan, 0.5]),
    )
    return data, wr


def test_public_od_exports_contract():
    expected = [
        "CarpinoOutlierPolicy",
        "GaussianPrior",
        "IODResult",
        "LevenbergMarquardt",
        "OrbitComparison",
        "OrbitEstimator",
        "OrbitFit",
    ]
    assert od.__all__ == expected
    for name in expected:
        assert getattr(od, name) is not None


def test_site_cache_reuse_time_bias_and_gc(default_ephemeris):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)

    def _run_cached():
        data, _ = _synthetic_obs()
        c1 = SiteCache.get_or_build(data, sun=sun, earth=earth)
        c2 = SiteCache.get_or_build(data, sun=sun, earth=earth, optical_time_bias=np.zeros(4))
        assert c1 is c2

        bias_s = np.array([0.5, 0.0, -0.2, 0.1])
        c3 = SiteCache.get_or_build(data, sun=sun, earth=earth, optical_time_bias=bias_s)
        c4 = SiteCache.get_or_build(data, sun=sun, earth=earth, optical_time_bias=bias_s.copy())
        assert c3 is not c1
        assert c3 is c4
        return weakref.ref(data)

    ref = _run_cached()
    gc.collect()
    assert ref() is None


def test_observation_block_carpino_chi2_and_log_det():
    data, wr = _synthetic_obs()
    block = ObservationBlock.from_weights(data, wr)

    rng = np.random.default_rng(42)
    opt_rates = rng.normal(0.0, 1e-3, size=(4, 2))
    opt_res = rng.normal(0.0, 3e-6, size=(4, 2))
    rad_res = rng.normal(0.0, 2.0, size=(2,))

    n_params = 7
    res_block = jnp.concatenate(
        [jnp.asarray(opt_res), jnp.stack([jnp.asarray(rad_res), jnp.zeros(2)], axis=1)],
        axis=0,
    )
    jac_opt = rng.normal(0.0, 1e-3, size=(4, 2, n_params))
    jac_rad = rng.normal(0.0, 1e1, size=(2, n_params))
    jac_block = jnp.concatenate(
        [jnp.asarray(jac_opt), jnp.stack([jnp.asarray(jac_rad), jnp.zeros((2, n_params))], axis=1)],
        axis=0,
    )

    a = rng.normal(0.0, 1e-4, size=(n_params, n_params))
    param_cov = jnp.asarray(a @ a.T + 1e-8 * np.eye(n_params))
    inlier_mask = jnp.array([True, False, True, True, False, True], dtype=bool)

    whitened_r, whitened_j, log_det = block.whiten(
        res_block,
        jac_block,
        optical_rates=jnp.asarray(opt_rates),
    )
    chi2_new = CarpinoOutlierPolicy.compute_chi2(block, whitened_r, whitened_j, param_cov, inlier_mask)

    # Standalone analytical Carpino (2003) formula: r_k^T (C_k +/- J_k Sigma J_k^T)^{-1} r_k
    opt_cov_ref = wr.optical_covariances_with_time(opt_rates)
    expected_chi2 = []
    for k in range(4):
        sign = -1.0 if bool(inlier_mask[k]) else 1.0
        c_res = opt_cov_ref[k] + sign * (jac_opt[k] @ np.asarray(param_cov) @ jac_opt[k].T)
        expected_chi2.append(float(opt_res[k] @ np.linalg.solve(c_res, opt_res[k])))
    for k in range(2):
        sign = -1.0 if bool(inlier_mask[4 + k]) else 1.0
        var_res = wr.radar_uncertainties[k] ** 2 + sign * float(jac_rad[k] @ np.asarray(param_cov) @ jac_rad[k])
        expected_chi2.append(float(rad_res[k] ** 2 / var_res))

    np.testing.assert_allclose(np.asarray(chi2_new), np.asarray(expected_chi2), rtol=1e-11, atol=1e-12)

    expected_log_det = np.concatenate([
        0.5 * np.linalg.slogdet(opt_cov_ref)[1],
        np.log(wr.radar_uncertainties),
    ])
    np.testing.assert_allclose(np.asarray(log_det), expected_log_det, rtol=1e-12, atol=1e-12)


def test_carpino_outlier_policy_immutability_and_large_n_safety():
    data, wr = _synthetic_obs()
    block = ObservationBlock.from_weights(data, wr)

    policy = CarpinoOutlierPolicy(
        chi2_reject_2d=8.0,
        chi2_recover_2d=7.0,
        chi2_reject_1d=6.0,
        chi2_recover_1d=5.0,
        progressive_alpha=0.25,
    )
    p_excl = policy.force_outlier([0, 4]).force_inlier(1)
    assert policy.force_outliers == frozenset()
    assert p_excl.force_outliers == frozenset({0, 4})
    assert p_excl.force_inliers == frozenset({1})
    assert p_excl.restore(0).force_outliers == frozenset({4})
    assert p_excl.clear().force_outliers == frozenset()
    assert p_excl.clear().force_inliers == frozenset()

    with pytest.raises(ValueError, match="force_outliers"):
        policy.with_overrides(force_outliers=[1, 2], force_inliers=[2])

    # Verify NaN chi2 does not poison rejection of another inlier
    cur_mask = jnp.array([True, True, True, True, True, True], dtype=bool)
    chi2_with_nan = jnp.array([np.nan, 1000.0, 1.0, 1.0, 1000.0, 1.0], dtype=jnp.float64)
    dummy_r = jnp.zeros((6, 2), dtype=jnp.float64)
    dummy_j = jnp.zeros((6, 2, 6), dtype=jnp.float64)
    dummy_cov = jnp.eye(6, dtype=jnp.float64)
    updated = policy.update_inlier_mask(block, cur_mask, dummy_r, dummy_j, dummy_cov, chi2=chi2_with_nan)
    assert not bool(updated[1])
    assert not bool(updated[4])
    assert bool(updated[2]) and bool(updated[5])

    # Overflow safety for N >= 4000
    huge_group = jnp.ones((4500,), dtype=bool)
    huge_chi2 = jnp.ones((4500,), dtype=jnp.float64).at[0].set(50.0)
    updated_huge = CarpinoOutlierPolicy._update_group(
        huge_group, huge_group, huge_chi2, jnp.asarray(8.0), jnp.asarray(7.0), jnp.asarray(0.25),
    )
    assert not bool(updated_huge[0])
    assert bool(jnp.all(updated_huge[1:]))


def test_parameter_spec_representations_and_autodiff(default_ephemeris):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)
    epoch = Time.from_tdb_jd(2460000.5, 0.0).tdb()
    helio_state = State.from_array(
        epoch,
        jnp.array([1.2, 0.3, 0.1, -0.005, 0.014, 0.002], dtype=jnp.float64),
        HELIO_ICRS,
    )
    bcrs_state = helio_state.to(BCRS, sun=sun)

    fm = ForceModel([
        NewtonianGravity((sun,)),
        EmpiricalYarkovskyEffect(sun=sun, A2=-2.5e-14),
    ])
    pc = PhotocenterCorrection(s0=120.0, estimate=True)
    expected_force_names = tuple(fm.get_all_estimated_param_names())

    for rep in (BCRS, HELIO_ICRS, KepElement):
        spec = ParameterSpec(rep, epoch, fm, pc, sun=sun, earth=earth)
        assert spec.num_parameters == 8
        assert spec.extra_names == expected_force_names + ("S0",)
        theta = spec.pack(bcrs_state)
        unpacked_bcrs, unpacked_fm, unpacked_pc = spec.unpack(theta)
        np.testing.assert_allclose(np.asarray(unpacked_bcrs.array), np.asarray(bcrs_state.array), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(unpacked_fm.get_all_estimated_params()), [-2.5e-14])
        np.testing.assert_allclose(np.asarray(unpacked_pc.get_all_estimated_params()), [120.0])
        assert unpacked_fm.num_estimated_params == 1
        assert unpacked_pc.num_estimated_params == 1

        jac = jax.jacfwd(lambda th: spec.unpack_bcrs_state(th).array)(theta)
        assert jac.shape == (6, 8)
        assert np.all(np.isfinite(np.asarray(jac)))


def test_photocenter_sunward_sign_convention(default_ephemeris):
    from difforb.astrometry.reduction.lt import LightPath
    from difforb.core.constants import AU_KM, C

    sun = EphemerisBody("sun", eph=default_ephemeris)
    epoch_scalar = Time.from_tdb_jd(2460000.5, 0.0).tdb()
    epoch = Time.from_tdb_jd(jnp.array([2460000.5, 2460000.5]), jnp.array([0.0, 0.0])).tdb()
    sun_pos = sun._bcrs_pos_jd(epoch_scalar.jd1, epoch_scalar.jd2)
    r_hat = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
    r_h = 2.0
    com_pos = sun_pos + r_h * r_hat
    obs_pos = sun_pos + jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)

    start = State(tdb=epoch, pos=jnp.stack([com_pos, com_pos]), vel=jnp.zeros((2, 3)), frame=BCRS)
    end = State(tdb=epoch, pos=jnp.stack([obs_pos, obs_pos]), vel=jnp.zeros((2, 3)), frame=BCRS)
    path_pos = start.pos - end.pos
    dist = jnp.linalg.norm(path_pos, axis=-1)
    path = LightPath(pos=path_pos, vel=jnp.zeros((2, 3)), dist=dist, lt=dist / C, start=start, end=end)

    s0_km = 500.0
    pc = PhotocenterCorrection(s0=s0_km, estimate=True)
    corrected = pc.apply(sun, path, mask=jnp.array([True, False]))

    # Positive S0 shifts the photocenter toward the Sun (sunward, along -r_hat)
    expected_shift = -(s0_km / AU_KM) / (r_h ** 2) * r_hat
    np.testing.assert_allclose(np.asarray(corrected.start.pos[0] - com_pos), np.asarray(expected_shift), rtol=1e-12, atol=1e-15)
    # Masked row (e.g. note code 'e') stays at the center of mass
    np.testing.assert_allclose(np.asarray(corrected.start.pos[1] - com_pos), 0.0, rtol=0.0, atol=1e-15)


def test_gaussian_prior_sign_and_gradient(default_ephemeris):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)
    epoch = Time.from_tdb_jd(2460000.5, 0.0).tdb()
    fm = ForceModel([NewtonianGravity((sun,)), EmpiricalYarkovskyEffect(sun=sun, A2=1e-14)])
    spec = ParameterSpec(BCRS, epoch, fm, None, sun=sun, earth=earth)
    a2_name = fm.get_all_estimated_param_names()[0]

    prior = GaussianPrior(parameters={a2_name: (0.0, 5e-14)})
    bound = prior.bind(spec)
    theta = jnp.array([1.0, 0.0, 0.0, 0.0, 0.017, 0.0, 2.0e-14])
    e_p, b_p = bound.whitened_residual_and_jacobian(theta)

    grad_neg_logp = jax.grad(lambda th: -bound.log_prior(th))(theta)
    np.testing.assert_allclose(np.asarray(b_p.T @ e_p), np.asarray(grad_neg_logp), rtol=1e-12, atol=1e-12)
    assert float((-b_p.T @ e_p)[6]) < 0.0


def test_predictor_applies_optical_time_bias(default_ephemeris):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)
    epoch = Time.from_tdb_jd(2460690.5, 0.0).tdb()
    element = KepElement.from_classical(
        tdb=epoch, a=2.35, e=0.28, inc=11.0, node=42.0, peri=115.0, m=25.0,
    )
    state = SmallBody.create(element, sun=sun).orbit0
    fm = ForceModel([NewtonianGravity((sun, earth))])
    integrator = GaussRadauIntegrator(order=15)

    t_start = Time.from_tdb_jd(2460670.5, 0.0).tdb()
    t_end = Time.from_tdb_jd(2460710.5, 0.0).tdb()
    target = SmallBody.create(state).propagate(t_start, t_end, fm, integrator)

    true_t = Time.from_tdb_jd(jnp.array([2460687.5, 2460692.5]), jnp.zeros(2))
    codes = np.array(["568", "G96"], dtype=str)
    ctx = LightTimeContext(sun=sun, earth=earth, shapiro_bodies=(sun,))
    path = compute_astrometric_vector(true_t, Site.from_code(codes), target, ctx)
    ra, dec = car2sph(correct_light_bending(sun, path))
    values = np.asarray(jnp.stack([ra, dec], axis=1), dtype=float)

    time_bias_s = np.array([-15.45, 12.25], dtype=float)
    biased_t = true_t + (time_bias_s / float(DAY_S))

    opt = OpticalObservationData(
        t=biased_t,
        trk_ids=np.array(["T0", "T1"], dtype=str),
        obs_mode_ids=np.full(2, ObsMode.CCD.id, dtype=int),
        values=values,
        uncertainties=np.full((2, 2), 1e-6, dtype=float),
        correlations=np.zeros(2, dtype=float),
        time_uncertainties=np.full(2, np.nan, dtype=float),
        rx_codes=codes,
        program_codes=np.full(2, "", dtype=str),
        catalog_codes=np.full(2, "", dtype=str),
        note_codes=np.full(2, "", dtype=str),
        magnitudes=np.full(2, np.nan, dtype=float),
        band_codes=np.full(2, "", dtype=str),
        sub_frames=np.full(2, "ICRF", dtype=str),
        indices=np.array([0, 1], dtype=int),
    )
    empty_rad = RadarObservationData(
        t=Time.from_tdb_jd(jnp.empty(0), jnp.empty(0)),
        obs_mode_ids=np.empty(0, dtype=int),
        values=np.empty(0, dtype=float),
        uncertainties=np.empty(0, dtype=float),
        rx_codes=np.empty(0, dtype=str),
        tx_codes=np.empty(0, dtype=str),
        tx_freq=np.empty(0, dtype=float),
        indices=np.empty(0, dtype=int),
    )
    biased_data = ObservationData("TIME_BIAS", opt, empty_rad)
    spec = ParameterSpec(BCRS, epoch, fm, None, sun=sun, earth=earth)
    theta = spec.pack(state)

    class _TimeBiasPolicy(DebiasPolicy):
        @property
        def name(self) -> str:
            return "time-bias"

        def bias(self, obs: ObservationData) -> DebiasResult:
            return DebiasResult(np.zeros((obs.num_optical, 2)), time_bias_s)

    uncorrected = ObservationPredictor.build(
        biased_data, debias_policy=NoDebiasPolicy(), integrator=integrator, sun=sun, earth=earth,
    ).residuals(theta, spec)
    corrected = ObservationPredictor.build(
        biased_data, debias_policy=_TimeBiasPolicy(), integrator=integrator, sun=sun, earth=earth,
    ).residuals(theta, spec)

    assert float(jnp.max(jnp.abs(uncorrected))) > 1e-7
    np.testing.assert_allclose(np.asarray(corrected), 0.0, atol=2e-12, rtol=0.0)


def test_orbit_comparison_geometry_and_event_matching():
    from difforb.ephemeris.compare import (
        EphemerisComparison,
        _angular_offsets_arcsec,
        _as_scalar_site,
        _match_events_to_reference,
    )
    from difforb.body import Site

    assert EphemerisComparison is not None

    # RA 0/360 wraparound at dec=60 deg: +0.01 deg across 0 deg -> +36*cos(60)=+18 arcsec
    d_lon, d_lat, d_sep = _angular_offsets_arcsec(0.005, 60.0, 359.995, 60.0)
    np.testing.assert_allclose(d_lon, 18.0, rtol=1e-6)
    np.testing.assert_allclose(d_lat, 0.0, atol=1e-12)
    np.testing.assert_allclose(d_sep, 18.0, rtol=1e-6)

    # Sub-microarcsecond accuracy via haversine (no float64 Cartesian chord cancellation)
    d_lon_u, d_lat_u, d_sep_u = _angular_offsets_arcsec(
        36.965284 - 1.255469e-7 / (3600.0 * np.cos(np.deg2rad(12.741002))),
        12.741002 - 7.407834e-8 / 3600.0,
        36.965284,
        12.741002,
    )
    np.testing.assert_allclose(d_sep_u, np.hypot(d_lon_u, d_lat_u), rtol=1e-7)

    # Non-finite coordinates (e.g. space observer azimuth/elevation) stay NaN even for reference
    d_nan = _angular_offsets_arcsec(float("nan"), float("nan"), float("nan"), float("nan"), is_reference=True)
    assert all(np.isnan(v) for v in d_nan)

    # Greedy 1-to-1 nearest-time event matching handles missing/extra events without misaligning
    matches = _match_events_to_reference(np.array([10.01, 50.0, 99.9]), np.array([10.0, 100.0]))
    assert matches == [0, None, 1]
    assert _match_events_to_reference(np.array([10.0]), np.array([])) == [None]

    # Batched Site rejected cleanly by _as_scalar_site
    with pytest.raises(ValueError):
        _as_scalar_site(Site.from_code(["327", "F51"]), "observer")
