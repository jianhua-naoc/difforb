import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from difforb.astrometry.data import (
    ObsMode,
    ObsType,
    ObservationData,
    OpticalObservationData,
    RadarObservationData,
)
from difforb.astrometry.debias import DebiasResult, NoDebiasPolicy
from difforb.astrometry.reduction.lt import LightTimeContext
from difforb.astrometry.reduction.optical import compute_astrometric_vector, correct_light_bending
from difforb.astrometry.reduction.radar import compute_radar_obs
from difforb.astrometry.weight import ADESWeightPolicy
from difforb.body.ephbody import EphemerisBody
from difforb.body.site import Site
from difforb.body.smallbody import SmallBody
from difforb.core.d64 import Double64
from difforb.core.element import KepElement
from difforb.core.state.frame import BCRS, GCRS, HELIO_ICRS
from difforb.core.state.state import State
from difforb.core.time.timescale import Time
from difforb.dynamics.dynamic_system import DynamicSystem
from difforb.dynamics.force_model import EmpiricalYarkovskyEffect, ForceModel
from difforb.ephemeris import EphemerisGenerator
from difforb.integrator import GaussRadauIntegrator
from difforb.od.dc.prediction import AstrometryMeasurementModel
from difforb.od.dc.solver import DCSolver
from difforb.od.outlier.policy import InteractiveOutlierPolicy
from difforb.utils import car2sph

EPOCH_TDB_JD = 2459000.5
OPTICAL_OFFSETS = jnp.asarray([-15.0, -5.0, 5.0, 15.0], dtype=jnp.float64)
OPTICAL_CODES = np.asarray(["568", "G96", "F51", "703"], dtype=str)
RADAR_OFFSETS = jnp.asarray([-2.0, 2.0], dtype=jnp.float64)
RADAR_CODES = np.asarray(["-14", "-14"], dtype=object)
RADAR_FREQ = np.asarray([2380.0e6, 2380.0e6], dtype=float)


def _build_solar_system(eph, *, include_yarkovsky: bool = False):
    sun = EphemerisBody("sun", eph=eph)
    earth = EphemerisBody("earth", eph=eph)
    system = DynamicSystem()
    for name in (
        "sun",
        "mercury barycenter",
        "venus barycenter",
        "earth",
        "moon",
        "mars barycenter",
        "jupiter barycenter",
    ):
        system.add_body(EphemerisBody(name, eph=eph), use_ppn=True)
    force_model = system.build_force_model()
    if include_yarkovsky:
        force_model = ForceModel([*force_model.forces, EmpiricalYarkovskyEffect(sun, A2=1.0e-13)])
    tdb0 = Time.from_tdb_jd(EPOCH_TDB_JD, 0.0).tdb()
    element = KepElement.from_classical(
        tdb=tdb0, a=1.35, e=0.25, inc=8.0, node=50.0, peri=110.0, m=30.0,
    )
    true_state = SmallBody.create(element, sun=sun).orbit0
    return sun, earth, force_model, true_state


def _build_mixed_observations(sun, earth, true_state, force_model, integrator):
    t_start = Time.from_tdb_jd(EPOCH_TDB_JD - 30.0, 0.0).tdb()
    t_end = Time.from_tdb_jd(EPOCH_TDB_JD + 30.0, 0.0).tdb()
    target = SmallBody.create(true_state).propagate(t_start, t_end, force_model, integrator)

    opt_t = Time.from_tdb_jd(EPOCH_TDB_JD + OPTICAL_OFFSETS, jnp.zeros_like(OPTICAL_OFFSETS))
    opt_ctx = LightTimeContext(sun=sun, earth=earth, shapiro_bodies=(sun,))
    opt_path = compute_astrometric_vector(opt_t, Site.from_code(OPTICAL_CODES), target, opt_ctx)
    ra, dec = car2sph(correct_light_bending(sun, opt_path))
    opt_values = np.asarray(jnp.stack([ra, dec], axis=1), dtype=float)

    rad_t = Time.from_tdb_jd(EPOCH_TDB_JD + RADAR_OFFSETS, jnp.zeros_like(RADAR_OFFSETS))
    rad_ctx = LightTimeContext(
        sun=sun, earth=earth, atmos_cor_enable=True, corona_cor_enable=True, shapiro_bodies=(sun,),
    )
    rad_obs = compute_radar_obs(
        rad_t, target, Site.from_code(RADAR_CODES), Site.from_code(RADAR_CODES), jnp.asarray(RADAR_FREQ), rad_ctx,
    )
    rad_values = np.asarray([float(rad_obs.delay[0]), float(rad_obs.doppler_shift[1])], dtype=float)

    data = ObservationData(
        name="synthetic-d64-mixed",
        optical=OpticalObservationData(
            t=opt_t,
            trk_ids=np.asarray([f"T{i}" for i in range(len(OPTICAL_CODES))], dtype=object),
            obs_type_ids=np.full(len(OPTICAL_CODES), ObsType.OPTICAL.id, dtype=int),
            obs_mode_ids=np.full(len(OPTICAL_CODES), ObsMode.CCD.id, dtype=int),
            values=opt_values,
            uncertainties=np.full((len(OPTICAL_CODES), 2), np.deg2rad(0.1 / 3600.0), dtype=float),
            correlations=np.zeros(len(OPTICAL_CODES), dtype=float),
            time_uncertainties=np.full(len(OPTICAL_CODES), np.nan, dtype=float),
            rx_codes=OPTICAL_CODES,
            program_codes=np.asarray([""] * len(OPTICAL_CODES), dtype=object),
            catalog_codes=np.asarray([""] * len(OPTICAL_CODES), dtype=object),
            note_codes=np.asarray([""] * len(OPTICAL_CODES), dtype=object),
            magnitudes=np.full(len(OPTICAL_CODES), np.nan, dtype=float),
            band_codes=np.asarray([""] * len(OPTICAL_CODES), dtype=object),
            sub_frames=np.asarray(["ICRF"] * len(OPTICAL_CODES), dtype=object),
            input_indices=np.arange(len(OPTICAL_CODES), dtype=int),
        ),
        radar=RadarObservationData(
            t=rad_t,
            obs_type_ids=np.asarray([ObsType.RADAR.id, ObsType.RADAR.id], dtype=int),
            obs_mode_ids=np.asarray([ObsMode.DELAY_CENTER.id, ObsMode.DOPPLER_CENTER.id], dtype=int),
            values=rad_values,
            uncertainties=np.asarray([1.0, 0.1], dtype=float),
            rx_codes=RADAR_CODES,
            tx_codes=RADAR_CODES,
            tx_freq=RADAR_FREQ,
            input_indices=np.asarray([4, 5], dtype=int),
        ),
    )
    return data, target


def test_d64_smallbody_state_and_ephemeris_generator(default_ephemeris):
    sun, earth, force_model, true_state = _build_solar_system(default_ephemeris)
    integrator = GaussRadauIntegrator(order=19, tol=1.0e-16, max_steps=1024, precision="d64", initial_step=0.2)
    t_start = Time.from_tdb_jd(EPOCH_TDB_JD - 30.0, 0.0).tdb()
    t_end = Time.from_tdb_jd(EPOCH_TDB_JD + 30.0, 0.0).tdb()

    body = SmallBody.create(true_state).propagate(t_start, t_end, force_model, integrator)

    # Low-level trajectory and Double64-time queries preserve full Double64 precision.
    pos_d64, vel_d64 = body.trajectory(t_end.jd1, t_end.jd2)
    assert isinstance(pos_d64, Double64)
    assert isinstance(vel_d64, Double64)
    pos_d64_pv, vel_d64_pv = body._bcrs_pv_jd(Double64.from_f64(t_end.jd1), Double64.from_f64(t_end.jd2))
    assert isinstance(pos_d64_pv, Double64)
    assert isinstance(vel_d64_pv, Double64)

    # High-level State and EphemerisGenerator receive float64 rounded once from Double64.
    state_bcrs = body.state(t_end, frame=BCRS)
    state_helio = body.state(t_end, frame=HELIO_ICRS, sun=sun)
    state_gcrs = body.state(t_end, frame=GCRS, earth=earth)
    assert not isinstance(state_bcrs.pos, Double64)
    assert float(jnp.max(jnp.abs(state_bcrs.pos - pos_d64.to_f64()))) == 0.0
    assert float(jnp.max(jnp.abs(state_bcrs.vel - vel_d64.to_f64()))) == 0.0
    assert jnp.all(jnp.isfinite(state_helio.pos))
    assert jnp.all(jnp.isfinite(state_gcrs.pos))

    gen = EphemerisGenerator(body)
    t_grid = Time.from_tdb_jd(EPOCH_TDB_JD + jnp.asarray([-10.0, 0.0, 10.0]), jnp.zeros(3))
    obs_site = Site.from_code("568")
    radar_site = Site.from_code("-14")

    vt = gen.vector_table(t_grid, obs_site)
    ot = gen.optical_table(t_grid, obs_site)
    rt = gen.radar_table(t_grid, rx=radar_site, tx=radar_site, tx_freq=2380.0e6)
    et = gen.elements_table(t_grid.tdb())
    ap = gen.find_apsides(t_start, t_end, center=sun, max_events=4)
    ca = gen.find_close_approaches(t_start, t_end, center=earth, max_distance=5.0, max_events=4)

    assert vt.shape == (3,)
    assert ot.shape == (3,)
    assert rt.shape == (3,)
    assert et.shape == (3,)
    assert ap.shape == (4,)
    assert ca.shape == (4,)
    assert jnp.all(jnp.isfinite(ot.astrometric_ra))
    assert jnp.all(jnp.isfinite(rt.radar_delay))
    assert jnp.all(jnp.isfinite(rt.radar_doppler))


def test_d64_measurement_model_mixed_optical_radar_jacobian(default_ephemeris):
    sun, earth, force_model, true_state = _build_solar_system(default_ephemeris, include_yarkovsky=True)
    int_d64 = GaussRadauIntegrator(order=19, tol=1.0e-16, max_steps=1024, precision="d64", initial_step=0.2)
    int_f64 = GaussRadauIntegrator(order=15, tol=1.0e-12, max_steps=1024, precision="f64", initial_step=0.2)

    data, _ = _build_mixed_observations(sun, earth, true_state, force_model, int_d64)
    model = AstrometryMeasurementModel.build(
        data, true_state.tdb, sun, earth, DebiasResult(np.zeros((len(OPTICAL_CODES), 2))),
    )
    params = jnp.concatenate([true_state.array.squeeze(), force_model.get_all_estimated_params()])

    jac_d64, res_d64, rates_d64 = model.compute_jacobian_with_residuals_and_optical_rates(params, force_model, int_d64)
    jac_f64, _, _ = model.compute_jacobian_with_residuals_and_optical_rates(params, force_model, int_f64)

    assert float(jnp.max(jnp.abs(res_d64))) == 0.0
    assert jac_d64.shape == (10, 7)
    assert rates_d64.shape == (4, 2)
    assert jnp.all(jnp.isfinite(jac_d64))
    # All optical, radar delay, radar Doppler (2nd-order AD), and A2 columns agree tightly.
    rel_diff = np.abs(np.asarray(jac_d64 - jac_f64)) / np.maximum(np.abs(np.asarray(jac_f64)), 1.0e-12)
    assert float(np.max(rel_diff)) < 1.0e-11


def test_d64_dcsolver_mixed_optical_radar_and_solver_jit(default_ephemeris):
    sun, earth, force_model, true_state = _build_solar_system(default_ephemeris)
    int_d64 = GaussRadauIntegrator(order=19, tol=1.0e-16, max_steps=1024, precision="d64", initial_step=0.2)
    data, _ = _build_mixed_observations(sun, earth, true_state, force_model, int_d64)

    init_state = State(
        true_state.tdb,
        true_state.pos + jnp.asarray([5.0e-7, -4.0e-7, 3.0e-7]),
        true_state.vel + jnp.asarray([-2.0e-8, 1.5e-8, -1.0e-8]),
        BCRS,
    )

    result_host = DCSolver(lsq_max_iters=15, solver_jit=False, sun=sun, earth=earth).solve(
        data,
        init_state,
        force_model,
        int_d64,
        ADESWeightPolicy(),
        NoDebiasPolicy(),
        InteractiveOutlierPolicy(auto_rejecter=None, enable_auto_rejecter=False, max_iters=1),
    )
    assert float(jnp.max(jnp.abs(result_host.estimate.orbit.pos - true_state.pos))) < 1.0e-12
    assert float(jnp.max(jnp.abs(result_host.estimate.orbit.vel - true_state.vel))) < 1.0e-13
    assert float(result_host.normalized_residual_rms) < 1.0e-6

    # Verify compiled solver_jit=True path on optical-only data.
    empty_radar = RadarObservationData(
        t=Time.from_tdb_jd(jnp.asarray([], dtype=float), jnp.asarray([], dtype=float)),
        obs_type_ids=np.asarray([], dtype=int),
        obs_mode_ids=np.asarray([], dtype=int),
        values=np.empty((0,), dtype=float),
        uncertainties=np.empty((0,), dtype=float),
        rx_codes=np.asarray([], dtype=object),
        tx_codes=np.asarray([], dtype=object),
        tx_freq=np.empty((0,), dtype=float),
        input_indices=np.asarray([], dtype=int),
    )
    opt_only_data = ObservationData(name="synthetic-d64-opt", optical=data.optical, radar=empty_radar)
    result_host_opt = DCSolver(lsq_max_iters=15, solver_jit=False, sun=sun, earth=earth).solve(
        opt_only_data,
        init_state,
        force_model,
        int_d64,
        ADESWeightPolicy(),
        NoDebiasPolicy(),
        InteractiveOutlierPolicy(auto_rejecter=None, enable_auto_rejecter=False, max_iters=1),
    )
    result_jit = DCSolver(lsq_max_iters=15, solver_jit=True, sun=sun, earth=earth).solve(
        opt_only_data,
        init_state,
        force_model,
        int_d64,
        ADESWeightPolicy(),
        NoDebiasPolicy(),
        InteractiveOutlierPolicy(auto_rejecter=None, enable_auto_rejecter=False, max_iters=1),
    )
    assert float(jnp.max(jnp.abs(result_jit.estimate.orbit.pos - result_host_opt.estimate.orbit.pos))) < 1.0e-14
    assert float(jnp.max(jnp.abs(result_jit.estimate.orbit.vel - result_host_opt.estimate.orbit.vel))) < 1.0e-15
    assert float(result_jit.normalized_residual_rms) < 1.0e-3
