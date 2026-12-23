from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from difforb.body.ephbody import EphemerisBody
from difforb.core.d64 import Double64, as_d64, d64_abs, d64_jacfwd, d64_sub
from difforb.dynamics.dynamic_system import DynamicSystem
from difforb.dynamics.force_model import (
    CometOutgassingEffect,
    EarthJ2Perturbation,
    EmpiricalRadiationPressure,
    EmpiricalYarkovskyEffect,
    ForceModel,
    NewtonianGravity,
    PPNGravity,
    RTNDistanceLawNonGravEffect,
    SolarJ2Perturbation,
    compute_newtonian_acceleration,
    compute_ppn_acceleration,
)
from difforb.integrator import GaussRadauIntegrator
from difforb.spk.spk import Ephemeris

jax.config.update("jax_enable_x64", True)

DE441_EXCERPT = Path(__file__).resolve().parents[1] / "data/spk/de441_2017_2025_excerpt.bsp"


def _d64_to_decimal(x: Double64) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 70
        return Decimal.from_float(float(x.hi)) + Decimal.from_float(float(x.lo))


def _max_d64_diff(a: Double64, b: Double64) -> float:
    d = d64_abs(d64_sub(as_d64(a), as_d64(b)))
    return float(jnp.max(d.to_f64()))


def test_d64_newtonian_acceleration_matches_70digit_decimal():
    with localcontext() as ctx:
        ctx.prec = 70
        r_i_dec = [Decimal("1.12345678901234567890123456789"), Decimal("-0.43210987654321098765432109876"), Decimal("0.2")]
        r_others_dec = [
            [Decimal("0.001"), Decimal("-0.002"), Decimal("0.0005")],
            [Decimal("-4.5"), Decimal("2.25"), Decimal("-0.125")],
            [Decimal("0.8"), Decimal("0.6"), Decimal("0.01")],
        ]
        mu_dec = [Decimal("2.9591220828411951e-4"), Decimal("2.8253458252257912e-7"), Decimal("8.887692446707103e-10")]

        r_i_d64 = Double64.from_decimals(r_i_dec)
        r_others_d64 = Double64.from_decimals(r_others_dec)
        mu_d64 = Double64.from_decimals(mu_dec)

        acc_d64 = compute_newtonian_acceleration(r_i_d64, r_others_d64, mu_d64)
        assert isinstance(acc_d64, Double64)

        # Reference Newtonian acceleration in 70-digit Decimal.
        ref_acc = [Decimal(0)] * 3
        for j in range(3):
            diff = [r_others_dec[j][k] - r_i_dec[k] for k in range(3)]
            r2 = sum(c * c for c in diff)
            r3 = r2 * r2.sqrt()
            for k in range(3):
                ref_acc[k] += mu_dec[j] * diff[k] / r3

        for k in range(3):
            rel = float(abs(_d64_to_decimal(acc_d64[k]) - ref_acc[k]) / abs(ref_acc[k]))
            assert rel < 1.0e-30


def test_d64_ppn_accuracy_and_consistency():
    if not DE441_EXCERPT.exists():
        pytest.skip("local DE441 SPK excerpt is not installed")

    eph = Ephemeris(str(DE441_EXCERPT))
    bodies = [EphemerisBody(name, eph=eph) for name in ("sun", "earth", "moon", "jupiter barycenter")]
    ppn = PPNGravity(bodies)

    t1 = Double64.from_f64(2459000.0)
    t2 = Double64.from_decimal("0.250000000000000000123456789")
    pos = Double64.from_decimals([Decimal("1.05"), Decimal("0.32"), Decimal("-0.08")])
    vel = Double64.from_decimals([Decimal("-0.004"), Decimal("0.016"), Decimal("0.002")])

    bg = ppn._prepare(t1, t2)
    acc_d64 = ppn._evaluate_prepared((pos, vel), bg)
    acc_direct = compute_ppn_acceleration(pos, vel, bg[0], bg[1], bg[2], ppn.gms, bg[3])
    acc_f64 = ppn(
        t1.to_f64(),
        t2.to_f64(),
        (pos.to_f64(), vel.to_f64()),
        args=None,
    )

    assert isinstance(acc_d64, Double64)
    assert _max_d64_diff(acc_direct, acc_d64) == 0.0
    assert float(jnp.max(jnp.abs(acc_d64.to_f64() - acc_f64))) / float(jnp.max(jnp.abs(acc_f64))) < 1.0e-14


def test_d64_force_model_prepare_matches_direct_call_all_forces():
    if not DE441_EXCERPT.exists():
        pytest.skip("local DE441 SPK excerpt is not installed")

    eph = Ephemeris(str(DE441_EXCERPT))
    sun = EphemerisBody("sun", eph=eph)
    earth = EphemerisBody("earth", eph=eph)
    jupiter = EphemerisBody("jupiter barycenter", eph=eph)

    t0_jd1 = jnp.asarray(2459000.0, dtype=jnp.float64)
    t0_jd2 = jnp.asarray(0.5, dtype=jnp.float64)
    t_off = Double64.from_decimal("1.2345678901234567890123456789")
    earth_pos, earth_vel = earth._bcrs_pv_jd(Double64.from_f64(2459001.0), Double64.from_f64(0.73))
    pos = earth_pos + Double64.from_f64(jnp.asarray([0.02, -0.01, 0.005]))
    vel = earth_vel + Double64.from_f64(jnp.asarray([0.001, 0.002, -0.0005]))
    state = (pos, vel)

    model = ForceModel([
        PPNGravity([sun, earth]),
        NewtonianGravity([jupiter]),
        SolarJ2Perturbation(sun),
        EarthJ2Perturbation(earth, pole_unit_vec=jnp.asarray([0.002, 0.001, 1.0])),
        RTNDistanceLawNonGravEffect(sun, A1=1.0e-10, A2=-2.0e-10, A3=3.0e-10),
        EmpiricalYarkovskyEffect(sun, A2=5.0e-14),
        EmpiricalRadiationPressure(sun, A1=7.0e-13),
        CometOutgassingEffect(sun, A1=1.0e-11, DT=5.0),
    ])

    assert model._is_preparable
    assert all(f._is_preparable for f in model.forces)

    class _CustomGravity(NewtonianGravity):
        def __call__(self, tdb_jd1, tdb_jd2, state, args):
            return super().__call__(tdb_jd1, tdb_jd2, state, args) * 2.0

    custom = _CustomGravity([jupiter])
    assert not custom._is_preparable
    assert not ForceModel([custom])._is_preparable

    direct = model(t_off, state, args=(t0_jd1, t0_jd2))
    prepared = model._prepare(t_off, (t0_jd1, t0_jd2))
    reused = model._evaluate_prepared(state, (t0_jd1, t0_jd2), prepared)
    assert isinstance(direct, Double64)
    assert isinstance(reused, Double64)
    assert _max_d64_diff(direct, reused) == 0.0


def test_d64_de441_solar_system_reversibility_and_stm():
    if not DE441_EXCERPT.exists():
        pytest.skip("local DE441 SPK excerpt is not installed")

    eph = Ephemeris(str(DE441_EXCERPT))
    system = DynamicSystem()
    for name in ("sun", "mercury barycenter", "venus barycenter", "earth", "moon", "mars barycenter", "jupiter barycenter"):
        system.add_body(EphemerisBody(name, eph=eph), use_ppn=True)
    force_model = system.build_force_model()

    t0_jd1 = jnp.asarray(2459000.0, dtype=jnp.float64)
    t0_jd2 = jnp.asarray(0.0, dtype=jnp.float64)
    t1_jd1 = jnp.asarray(2459060.0, dtype=jnp.float64)
    t1_jd2 = jnp.asarray(0.0, dtype=jnp.float64)

    # Near-Earth asteroid-like BCRS state (~1.3 AU, moderate eccentricity).
    earth_pos, earth_vel = EphemerisBody("earth", eph=eph)._bcrs_pv_jd(t0_jd1, t0_jd2)
    y0 = jnp.concatenate([earth_pos + jnp.asarray([0.25, 0.15, 0.05]), earth_vel + jnp.asarray([-0.002, 0.003, 0.001])])

    # Use PRS23 (adaptive_mode=2) as recommended for SPK-backed DD propagation.
    integrator = GaussRadauIntegrator(
        order=19,
        precision="d64",
        tol=1.0e-18,
        adaptive_mode=2,
        initial_step=1.0,
        max_steps=512,
    )

    # Forward propagation 60 days, then backward 60 days using DD state.
    interp_fwd = integrator(force_model, y0, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t1_jd1, t1_jd2)
    pos_mid, vel_mid = interp_fwd.evaluate(t1_jd1, t1_jd2)
    assert isinstance(pos_mid, Double64)
    assert isinstance(vel_mid, Double64)
    y_mid_d64 = Double64(
        jnp.concatenate([pos_mid.hi, vel_mid.hi]),
        jnp.concatenate([pos_mid.lo, vel_mid.lo]),
    )

    interp_bwd = integrator(force_model, y_mid_d64, t1_jd1, t1_jd2, t0_jd1, t0_jd2, t1_jd1, t1_jd2)
    pos_back, vel_back = interp_bwd.evaluate(t0_jd1, t0_jd2)

    pos_err = _max_d64_diff(pos_back, Double64.from_f64(y0[:3]))
    vel_err = _max_d64_diff(vel_back, Double64.from_f64(y0[3:]))
    assert pos_err < 1.0e-19
    assert vel_err < 1.0e-20

    # Verify d64_jacfwd produces a finite, accurate 6x6 STM on the real DE441 system.
    t_short_jd1 = jnp.asarray(2459010.0, dtype=jnp.float64)

    def propagate_short(y0_d64):
        interp = integrator(force_model, y0_d64, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t_short_jd1, t0_jd2)
        p, v = interp.evaluate(t_short_jd1, t0_jd2)
        return Double64(jnp.concatenate([p.hi, v.hi]), jnp.concatenate([p.lo, v.lo]))

    stm = jax.jit(lambda x: d64_jacfwd(propagate_short, x))(Double64.from_f64(y0))
    assert stm.shape == (6, 6)
    stm_f64 = stm.to_f64()
    assert bool(jnp.all(jnp.isfinite(stm_f64)))

    integrator_f64 = GaussRadauIntegrator(order=15, precision="f64", tol=1.0e-12, adaptive_mode=2, initial_step=1.0, max_steps=512)

    def propagate_short_f64(y0_f64):
        interp = integrator_f64(force_model, y0_f64, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t_short_jd1, t0_jd2)
        p, v = interp.evaluate(t_short_jd1, t0_jd2)
        return jnp.concatenate([p, v])

    stm_ref = jax.jit(jax.jacfwd(propagate_short_f64))(y0)
    assert float(jnp.max(jnp.abs(stm_f64 - stm_ref))) < 1.0e-10


@pytest.mark.parametrize("order", [21, 23])
def test_d64_high_order_prs23_resolves_de441_venus_close_flyby(order):
    if not DE441_EXCERPT.exists():
        pytest.skip("local DE441 SPK excerpt is not installed")

    eph = Ephemeris(str(DE441_EXCERPT))
    system = DynamicSystem()
    for name in ("sun", "venus barycenter", "earth"):
        system.add_body(EphemerisBody(name, eph=eph), use_ppn=True)
    force_model = system.build_force_model()

    t0_jd1 = jnp.asarray(2459000.0, dtype=jnp.float64)
    t0_jd2 = jnp.asarray(0.0, dtype=jnp.float64)
    t1_jd1 = jnp.asarray(2459060.0, dtype=jnp.float64)
    t1_jd2 = jnp.asarray(0.0, dtype=jnp.float64)

    # This NEA state passes within ~0.0108 au of Venus around t = 30 d.
    earth_pos, earth_vel = EphemerisBody("earth", eph=eph)._bcrs_pv_jd(t0_jd1, t0_jd2)
    y0 = jnp.concatenate([earth_pos + jnp.asarray([0.25, 0.15, 0.05]), earth_vel + jnp.asarray([-0.002, 0.003, 0.001])])

    integrator = GaussRadauIntegrator(
        order=order,
        precision="d64",
        tol=1.0e-18,
        adaptive_mode=2,
        initial_step=1.0,
        max_steps=512,
    )
    interp_fwd = integrator(force_model, y0, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t1_jd1, t1_jd2)
    pos_mid, vel_mid = interp_fwd.evaluate(t1_jd1, t1_jd2)
    y_mid_d64 = Double64(
        jnp.concatenate([pos_mid.hi, vel_mid.hi]),
        jnp.concatenate([pos_mid.lo, vel_mid.lo]),
    )
    interp_bwd = integrator(force_model, y_mid_d64, t1_jd1, t1_jd2, t0_jd1, t0_jd2, t1_jd1, t1_jd2)
    pos_back, _ = interp_bwd.evaluate(t0_jd1, t0_jd2)

    pos_err = _max_d64_diff(pos_back, Double64.from_f64(y0[:3]))
    assert pos_err < 1.0e-17
