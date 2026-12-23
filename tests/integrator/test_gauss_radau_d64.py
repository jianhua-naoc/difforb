from decimal import Decimal, localcontext

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from difforb.core.constants import GM_SUN
from difforb.core.d64 import (
    Double64,
    d64_abs,
    d64_add,
    d64_concatenate,
    d64_div,
    d64_dot,
    d64_jacfwd,
    d64_matmul,
    d64_mul,
    d64_rsqrt,
    d64_sqrt,
    d64_sub,
)
from difforb.core.precision import PrecisionOps
from difforb.dynamics.force_model import Force, ForceModel
from difforb.integrator import GaussRadauIntegrator
from difforb.integrator.base import BiDirectionalInterpolator
from difforb.integrator.gauss_radau import STATUS_SUCCESS
from difforb.integrator.gauss_radau_tables import GaussRadauTable

jax.config.update("jax_enable_x64", True)


def _d64_to_decimal(x: Double64) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 70
        return Decimal.from_float(float(x.hi)) + Decimal.from_float(float(x.lo))


class MultiPrecisionCentralGravity(Force):
    """Two-body central gravity operating natively in float64 or DD."""

    mu: Double64 | jax.Array
    precision: str = eqx.field(static=True)

    def __init__(self, mu, precision: str = "d64"):
        ops = PrecisionOps.from_name(precision)
        self.precision = ops.name
        self.mu = ops.ensure(mu)

    def __call__(self, tdb_jd1, tdb_jd2, state, args):
        ops = PrecisionOps.from_name(self.precision)
        pos, _ = state
        r2 = ops.dot(pos, pos)
        r_inv = ops.rsqrt(r2)
        r3_inv = r_inv * r_inv * r_inv
        return (-self.mu * r3_inv) * pos

    @property
    def shape(self):
        return ()


class MultiPrecisionConstantAcceleration(Force):
    """Constant acceleration operating natively in float64 or DD."""

    acceleration: Double64 | jax.Array
    precision: str = eqx.field(static=True)

    def __init__(self, acceleration, precision: str = "d64"):
        ops = PrecisionOps.from_name(precision)
        self.precision = ops.name
        self.acceleration = ops.ensure(acceleration)

    def __call__(self, tdb_jd1, tdb_jd2, state, args):
        return self.acceleration

    @property
    def shape(self):
        return self.acceleration.shape[:-1]


def _kepler_energy_d64(pos: Double64, vel: Double64, mu: Double64) -> Double64:
    v2 = d64_dot(vel, vel)
    r_inv = d64_rsqrt(d64_dot(pos, pos))
    return d64_sub(Double64(0.5 * v2.hi, 0.5 * v2.lo), d64_mul(mu, r_inv))


def _ang_mom_d64(pos: Double64, vel: Double64) -> Double64:
    lx = d64_sub(d64_mul(pos[1], vel[2]), d64_mul(pos[2], vel[1]))
    ly = d64_sub(d64_mul(pos[2], vel[0]), d64_mul(pos[0], vel[2]))
    lz = d64_sub(d64_mul(pos[0], vel[1]), d64_mul(pos[1], vel[0]))
    return Double64(jnp.stack([lx.hi, ly.hi, lz.hi]), jnp.stack([lx.lo, ly.lo, lz.lo]))


@pytest.mark.parametrize("order", [15, 19, 23, 27])
def test_gauss_radau_dd_tables_satisfy_orthogonal_and_inverse_identities(order):
    table = GaussRadauTable.from_order(order=order, precision="d64")
    m = (order - 1) // 2
    assert table.m == m
    assert table.h_sub.shape == (m,)

    with localcontext() as ctx:
        ctx.prec = 70
        for k in range(m):
            hk = _d64_to_decimal(table.h_sub[k])
            xk = Decimal(2) * hk - Decimal(1)
            pm, _ = GaussRadauTable._legendre_and_deriv(m, xk)
            pm1, _ = GaussRadauTable._legendre_and_deriv(m + 1, xk)
            assert abs(pm + pm1) < Decimal("1e-29")

    # C @ D == I_m (where b_update_mat is C^T).
    c_mat = Double64(table.b_update_mat.hi.T, table.b_update_mat.lo.T)
    prod = d64_matmul(c_mat, table.g_update_mat)
    eye = jnp.eye(m, dtype=jnp.float64)
    err = jnp.max(jnp.abs(d64_sub(prod, Double64.from_f64(eye)).to_f64()))
    assert float(err) < 5.0e-30


@pytest.mark.parametrize(
    ("order", "adaptive_mode"),
    [
        (15, 2),
        (15, 1),
        (19, 2),
        (23, 2),
    ],
)
def test_d64_gauss_radau_eccentric_orbit_conservation_and_reversibility(order, adaptive_mode):
    mu_d64 = Double64.from_f64(GM_SUN)
    # Eccentricity e = 0.5, a = 1.0 au starting at perihelion r = 0.5 au.
    # v_peri = sqrt(mu * (1 + e) / (a * (1 - e))) = sqrt(3 * mu).
    r_peri = Double64.from_f64(0.5)
    v_peri = d64_sqrt(d64_mul(Double64.from_f64(3.0), mu_d64))
    zero = Double64.from_f64(0.0)
    pos0 = Double64(jnp.stack([r_peri.hi, zero.hi, zero.hi]), jnp.stack([r_peri.lo, zero.lo, zero.lo]))
    vel0 = Double64(jnp.stack([zero.hi, v_peri.hi, zero.hi]), jnp.stack([zero.lo, v_peri.lo, zero.lo]))
    y0 = d64_concatenate([pos0, vel0], axis=0)

    force_model = ForceModel([MultiPrecisionCentralGravity(mu_d64, precision="d64")])
    integrator = GaussRadauIntegrator(
        order=order,
        tol=1.0e-16,
        max_steps=4096,
        precision="d64",
        initial_step=0.05,
        adaptive_mode=adaptive_mode,
    )

    t0_jd1 = Double64.from_f64(2460000.0)
    t0_jd2 = Double64.from_f64(0.5)
    span = Double64.from_f64(200.0)

    traj_fwd = integrator(
        force_model, y0, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t0_jd1, d64_add(t0_jd2, span)
    )
    assert int(traj_fwd.sol_fwd.status) == STATUS_SUCCESS
    pos1, vel1 = traj_fwd.evaluate(t0_jd1, d64_add(t0_jd2, span))

    # Energy and angular momentum conservation to ~1e-29 (far beyond float64 1e-16).
    e0 = _kepler_energy_d64(pos0, vel0, mu_d64)
    e1 = _kepler_energy_d64(pos1, vel1, mu_d64)
    rel_energy_err = float(d64_abs(d64_div(d64_sub(e1, e0), e0)).to_f64())

    l0 = _ang_mom_d64(pos0, vel0)
    l1 = _ang_mom_d64(pos1, vel1)
    dl = d64_sub(l1, l0)
    rel_ang_mom_err = float(d64_sqrt(d64_div(d64_dot(dl, dl), d64_dot(l0, l0))).to_f64())

    # Integrate backward from (pos1, vel1) back to t0 for time-reversibility check.
    y1 = d64_concatenate([pos1, vel1], axis=0)
    traj_bwd = integrator(
        force_model, y1, t0_jd1, d64_add(t0_jd2, span), t0_jd1, t0_jd2, t0_jd1, d64_add(t0_jd2, span)
    )
    pos_back, vel_back = traj_bwd.evaluate(t0_jd1, t0_jd2)
    pos_closure = float(jnp.max(jnp.abs(d64_sub(pos_back, pos0).to_f64())))
    vel_closure = float(jnp.max(jnp.abs(d64_sub(vel_back, vel0).to_f64())))

    assert rel_energy_err < 1.0e-28
    assert rel_ang_mom_err < 1.0e-28
    assert pos_closure < 1.0e-27
    assert vel_closure < 1.0e-28


def test_higher_order_radau19_uses_fewer_steps_than_ias15_in_d64():
    mu_d64 = Double64.from_f64(GM_SUN)
    r_peri = Double64.from_f64(0.5)
    v_peri = d64_sqrt(d64_mul(Double64.from_f64(3.0), mu_d64))
    zero = Double64.from_f64(0.0)
    y0 = d64_concatenate([
        Double64(jnp.stack([r_peri.hi, zero.hi, zero.hi]), jnp.stack([r_peri.lo, zero.lo, zero.lo])),
        Double64(jnp.stack([zero.hi, v_peri.hi, zero.hi]), jnp.stack([zero.lo, v_peri.lo, zero.lo])),
    ])
    force_model = ForceModel([MultiPrecisionCentralGravity(mu_d64, precision="d64")])
    t0_jd1 = Double64.from_f64(2460000.0)
    t0_jd2 = Double64.from_f64(0.5)
    t1_jd2 = Double64.from_f64(365.5)

    int15 = GaussRadauIntegrator(order=15, tol=1.0e-16, max_steps=4096, precision="d64", initial_step=0.05)
    int19 = GaussRadauIntegrator(order=19, tol=1.0e-16, max_steps=4096, precision="d64", initial_step=0.05)

    sol15 = int15(force_model, y0, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t0_jd1, t1_jd2)
    sol19 = int19(force_model, y0, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t0_jd1, t1_jd2)

    steps15 = int(sol15.sol_fwd.num_steps)
    steps19 = int(sol19.sol_fwd.num_steps)
    assert steps19 < steps15

    # Compare dense interior evaluation between order 15 and order 19.
    query = Double64.from_f64(180.75)
    p15, v15 = sol15.evaluate(t0_jd1, query)
    p19, v19 = sol19.evaluate(t0_jd1, query)
    assert float(jnp.max(jnp.abs(d64_sub(p15, p19).to_f64()))) < 1.0e-22
    assert float(jnp.max(jnp.abs(d64_sub(v15, v19).to_f64()))) < 1.0e-21


def test_d64_gauss_radau_stm_symplecticity_via_dd_jacfwd():
    mu_d64 = Double64.from_f64(GM_SUN)
    r_peri = Double64.from_f64(0.6)
    v_peri = d64_sqrt(d64_mul(Double64.from_f64(2.4), mu_d64))
    zero = Double64.from_f64(0.0)
    y0 = d64_concatenate([
        Double64(jnp.stack([r_peri.hi, zero.hi, zero.hi]), jnp.stack([r_peri.lo, zero.lo, zero.lo])),
        Double64(jnp.stack([zero.hi, v_peri.hi, zero.hi]), jnp.stack([zero.lo, v_peri.lo, zero.lo])),
    ])

    force_model = ForceModel([MultiPrecisionCentralGravity(mu_d64, precision="d64")])
    integrator = GaussRadauIntegrator(
        order=19, tol=1.0e-16, max_steps=1024, precision="d64", initial_step=0.05
    )
    t0_jd1 = Double64.from_f64(2460000.0)
    t0_jd2 = Double64.from_f64(0.5)
    t1_jd2 = Double64.from_f64(60.5)

    def propagate_state(state_d64):
        traj = integrator(force_model, state_d64, t0_jd1, t0_jd2, t0_jd1, t0_jd2, t0_jd1, t1_jd2)
        pos, vel = traj.evaluate(t0_jd1, t1_jd2)
        return d64_concatenate([pos, vel], axis=0)

    stm = jax.jit(lambda x: d64_jacfwd(propagate_state, x))(y0)
    assert stm.shape == (6, 6)

    # Canonical Hamiltonian STM must satisfy M^T J M = J to near-DD precision.
    j_np = jnp.block([
        [jnp.zeros((3, 3), dtype=jnp.float64), jnp.eye(3, dtype=jnp.float64)],
        [-jnp.eye(3, dtype=jnp.float64), jnp.zeros((3, 3), dtype=jnp.float64)],
    ])
    j_d64 = Double64.from_f64(j_np)
    stm_t = Double64(stm.hi.T, stm.lo.T)
    symp_err = d64_sub(d64_matmul(stm_t, d64_matmul(j_d64, stm)), j_d64)
    assert float(jnp.max(jnp.abs(symp_err.to_f64()))) < 1.0e-26


def test_d64_bidirectional_batch_and_grid_dispatch():
    acc = Double64.from_decimals([Decimal("2e-6"), Decimal("-3e-6"), Decimal("4e-6")])
    force_model = ForceModel([MultiPrecisionConstantAcceleration(acc, precision="d64")])
    integrator = GaussRadauIntegrator(order=15, tol=1.0e-16, max_steps=128, precision="d64", initial_step=0.1)

    y0 = Double64.from_f64(jnp.asarray([
        [1.0, 0.0, 0.0, 0.01, 0.02, 0.03],
        [2.0, -1.0, 0.5, -0.02, 0.01, 0.04],
    ], dtype=jnp.float64))
    t0_jd1 = Double64.from_f64(jnp.asarray([2460741.0, 2460741.0]))
    t0_jd2 = Double64.from_f64(jnp.asarray([0.5, 0.5]))

    traj = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        d64_sub(t0_jd2, Double64.from_f64(jnp.asarray([1.0, 2.0]))),
        t0_jd1,
        d64_add(t0_jd2, Double64.from_f64(jnp.asarray([2.0, 3.0]))),
    )
    assert isinstance(traj, BiDirectionalInterpolator)
    assert traj.shape == (2,)

    offsets = Double64.from_f64(jnp.asarray([1.5, -1.25]))
    pos, vel = traj.evaluate(t0_jd1, d64_add(t0_jd2, offsets))
    assert pos.shape == (2, 3)
    assert vel.shape == (2, 3)

    # Exact closed-form check to DD precision.
    for i in range(2):
        dt = offsets[i]
        p0_i = y0[i, :3]
        v0_i = y0[i, 3:6]
        expected_p = d64_add(
            d64_add(p0_i, d64_mul(v0_i, dt)),
            d64_mul(Double64(0.5 * acc.hi, 0.5 * acc.lo), d64_mul(dt, dt)),
        )
        expected_v = d64_add(v0_i, d64_mul(acc, dt))
        assert float(jnp.max(jnp.abs(d64_sub(pos[i], expected_p).to_f64()))) < 1.0e-30
        assert float(jnp.max(jnp.abs(d64_sub(vel[i], expected_v).to_f64()))) < 1.0e-30



