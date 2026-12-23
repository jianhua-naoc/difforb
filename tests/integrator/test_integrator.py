import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from difforb.core.constants import GM_SUN
from difforb.core.element import KepElement
from difforb.core.time.timescale import Time
from difforb.dynamics.force_model import Force, ForceModel
from difforb.dynamics.two_body import kepler_propagate
from difforb.integrator import (
    BiDirectionalInterpolator,
    GaussRadauIntegrator,
    GaussRadauStepSizeController,
    NumericalIntegrator,
    RungeKuttaIntegrator,
)
from tests.assertions import assert_allclose

jax.config.update("jax_enable_x64", True)


def _static_array_warning_messages(caught) -> list[str]:
    return [
        str(w.message)
        for w in caught
        if "A JAX array is being set as static" in str(w.message)
    ]


class CentralGravityForce(Force):
    mu: float = eqx.field(static=True)

    def __init__(self, mu):
        self.mu = float(mu)

    def __call__(self, tdb_jd1, tdb_jd2, state, args):
        pos, _ = state
        r = jnp.linalg.norm(pos)
        return -self.mu * pos / (r * r * r)

    @property
    def shape(self):
        return ()


class ConstantAccelerationForce(Force):
    acceleration: jax.Array

    def __init__(self, acceleration):
        self.acceleration = jnp.asarray(acceleration, dtype=float)

    def __call__(self, tdb_jd1, tdb_jd2, state, args):
        return self.acceleration

    @property
    def shape(self):
        return self.acceleration.shape[:-1]


@pytest.mark.parametrize(
    ("integrator", "pos_atol", "vel_atol"),
    [
        (GaussRadauIntegrator(order=15, tol=1.0e-12, initial_step=0.05, max_steps=4096), 3.0e-11, 3.0e-12),
        (GaussRadauIntegrator(order=19, tol=1.0e-12, initial_step=0.05, max_steps=4096), 3.0e-11, 3.0e-12),
        (RungeKuttaIntegrator(method="DOPRI8", tol=1.0e-12, initial_step=0.05, max_steps=4096), 3.0e-11, 3.0e-12),
        (RungeKuttaIntegrator(method="DOPRI5", tol=1.0e-11, initial_step=0.05, max_steps=4096), 3.0e-10, 3.0e-11),
    ],
)
def test_integrator_two_body_against_kepler_propagate(integrator, pos_atol, vel_atol):
    tdb = Time.from_tdb_jd(2460741.5, 0.0).tdb()
    element = KepElement.from_classical(
        tdb=tdb,
        a=2.1,
        e=0.25,
        inc=12.0,
        node=75.0,
        peri=140.0,
        m=35.0,
    )
    state = element.state()
    y0 = jnp.concatenate([state.pos, state.vel])
    t0_jd1 = jnp.asarray(2460741.0, dtype=float)
    t0_jd2 = jnp.asarray(0.5, dtype=float)
    force_model = ForceModel([CentralGravityForce(GM_SUN)])

    assert isinstance(integrator, NumericalIntegrator)

    trajectory = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        t0_jd2 - 12.0,
        t0_jd1,
        t0_jd2 + 18.0,
    )
    offsets = jnp.asarray([-10.0, 0.0, 15.0], dtype=float)
    actual_pos, actual_vel = trajectory.evaluate(t0_jd1, t0_jd2 + offsets)
    expected_pos, expected_vel = kepler_propagate(
        jnp.broadcast_to(state.pos, (offsets.shape[0], 3)),
        jnp.broadcast_to(state.vel, (offsets.shape[0], 3)),
        offsets,
        GM_SUN,
    )

    assert isinstance(trajectory, BiDirectionalInterpolator)
    assert trajectory.shape == ()
    assert_allclose(actual_pos, expected_pos, atol=pos_atol, rtol=0.0)
    assert_allclose(actual_vel, expected_vel, atol=vel_atol, rtol=0.0)


def test_integrator_constant_acceleration_closed_form():
    acceleration = jnp.asarray([2.0e-6, -3.0e-6, 4.0e-6], dtype=float)
    force_model = ForceModel([ConstantAccelerationForce(acceleration)])
    integrator = RungeKuttaIntegrator(method="DOPRI8", tol=1.0e-13, initial_step=0.05, max_steps=4096)
    pos0 = jnp.asarray([1.0, -2.0, 0.5], dtype=float)
    vel0 = jnp.asarray([0.01, 0.02, -0.03], dtype=float)
    y0 = jnp.concatenate([pos0, vel0])
    t0_jd1 = jnp.asarray(2460741.0, dtype=float)
    t0_jd2 = jnp.asarray(0.5, dtype=float)

    trajectory = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        t0_jd2 - 2.0,
        t0_jd1,
        t0_jd2 + 3.0,
    )
    offsets = jnp.asarray([-1.5, 0.0, 2.5], dtype=float)
    actual_pos, actual_vel = trajectory.evaluate(t0_jd1, t0_jd2 + offsets)
    expected_pos = pos0 + offsets[:, None] * vel0 + 0.5 * offsets[:, None] * offsets[:, None] * acceleration
    expected_vel = vel0 + offsets[:, None] * acceleration

    assert_allclose(actual_pos, expected_pos, atol=1.0e-13, rtol=0.0)
    assert_allclose(actual_vel, expected_vel, atol=1.0e-13, rtol=0.0)


def test_integrator_bidirectional_forward_derivative():
    force_model = ForceModel([ConstantAccelerationForce([2.0e-6, -3.0e-6, 4.0e-6])])
    integrator = GaussRadauIntegrator(tol=1.0e-12, initial_step=0.05, max_steps=128)
    y0 = jnp.asarray([1.0, -2.0, 0.5, 0.01, 0.02, -0.03], dtype=float)
    t0_jd1 = jnp.asarray(2460741.0, dtype=float)
    t0_jd2 = jnp.asarray(0.5, dtype=float)
    offsets = jnp.asarray([-1.25, 2.75], dtype=float)

    def evaluate(state):
        trajectory = integrator(
            force_model,
            state,
            t0_jd1,
            t0_jd2,
            t0_jd1,
            t0_jd2 - 1.5,
            t0_jd1,
            t0_jd2 + 3.0,
        )
        pos, vel = trajectory.evaluate(t0_jd1, t0_jd2 + offsets)
        return jnp.concatenate([pos, vel], axis=-1)

    jacobian = jax.jacfwd(evaluate)(y0)
    identity = jnp.eye(3, dtype=float)
    expected = jnp.zeros((offsets.size, 6, 6), dtype=float)
    expected = expected.at[:, :3, :3].set(identity)
    expected = expected.at[:, :3, 3:].set(offsets[:, None, None] * identity)
    expected = expected.at[:, 3:, 3:].set(identity)

    assert_allclose(jacobian, expected, atol=2.0e-13, rtol=0.0)


def test_bidirectional_interpolator_coverage_and_reversed_span():
    acceleration = jnp.asarray([1.0e-6, 0.0, -2.0e-6], dtype=float)
    force_model = ForceModel([ConstantAccelerationForce(acceleration)])
    integrator = RungeKuttaIntegrator(method="DOPRI8", tol=1.0e-13, initial_step=0.05, max_steps=4096)
    pos0 = jnp.asarray([0.2, -0.3, 0.4], dtype=float)
    vel0 = jnp.asarray([0.005, -0.006, 0.007], dtype=float)
    y0 = jnp.concatenate([pos0, vel0])
    t0_jd1 = jnp.asarray(2460741.0, dtype=float)
    t0_jd2 = jnp.asarray(0.5, dtype=float)

    trajectory = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        t0_jd2 + 4.0,
        t0_jd1,
        t0_jd2 - 3.0,
    )
    coverage_offsets = jnp.asarray([-3.0, 0.0, 4.0, -3.01, 4.01], dtype=float)
    actual_covered = trajectory.is_covered(t0_jd1, t0_jd2 + coverage_offsets)
    expected_covered = jnp.asarray([True, True, True, False, False])

    sample_offsets = jnp.asarray([-2.5, 0.0, 3.5], dtype=float)
    actual_pos, actual_vel = trajectory.evaluate(t0_jd1, t0_jd2 + sample_offsets)
    expected_pos = pos0 + sample_offsets[:, None] * vel0 + 0.5 * sample_offsets[:, None] * sample_offsets[:, None] * acceleration
    expected_vel = vel0 + sample_offsets[:, None] * acceleration

    assert_allclose(actual_covered, expected_covered, atol=0.0, rtol=0.0)
    assert_allclose(actual_pos, expected_pos, atol=1.0e-13, rtol=0.0)
    assert_allclose(actual_vel, expected_vel, atol=1.0e-13, rtol=0.0)


def test_integrator_pointwise_batch_shape():
    acceleration = jnp.asarray([0.0, 0.0, 0.0], dtype=float)
    force_model = ForceModel([ConstantAccelerationForce(acceleration)])
    integrator = RungeKuttaIntegrator(method="DOPRI8", tol=1.0e-12, initial_step=0.05, max_steps=4096)
    pos0 = jnp.asarray([[1.0, 0.0, 0.0], [2.0, -1.0, 0.5]], dtype=float)
    vel0 = jnp.asarray([[0.01, 0.02, 0.03], [-0.02, 0.01, 0.04]], dtype=float)
    y0 = jnp.concatenate([pos0, vel0], axis=-1)
    t0_jd1 = jnp.asarray([2460741.0, 2460741.0], dtype=float)
    t0_jd2 = jnp.asarray([0.5, 0.5], dtype=float)

    trajectory = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        t0_jd2 - jnp.asarray([1.0, 2.0], dtype=float),
        t0_jd1,
        t0_jd2 + jnp.asarray([2.0, 3.0], dtype=float),
    )
    offsets = jnp.asarray([1.5, -1.0], dtype=float)
    actual_pos, actual_vel = trajectory.evaluate(t0_jd1, t0_jd2 + offsets)
    expected_pos = pos0 + offsets[:, None] * vel0

    assert trajectory.shape == (2,)
    assert actual_pos.shape == (2, 3)
    assert actual_vel.shape == (2, 3)
    assert_allclose(actual_pos, expected_pos, atol=1.0e-13, rtol=0.0)
    assert_allclose(actual_vel, vel0, atol=1.0e-13, rtol=0.0)


def test_integrator_grid_shape():
    force_model = ForceModel([ConstantAccelerationForce([0.0, 0.0, 0.0])])
    integrator = RungeKuttaIntegrator(method="DOPRI5", tol=1.0e-10, initial_step=0.05, max_steps=4096)
    pos0 = jnp.asarray([[1.0, 0.0, 0.0], [2.0, -1.0, 0.5]], dtype=float)
    vel0 = jnp.asarray([[0.01, 0.02, 0.03], [-0.02, 0.01, 0.04]], dtype=float)
    y0 = jnp.concatenate([pos0, vel0], axis=-1)
    t0_jd1 = jnp.asarray([2460741.0, 2460741.0], dtype=float)
    t0_jd2 = jnp.asarray([0.5, 0.5], dtype=float)

    trajectory = integrator(
        force_model,
        y0,
        t0_jd1,
        t0_jd2,
        t0_jd1,
        t0_jd2 - jnp.asarray([1.0, 2.0], dtype=float),
        t0_jd1,
        t0_jd2 + jnp.asarray([2.0, 3.0], dtype=float),
        grid=True,
    )
    query_offsets = jnp.asarray([-0.5, 0.0, 1.5], dtype=float)
    actual_pos, actual_vel = trajectory.evaluate(2460741.0, 0.5 + query_offsets, grid=True)

    assert trajectory.shape == (2, 2)
    assert actual_pos.shape == (2, 2, 3, 3)
    assert actual_vel.shape == (2, 2, 3, 3)


def test_numerical_integrator_is_abstract():
    with pytest.raises(TypeError):
        NumericalIntegrator()


def test_gauss_radau_and_runge_kutta_options_and_repr():
    gr = GaussRadauIntegrator(order=19, tol=1.0e-14, precision="d64")
    assert gr.order == 19
    assert gr.precision == "d64"
    assert gr.tol == 1.0e-14
    assert "GaussRadauIntegrator" in repr(gr)
    assert "19" in repr(gr)
    assert "d64" in repr(gr)

    rk8 = RungeKuttaIntegrator(method="dopri8", tol=3.0e-10)
    assert rk8.method == "DOPRI8"
    assert rk8.rtol == 3.0e-10
    assert rk8.atol == 3.0e-10
    assert rk8.solver.__class__.__name__ == "Dopri8"
    assert rk8.step_controller.__class__.__name__ == "PIDController"
    assert "DOPRI8" in repr(rk8)

    rk5 = RungeKuttaIntegrator(method="DOPRI5", tol=None, rtol=4.0e-10, atol=5.0e-11)
    assert rk5.method == "DOPRI5"
    assert rk5.rtol == 4.0e-10
    assert rk5.atol == 5.0e-11
    assert rk5.solver.__class__.__name__ == "Dopri5"


def test_integrator_normalizes_jax_scalar_static_options():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        integrator = GaussRadauIntegrator(
            order=jnp.asarray(15, dtype=jnp.int32),
            tol=jnp.asarray(1.0e-10),
            max_steps=jnp.asarray(128, dtype=jnp.int32),
            initial_step=jnp.asarray(1.0e-6),
            adaptive_mode=jnp.asarray(2, dtype=jnp.int32),
            safety_factor=jnp.asarray(0.25),
            min_step=jnp.asarray(0.0),
        )
        controller = GaussRadauStepSizeController(adaptive_mode=jnp.asarray(2, dtype=jnp.int32))

    assert _static_array_warning_messages(caught) == []
    assert isinstance(integrator.order, int)
    assert isinstance(integrator.tol, float)
    assert isinstance(integrator.max_steps, int)
    assert isinstance(integrator.initial_step, float)
    assert isinstance(integrator.adaptive_mode, int)
    assert isinstance(controller.adaptive_mode, int)


@pytest.mark.parametrize(
    ("cls", "kwargs", "match"),
    [
        (GaussRadauIntegrator, {"order": 14}, "odd integer >= 7"),
        (GaussRadauIntegrator, {"order": 5}, "odd integer >= 7"),
        (GaussRadauIntegrator, {"max_steps": 0}, "max_steps must be"),
        (GaussRadauIntegrator, {"initial_step": 0.0}, "initial_step must be"),
        (GaussRadauIntegrator, {"tol": 0.0}, "tol must be"),
        (GaussRadauIntegrator, {"adaptive_mode": 3}, "adaptive_mode must be one of"),
        (GaussRadauIntegrator, {"precision": "fp16"}, "Unknown precision"),
        (RungeKuttaIntegrator, {"method": "RK4"}, "Unknown Runge-Kutta method"),
        (RungeKuttaIntegrator, {"tol": None}, "RungeKuttaIntegrator requires tol or both rtol and atol"),
        (RungeKuttaIntegrator, {"method": "DOPRI8", "tol": None, "rtol": 1.0e-10}, "If only one of rtol or atol"),
    ],
)
def test_integrator_rejects_invalid_options(cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)
