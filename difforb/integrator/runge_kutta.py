"""Explicit adaptive Runge-Kutta orbit propagators backed by ``diffrax``."""

from __future__ import annotations

from functools import partial
from typing import Literal, Optional, Tuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float

from difforb.core.validate import coerce_optional_scalar_float, coerce_scalar_float, coerce_scalar_int
from difforb.dynamics.force_model import ForceModel
from difforb.integrator.base import NumericalIntegrator
from difforb.report.text import build_repr, format_float_array

jax.config.update("jax_enable_x64", True)

SUPPORTED_RK_METHODS = ("DOPRI8", "DOPRI5")


def _ode_vector_field(t, state, args, force_model):
    """Return the first-order Cartesian state derivative ``(vel, acc)``."""
    _, vel = state
    acc = force_model(t, state, args)
    return vel, acc


class RungeKuttaIntegrator(NumericalIntegrator):
    """Explicit adaptive Runge-Kutta propagator (``DOPRI8`` / ``DOPRI5``)."""

    precision: str = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    initial_step: float = eqx.field(static=True)
    method: str = eqx.field(static=True)
    tol: Optional[float] = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    solver: diffrax.AbstractSolver
    step_controller: diffrax.AbstractStepSizeController

    def __init__(
            self,
            method: Literal["DOPRI8", "DOPRI5"] = "DOPRI8",
            tol: Optional[float] = 1e-9,
            max_steps: int = 2048,
            *,
            rtol: Optional[float] = None,
            atol: Optional[float] = None,
            initial_step: float = 1e-6,
    ) -> None:
        method = str(method).upper()
        if method not in SUPPORTED_RK_METHODS:
            supported = "', '".join(SUPPORTED_RK_METHODS)
            raise ValueError(
                f"Unknown Runge-Kutta method: {method}. Supported methods: '{supported}'."
            )

        tol = coerce_optional_scalar_float("tol", tol)
        rtol = coerce_optional_scalar_float("rtol", rtol)
        atol = coerce_optional_scalar_float("atol", atol)
        max_steps = coerce_scalar_int("max_steps", max_steps)
        initial_step = coerce_scalar_float("initial_step", initial_step)

        self._validate_scalar_option("max_steps", max_steps, integer_only=True)
        self._validate_scalar_option("initial_step", initial_step)
        self._validate_optional_positive("tol", tol)
        self._validate_optional_positive("rtol", rtol)
        self._validate_optional_positive("atol", atol)

        resolved_rtol, resolved_atol = self._resolve_tolerances(tol, rtol, atol)

        self.precision = "f64"
        self.method = method
        self.tol = tol
        self.rtol = resolved_rtol
        self.atol = resolved_atol
        self.max_steps = max_steps
        self.initial_step = initial_step
        self.solver = diffrax.Dopri8() if method == "DOPRI8" else diffrax.Dopri5()
        self.step_controller = diffrax.PIDController(rtol=self.rtol, atol=self.atol)

    @staticmethod
    def _resolve_tolerances(
            tol: Optional[float],
            rtol: Optional[float],
            atol: Optional[float],
    ) -> Tuple[float, float]:
        if rtol is None and atol is None:
            if tol is None:
                raise ValueError("RungeKuttaIntegrator requires tol or both rtol and atol.")
            return tol, tol
        if rtol is not None and atol is not None:
            return rtol, atol
        if tol is None:
            raise ValueError(
                "If only one of rtol or atol is provided, tol must also be provided."
            )
        if rtol is not None:
            return rtol, tol
        return tol, atol

    def _solve_core(
            self,
            force_model: ForceModel,
            y0: Float[Array, "6"],
            t0_jd1: Float[Array, ""],
            t0_jd2: Float[Array, ""],
            tau_fwd: Float[Array, ""],
            tau_bwd: Float[Array, ""],
    ) -> Tuple[diffrax.Solution, diffrax.Solution]:
        term = diffrax.ODETerm(partial(_ode_vector_field, force_model=force_model))
        args = (t0_jd1, t0_jd2)
        y0_pair = (y0[:3], y0[3:6])
        adjoint = diffrax.ForwardMode()
        saveat = diffrax.SaveAt(dense=True)

        def solve_direction(
                inputs: tuple[Float[Array, ""], Float[Array, ""]],
        ) -> diffrax.Solution:
            end, initial_step = inputs
            return diffrax.diffeqsolve(
                term,
                self.solver,
                0.0,
                end,
                dt0=initial_step,
                y0=y0_pair,
                args=args,
                stepsize_controller=self.step_controller,
                max_steps=self.max_steps,
                saveat=saveat,
                adjoint=adjoint,
            )

        solutions = jax.lax.map(
            solve_direction,
            (
                jnp.stack((tau_fwd, tau_bwd)),
                jnp.asarray((self.initial_step, -self.initial_step), dtype=jnp.float64),
            ),
        )
        sol_fwd = jax.tree.map(lambda value: value[0] if eqx.is_array(value) else value, solutions)
        sol_bwd = jax.tree.map(lambda value: value[1] if eqx.is_array(value) else value, solutions)
        return sol_fwd, sol_bwd

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("method", self.method),
                ("rtol", format_float_array(self.rtol)),
                ("atol", format_float_array(self.atol)),
                ("max_steps", str(self.max_steps)),
                ("initial_step", format_float_array(self.initial_step)),
                ("solver", self.solver.__class__.__name__),
                ("step_controller", self.step_controller.__class__.__name__),
            ],
        )
