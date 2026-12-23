"""Abstract numerical integrator base class and bidirectional dense interpolator.

All concrete orbit propagators inherit from :class:`NumericalIntegrator` and
implement :meth:`NumericalIntegrator._solve_core`. The base class owns input
validation, split-Julian-date span splitting (in ``float64`` or double-double
``d64`` precision), batch/grid dispatch, and wrapping of the forward and
backward dense trajectories into :class:`BiDirectionalInterpolator`.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Bool

from difforb.core.batch import BatchableObject, safe_cartesian_dispatch, safe_dispatch
from difforb.core.precision import PrecisionOps
from difforb.dynamics.force_model import ForceModel

jax.config.update("jax_enable_x64", True)


def _interp_ops(interp: "BiDirectionalInterpolator") -> type[PrecisionOps]:
    return PrecisionOps.from_name(getattr(interp.sol_fwd, "precision", "f64"))


def is_covered_single(interp: "BiDirectionalInterpolator", jd1: Any, jd2: Any) -> Bool[Array, ""]:
    ops = _interp_ops(interp)
    t0_1, t0_2 = ops.ensure(interp.t0_jd1), ops.ensure(interp.t0_jd2)
    tau = (ops.ensure(jd1) - t0_1) + (ops.ensure(jd2) - t0_2)
    tau_min = (ops.ensure(interp.t_min_jd1) - t0_1) + (ops.ensure(interp.t_min_jd2) - t0_2)
    tau_max = (ops.ensure(interp.t_max_jd1) - t0_1) + (ops.ensure(interp.t_max_jd2) - t0_2)
    return (tau >= tau_min) & (tau <= tau_max)


def evaluate_single(
        interp: "BiDirectionalInterpolator",
        jd1: Any,
        jd2: Any,
) -> tuple[Any, Any]:
    ops = _interp_ops(interp)
    t0_1, t0_2 = ops.ensure(interp.t0_jd1), ops.ensure(interp.t0_jd2)
    tau = (ops.ensure(jd1) - t0_1) + (ops.ensure(jd2) - t0_2)
    zero = ops.zeros(())
    forward = tau >= zero
    # Query the unused direction at the reference epoch (covered by both solutions)
    # to avoid broadcasting dense trajectories through a vmapped cond.
    fwd = interp.sol_fwd.evaluate(ops.where(forward, tau, zero))
    bwd = interp.sol_bwd.evaluate(ops.where(forward, zero, tau))
    return jax.tree.map(
        lambda fwd_value, bwd_value: jnp.where(forward, fwd_value, bwd_value),
        fwd,
        bwd,
    )


class BiDirectionalInterpolator(BatchableObject):
    """Dense interpolator with forward and backward coverage from one reference epoch."""

    t0_jd1: Any
    t0_jd2: Any
    t_min_jd1: Any
    t_min_jd2: Any
    t_max_jd1: Any
    t_max_jd2: Any
    sol_fwd: Any
    sol_bwd: Any

    @eqx.filter_jit
    def is_covered(self, jd1: Any, jd2: Any, grid: bool = False) -> Bool[Array, ""]:
        """Check whether epochs lie inside the covered interval."""
        if not grid:
            return safe_dispatch(is_covered_single, (0, 0, 0), self, jd1, jd2)
        return safe_cartesian_dispatch(is_covered_single, ((0,), (self,)), ((0, 0), (jd1, jd2)))

    @eqx.filter_jit
    def evaluate(
            self,
            jd1: Any,
            jd2: Any,
            grid: bool = False,
    ) -> tuple[Any, Any]:
        """Evaluate the interpolated Cartesian position and velocity at ``(jd1, jd2)``."""
        if not grid:
            return safe_dispatch(evaluate_single, (0, 0, 0), self, jd1, jd2)
        return safe_cartesian_dispatch(evaluate_single, ((0,), (self,)), ((0, 0), (jd1, jd2)))

    def __call__(
            self,
            jd1: Any,
            jd2: Any,
            grid: bool = False,
    ) -> tuple[Any, Any]:
        """Alias for :meth:`evaluate`."""
        return self.evaluate(jd1, jd2, grid)

    @property
    def shape(self):
        """Batch shape of the interpolator."""
        return self.t0_jd1.shape


class NumericalIntegrator(eqx.Module):
    """Abstract base class for numerical orbit propagators.

    Subclasses define solver-specific hyperparameters and implement
    :meth:`_solve_core` to integrate one forward and one backward dense
    trajectory around a reference epoch.
    """

    precision: str = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    initial_step: float = eqx.field(static=True)

    @staticmethod
    def _validate_scalar_option(
            name: str,
            value: Any,
            *,
            allow_zero: bool = False,
            integer_only: bool = False,
    ) -> None:
        if integer_only and (not isinstance(value, int) or isinstance(value, bool)):
            raise ValueError(f"{name} must be an integer.")
        if allow_zero:
            is_valid = value >= 0
            relation = ">= 0"
        else:
            is_valid = value > 0
            relation = "> 0"
        if not is_valid:
            raise ValueError(f"{name} must be {relation}.")

    @classmethod
    def _validate_optional_positive(cls, name: str, value: Optional[float]) -> None:
        if value is not None:
            cls._validate_scalar_option(name, value, allow_zero=False)

    @abstractmethod
    def _solve_core(
            self,
            force_model: ForceModel,
            y0: Any,
            t0_jd1: Any,
            t0_jd2: Any,
            tau_fwd: Any,
            tau_bwd: Any,
    ) -> Tuple[Any, Any]:
        """Integrate forward ``[0, tau_fwd]`` and backward ``[0, tau_bwd]`` dense trajectories."""

    def _solve_single(
            self,
            force_model: ForceModel,
            y0: Any,
            t0_jd1: Any,
            t0_jd2: Any,
            t_start_jd1: Any,
            t_start_jd2: Any,
            t_end_jd1: Any,
            t_end_jd2: Any,
    ) -> BiDirectionalInterpolator:
        """Build one bidirectional interpolator covering ``[t_start, t_end]``."""
        ops = PrecisionOps.from_name(self.precision)
        t0_1, t0_2 = ops.ensure(t0_jd1), ops.ensure(t0_jd2)
        ts_1, ts_2 = ops.ensure(t_start_jd1), ops.ensure(t_start_jd2)
        te_1, te_2 = ops.ensure(t_end_jd1), ops.ensure(t_end_jd2)
        tau_start = (ts_1 - t0_1) + (ts_2 - t0_2)
        tau_end = (te_1 - t0_1) + (te_2 - t0_2)
        tau_min = ops.minimum(tau_start, tau_end)
        tau_max = ops.maximum(tau_start, tau_end)
        zero = ops.zeros(())
        tau_fwd = ops.maximum(tau_max, zero)
        tau_bwd = ops.minimum(tau_min, zero)
        sol_fwd, sol_bwd = self._solve_core(force_model, ops.ensure(y0), t0_1, t0_2, tau_fwd, tau_bwd)
        is_start_lt_end = tau_start < tau_end
        return BiDirectionalInterpolator(
            t0_jd1=t0_1,
            t0_jd2=t0_2,
            t_min_jd1=ops.where(is_start_lt_end, ts_1, te_1),
            t_min_jd2=ops.where(is_start_lt_end, ts_2, te_2),
            t_max_jd1=ops.where(is_start_lt_end, te_1, ts_1),
            t_max_jd2=ops.where(is_start_lt_end, te_2, ts_2),
            sol_fwd=sol_fwd,
            sol_bwd=sol_bwd,
        )

    @eqx.filter_jit
    def __call__(
            self,
            force_model: ForceModel,
            y0: Any,
            t0_jd1: Any,
            t0_jd2: Any,
            t_start_jd1: Any,
            t_start_jd2: Any,
            t_end_jd1: Any,
            t_end_jd2: Any,
            grid: bool = False,
    ) -> BiDirectionalInterpolator:
        """Integrate the orbit and build dense bidirectional interpolators."""
        if not isinstance(force_model, ForceModel):
            raise TypeError(
                f"{self.__class__.__name__} requires a difforb.dynamics.ForceModel."
            )
        if not grid:
            return safe_dispatch(
                self._solve_single,
                (0, 1, 0, 0, 0, 0, 0, 0),
                force_model,
                y0,
                t0_jd1,
                t0_jd2,
                t_start_jd1,
                t_start_jd2,
                t_end_jd1,
                t_end_jd2,
            )
        return safe_cartesian_dispatch(
            self._solve_single,
            ((0, 1), (force_model, y0)),
            ((0, 0, 0, 0, 0, 0), (t0_jd1, t0_jd2, t_start_jd1, t_start_jd2, t_end_jd1, t_end_jd2)),
        )
