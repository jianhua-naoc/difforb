"""Pure-JAX Levenberg-Marquardt solver with optional Carpino outer rejection loop."""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import IntEnum
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from difforb.core.validate import normalize_scalar_bool, normalize_scalar_float, normalize_scalar_int
from difforb.od.block import ObservationBlock
from difforb.od.params import ParameterSpec
from difforb.od.policies import BoundGaussianPrior, CarpinoOutlierPolicy, OutlierPolicy
from difforb.od.predict import ObservationPredictor
from difforb.report.text import build_repr, format_float_array

jax.config.update("jax_enable_x64", True)

EventCallback = Callable[[str, dict[str, object]], None]

_MIN_RMS_DECREASE = 1e-4
_STAGNATION_STEPS = 10
_COVARIANCE_RCOND = 1e-12
_JACOBIAN_COLUMN_SCALE_RCOND = 1e-12
_TRUST_REGION_LOW_CUTOFF = 0.01
_TRUST_REGION_HIGH_CUTOFF = 0.75
_TRUST_REGION_SHRINK = 10.0
_TRUST_REGION_GROW = 10.0


class TerminationCode(IntEnum):
    """Numeric termination codes for Levenberg-Marquardt iterations."""

    RUNNING = 0
    CORRECTION_CONVERGED = 1
    RMS_STAGNATED = 2
    MAX_ITERS_REACHED = 3
    DAMPING_FAILED = 4
    NONFINITE_MODEL = 5
    LINEAR_SOLVE_FAILED = 6
    INSUFFICIENT_OBSERVATIONS = 7


class LMHistory(NamedTuple):
    """Structured diagnostic summary of one LM + outlier-rejection solve."""

    steps: Int[Array, ""]
    outlier_iterations: Int[Array, ""]
    termination_code: Int[Array, ""]
    converged: Bool[Array, ""]
    covariance_rank: Int[Array, ""]
    covariance_condition: Float[Array, ""]
    covariance_valid: Bool[Array, ""]

    @property
    def termination_reason(self) -> str:
        """Return human-readable termination reason."""
        return TerminationCode(int(self.termination_code)).name.lower()

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("steps", str(int(self.steps))),
                ("outlier_iterations", str(int(self.outlier_iterations))),
                ("converged", str(bool(self.converged))),
                ("termination", self.termination_reason),
            ],
        )


class LMSolution(NamedTuple):
    """Pure-JAX array bundle returned by :meth:`LevenbergMarquardt.solve`."""

    parameters: Float[Array, "P"]
    residuals: Float[Array, "N 2"]
    jacobian: Float[Array, "N 2 P"]
    optical_rates: Float[Array, "N_optical 2"]
    whitened_residuals: Float[Array, "N 2"]
    whitened_jacobian: Float[Array, "N 2 P"]
    inlier_mask: Bool[Array, "N"]
    chi2: Float[Array, "N"]
    covariance_prior: Float[Array, "P P"]
    covariance_posterior: Float[Array, "P P"]
    normalized_rms: Float[Array, ""]
    history: LMHistory

    def __repr__(self) -> str:
        rms = format_float_array(self.normalized_rms, precision=4, scientific=False, signed=False)
        return build_repr(
            self.__class__.__name__,
            [
                ("num_parameters", str(self.parameters.shape[0])),
                ("num_observations", str(self.residuals.shape[0])),
                ("normalized_rms", rms),
                ("converged", str(bool(self.history.converged))),
            ],
        )


class _LMContext(NamedTuple):
    predictor: ObservationPredictor
    block: ObservationBlock
    spec: ParameterSpec
    bound_prior: BoundGaussianPrior | None


class _Linearization(NamedTuple):
    residuals: Float[Array, "N 2"]
    jacobian: Float[Array, "N 2 P"]
    optical_rates: Float[Array, "N_optical 2"]
    inv_lower: Float[Array, "N 2 2"]
    whitened_residuals: Float[Array, "N 2"]
    whitened_jacobian: Float[Array, "N 2 P"]
    stacked_residuals: Float[Array, "M_total"]
    scaled_design: Float[Array, "M_total P"]
    step_scale: Float[Array, "P"]
    correction_norm: Float[Array, ""]
    obs_rms: Float[Array, ""]
    objective_rms: Float[Array, ""]
    active_equations: Float[Array, ""]
    finite: Bool[Array, ""]


class _LMState(NamedTuple):
    parameters: Float[Array, "P"]
    model: _Linearization
    damping: Float[Array, ""]
    steps: Int[Array, ""]
    damping_trials: Int[Array, ""]
    stagnant_steps: Int[Array, ""]
    termination_code: Int[Array, ""]


class _OuterCarry(NamedTuple):
    lm_state: _LMState
    mask: Bool[Array, "N"]
    solution: LMSolution
    outer_iter: Int[Array, ""]
    done: Bool[Array, ""]
    total_steps: Int[Array, ""]


def _lm_step_payload(step, rms, correction_norm, damping, accepted, damping_trials=0) -> dict[str, object]:
    return {
        "step": int(step),
        "rms": float(rms),
        "correction_norm": float(correction_norm),
        "damping": float(damping),
        "accepted": bool(accepted),
        "damping_trials": int(damping_trials),
    }


def _outlier_payload(iteration, inlier_count, valid_count, rms, mask_changed) -> dict[str, object]:
    return {
        "iteration": int(iteration),
        "inlier_count": int(inlier_count),
        "valid_count": int(valid_count),
        "rms": float(rms),
        "mask_changed": bool(mask_changed),
    }


class _DefaultEventPrinter:
    """Default progress printer with pass headers when outer outlier rejection is enabled."""

    def __init__(self, *, run_outer: bool) -> None:
        self.run_outer = run_outer
        self._pass_index = 0
        self._in_pass = False

    def reset(self) -> None:
        self._pass_index = 0
        self._in_pass = False

    def _ensure_pass_header(self) -> None:
        if self.run_outer and not self._in_pass:
            self._pass_index += 1
            self._in_pass = True
            print(f"[Outlier pass {self._pass_index}]")

    def __call__(self, event: str, payload: dict[str, object]) -> None:
        indent = "  " if self.run_outer else ""
        if event == "lm_step":
            self._ensure_pass_header()
            if bool(payload["accepted"]):
                status = "accepted"
            else:
                trial = int(payload.get("damping_trials", 0))
                status = f"rejected (trial {trial})" if trial > 0 else "rejected"
            print(
                f"{indent}[LM step {int(payload['step']):2d}] nRMS={float(payload['rms']):.4f}  "
                f"|dx|={float(payload['correction_norm']):.3e}  lambda={float(payload['damping']):.2e}  {status}"
            )
        elif event == "outlier_iteration":
            self._ensure_pass_header()
            print(
                f"{indent}[Outlier check] "
                f"inliers={int(payload['inlier_count'])}/{int(payload['valid_count'])}  "
                f"nRMS={float(payload['rms']):.4f}  changed={bool(payload['mask_changed'])}"
            )
            self._in_pass = False


_DEFAULT_PRINTER_FLAT = _DefaultEventPrinter(run_outer=False)
_DEFAULT_PRINTER_OUTER = _DefaultEventPrinter(run_outer=True)


class LevenbergMarquardt(eqx.Module):
    """Damped Levenberg-Marquardt nonlinear least-squares solver.

    Parameters
    ----------
    max_iters : int, default=20
        Maximum number of accepted/trial Levenberg-Marquardt iterations per
        outer outlier-rejection pass.
    tol : float, default=1e-3
        Convergence threshold on the dimensionless Gauss-Newton correction
        norm ``|dx|``.
    damping : float, default=1e-6
        Initial damping parameter ``lambda``.
    max_damping_iters : int, default=10
        Maximum inner damping-increase attempts per rejected step before
        terminating.
    solver_jit : bool, default=False
        If ``True``, compile the entire outer LM loop inside ``jax.lax.while_loop``
        for faster warm execution with ``verbose=False``.
    """

    max_iters: int = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    max_damping_iters: int = eqx.field(static=True)
    solver_jit: bool = eqx.field(static=True)

    def __init__(
        self,
        max_iters: int = 20,
        *,
        tol: float = 1e-3,
        damping: float = 1e-6,
        max_damping_iters: int = 10,
        solver_jit: bool = False,
    ) -> None:
        self.max_iters = normalize_scalar_int("max_iters", max_iters)
        if self.max_iters < 0:
            raise ValueError("`max_iters` must be non-negative.")
        self.tol = normalize_scalar_float("tol", tol)
        if not math.isfinite(self.tol) or self.tol <= 0.0:
            raise ValueError(f"`tol` must be finite and positive, got {self.tol}.")
        self.damping = normalize_scalar_float("damping", damping)
        if not math.isfinite(self.damping) or self.damping <= 0.0:
            raise ValueError(f"`damping` must be finite and positive, got {self.damping}.")
        self.max_damping_iters = normalize_scalar_int("max_damping_iters", max_damping_iters)
        if self.max_damping_iters < 1:
            raise ValueError("`max_damping_iters` must be at least 1.")
        self.solver_jit = normalize_scalar_bool("solver_jit", solver_jit)

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("max_iters", str(self.max_iters)),
                ("tol", format_float_array(self.tol)),
                ("damping", format_float_array(self.damping)),
                ("solver_jit", str(self.solver_jit)),
            ],
        )

    @classmethod
    def _resolve_callback(cls, verbose: bool | EventCallback, *, run_outer: bool) -> EventCallback | None:
        if not verbose:
            return None
        if verbose is True:
            printer = _DEFAULT_PRINTER_OUTER if run_outer else _DEFAULT_PRINTER_FLAT
            printer.reset()
            return printer
        if callable(verbose):
            return verbose
        raise TypeError(f"`verbose` must be a bool or callable, got {type(verbose).__name__}.")

    @staticmethod
    def _scale_design(design: Float[Array, "M P"]) -> tuple[Float[Array, "M P"], Float[Array, "P"]]:
        col_norms = jnp.sqrt(jnp.sum(design * design, axis=0))
        finite_pos = jnp.where(jnp.isfinite(col_norms) & (col_norms > 0.0), col_norms, 0.0)
        max_norm = jnp.max(finite_pos)
        floor = max_norm * jnp.maximum(jnp.asarray(_JACOBIAN_COLUMN_SCALE_RCOND, design.dtype), jnp.finfo(design.dtype).eps)
        col_scale = jnp.where(max_norm > 0.0, 1.0 / jnp.maximum(finite_pos, floor), jnp.ones_like(col_norms))
        diag = jnp.sum(design * design, axis=0) * col_scale * col_scale
        bounded = jnp.maximum(diag, jnp.max(diag) * jnp.finfo(design.dtype).eps)
        scale = col_scale / jnp.sqrt(jnp.where(bounded > 0.0, bounded, 1.0))
        return design * scale, scale

    @staticmethod
    def _correction_norm(design: Float[Array, "M P"], residuals: Float[Array, "M"]) -> Float[Array, ""]:
        sol = lx.linear_solve(lx.MatrixLinearOperator(design), -residuals, solver=lx.SVD(rcond=_COVARIANCE_RCOND), throw=False)
        norm = jnp.linalg.norm(design @ sol.value) / jnp.sqrt(design.shape[1])
        return jnp.where(sol.result == lx.RESULTS.successful, norm, jnp.inf)

    @staticmethod
    def _svd_covariance(
        scaled_design: Float[Array, "M P"],
        scale: Float[Array, "P"],
    ) -> tuple[Float[Array, "P P"], Int[Array, ""], Float[Array, ""], Bool[Array, ""]]:
        _, sv, vt = jnp.linalg.svd(scaled_design, full_matrices=False)
        zero, inf = jnp.asarray(0.0, scaled_design.dtype), jnp.asarray(jnp.inf, scaled_design.dtype)
        max_sv = jnp.max(jnp.concatenate([sv, zero[None]]))
        threshold = jnp.maximum(
            jnp.asarray(_COVARIANCE_RCOND, scaled_design.dtype),
            jnp.finfo(scaled_design.dtype).eps * max(scaled_design.shape),
        )
        valid_sv = sv > threshold * max_sv
        rank = jnp.sum(valid_sv, dtype=jnp.int32)
        inv_sq = jnp.where(valid_sv, 1.0 / jnp.where(valid_sv, sv, 1.0) ** 2, 0.0)
        physical_vt = vt * scale
        covariance = (physical_vt.T * inv_sq) @ physical_vt
        min_valid = jnp.min(jnp.concatenate([jnp.where(valid_sv, sv, inf), inf[None]]))
        full_rank = rank == scaled_design.shape[1]
        condition = jnp.where(full_rank & (rank > 0), max_sv / min_valid, inf)
        return covariance, rank, condition, full_rank

    @staticmethod
    def _assemble_stacked(
        whitened_r: Float[Array, "N 2"],
        whitened_j: Float[Array, "N 2 P"],
        inlier_mask: Bool[Array, "N"],
        parameters: Float[Array, "P"],
        bound_prior: BoundGaussianPrior | None,
    ) -> tuple[Float[Array, "M_total"], Float[Array, "M_total P"]]:
        # jnp.where ensures NaN/inf in excluded or invalid rows never poison sums.
        active_r = jnp.where(inlier_mask[:, None], whitened_r, 0.0).reshape(-1)
        active_j = jnp.where(inlier_mask[:, None, None], whitened_j, 0.0).reshape(-1, whitened_j.shape[-1])
        if bound_prior is None:
            return active_r, active_j
        prior_r, prior_j = bound_prior.whitened_residual_and_jacobian(parameters)
        return jnp.concatenate([active_r, prior_r], axis=0), jnp.concatenate([active_j, prior_j], axis=0)

    @staticmethod
    @eqx.filter_jit
    def _build_linearization(
        parameters: Float[Array, "P"],
        residuals: Float[Array, "N 2"],
        jacobian: Float[Array, "N 2 P"],
        optical_rates: Float[Array, "N_optical 2"],
        inlier_mask: Bool[Array, "N"],
        block: ObservationBlock,
        bound_prior: BoundGaussianPrior | None,
    ) -> _Linearization:
        whitened_r, whitened_j, inv_lower, _ = block.whiten_with_factor(residuals, jacobian, optical_rates=optical_rates)
        stacked_r, stacked_j = LevenbergMarquardt._assemble_stacked(
            whitened_r, whitened_j, inlier_mask, parameters, bound_prior,
        )
        scaled_design, step_scale = LevenbergMarquardt._scale_design(stacked_j)

        active_obs = block.active_component_count(inlier_mask)
        active_eq = active_obs + (float(bound_prior.num_constraints) if bound_prior is not None else 0.0)
        active_obs_r = jnp.where(inlier_mask[:, None], whitened_r, 0.0)
        obs_rms = jnp.where(
            active_obs > 0.0, jnp.sqrt(jnp.sum(active_obs_r * active_obs_r) / jnp.maximum(active_obs, 1.0)), 0.0,
        )
        obj_rms = jnp.where(
            active_eq > 0.0, jnp.sqrt(jnp.sum(stacked_r * stacked_r) / jnp.maximum(active_eq, 1.0)), 0.0,
        )
        finite = (
            jnp.all(jnp.isfinite(parameters))
            & jnp.all(jnp.isfinite(scaled_design))
            & jnp.all(jnp.isfinite(stacked_r))
            & jnp.all(jnp.isfinite(step_scale))
            & jnp.isfinite(obs_rms)
            & jnp.isfinite(obj_rms)
        )
        corr_norm = jax.lax.cond(
            finite & (active_eq > 0.0),
            lambda: LevenbergMarquardt._correction_norm(scaled_design, stacked_r),
            lambda: jnp.asarray(jnp.inf, parameters.dtype),
        )
        return _Linearization(
            residuals=residuals, jacobian=jacobian, optical_rates=optical_rates,
            inv_lower=inv_lower, whitened_residuals=whitened_r, whitened_jacobian=whitened_j,
            stacked_residuals=stacked_r, scaled_design=scaled_design, step_scale=step_scale,
            correction_norm=corr_norm, obs_rms=obs_rms, objective_rms=obj_rms,
            active_equations=active_eq, finite=finite,
        )

    @staticmethod
    @eqx.filter_jit
    def _linearize(parameters: Float[Array, "P"], inlier_mask: Bool[Array, "N"], ctx: _LMContext) -> _Linearization:
        jac, res, rates = ctx.predictor.jacobian_and_residuals(parameters, ctx.spec)
        return LevenbergMarquardt._build_linearization(
            parameters, res, jac, rates, inlier_mask, ctx.block, ctx.bound_prior,
        )

    def _init_state(
        self,
        parameters: Float[Array, "P"],
        model: _Linearization,
        *,
        damping: Float[Array, ""] | None = None,
    ) -> _LMState:
        code = jnp.where(
            model.active_equations <= 0.0, jnp.int32(TerminationCode.INSUFFICIENT_OBSERVATIONS),
            jnp.where(
                ~model.finite, jnp.int32(TerminationCode.NONFINITE_MODEL),
                jnp.where(
                    model.correction_norm < self.tol, jnp.int32(TerminationCode.CORRECTION_CONVERGED),
                    jnp.where(
                        self.max_iters == 0, jnp.int32(TerminationCode.MAX_ITERS_REACHED), jnp.int32(TerminationCode.RUNNING),
                    ),
                ),
            ),
        )
        init_damping = jnp.asarray(self.damping if damping is None else damping, dtype=parameters.dtype)
        return _LMState(
            parameters=parameters,
            model=model,
            damping=init_damping,
            steps=jnp.int32(0),
            damping_trials=jnp.int32(0),
            stagnant_steps=jnp.int32(0),
            termination_code=code,
        )

    def _refit_damping(self, previous_damping: Float[Array, ""]) -> Float[Array, ""]:
        # Back off one good-step factor for outlier refits instead of resetting to
        # self.damping; if a step is rejected, LM increases damping rapidly.
        floor = min(1e-12, self.damping)
        return jnp.clip(previous_damping * _TRUST_REGION_GROW, floor, self.damping)

    @staticmethod
    @jax.jit
    def _solve_damped_step(
        scaled_design: Float[Array, "M P"],
        stacked_residuals: Float[Array, "M"],
        step_scale: Float[Array, "P"],
        parameters: Float[Array, "P"],
        damping: Float[Array, ""],
    ) -> tuple[Float[Array, "P"], Bool[Array, ""], Float[Array, "P"]]:
        num_p = scaled_design.shape[1]
        aug_mat = jnp.concatenate(
            [scaled_design, jnp.sqrt(damping) * jnp.eye(num_p, dtype=scaled_design.dtype)], axis=0,
        )
        aug_rhs = jnp.concatenate(
            [stacked_residuals, jnp.zeros((num_p,), dtype=stacked_residuals.dtype)], axis=0,
        )
        lin_sol = lx.linear_solve(lx.MatrixLinearOperator(aug_mat), aug_rhs, solver=lx.QR(), throw=False)
        scaled_delta = -lin_sol.value
        linear_ok = (lin_sol.result == lx.RESULTS.successful) & jnp.all(jnp.isfinite(scaled_delta))
        candidate = parameters + step_scale * scaled_delta
        return scaled_delta, linear_ok, candidate

    @eqx.filter_jit
    def _apply_lm_trial(
        self,
        state: _LMState,
        scaled_delta: Float[Array, "P"],
        linear_ok: Bool[Array, ""],
        candidate: Float[Array, "P"],
        candidate_model: _Linearization,
        inlier_mask: Bool[Array, "N"],
        bound_prior: BoundGaussianPrior | None,
    ) -> tuple[_LMState, Bool[Array, ""]]:
        model = state.model
        # Freeze observation weights at the current accepted point during damping trials.
        trial_w = jnp.einsum("nij,nj->ni", model.inv_lower, candidate_model.residuals)
        trial_r = jnp.where(inlier_mask[:, None], trial_w, 0.0).reshape(-1)
        if bound_prior is not None:
            prior_r, _ = bound_prior.whitened_residual_and_jacobian(candidate)
            trial_r = jnp.concatenate([trial_r, prior_r], axis=0)

        curr_loss = 0.5 * jnp.sum(model.stacked_residuals ** 2)
        trial_loss = 0.5 * jnp.sum(trial_r ** 2)
        pred_loss = 0.5 * jnp.sum((model.stacked_residuals + model.scaled_design @ scaled_delta) ** 2)
        actual_chg, pred_chg = trial_loss - curr_loss, pred_loss - curr_loss

        accepted = linear_ok & jnp.all(jnp.isfinite(candidate)) & jnp.all(jnp.isfinite(trial_r)) & (
            actual_chg <= _TRUST_REGION_LOW_CUTOFF * pred_chg
        )
        good_step = (pred_chg < 0.0) & (actual_chg < _TRUST_REGION_HIGH_CUTOFF * pred_chg)
        raw_damping = jnp.where(
            good_step & accepted, state.damping / _TRUST_REGION_GROW,
            jnp.where(accepted, state.damping, state.damping * _TRUST_REGION_SHRINK),
        )
        next_damping = jnp.clip(raw_damping, min(1e-12, self.damping), 1e30)
        next_model = jax.lax.cond(accepted, lambda: candidate_model, lambda: model)

        steps = state.steps + accepted.astype(jnp.int32)
        damping_trials = jnp.where(accepted, jnp.int32(0), state.damping_trials + jnp.int32(1))
        stalled = next_model.objective_rms > model.objective_rms * (1.0 - _MIN_RMS_DECREASE)
        stagnant = jnp.where(
            accepted, jnp.where(stalled, state.stagnant_steps + jnp.int32(1), jnp.int32(0)), state.stagnant_steps,
        )
        # Allow one final Gauss-Newton polish step after entering < tol (matches OrbFit & d64 precision).
        # If that polish step cannot reduce the already-converged loss (e.g., floating-point floor),
        # treat the current iterate as converged instead of burning damping trials.
        corr_conv = (model.correction_norm < self.tol) | (
            accepted & (steps >= self.max_iters) & (next_model.correction_norm < self.tol)
        )

        running = TerminationCode.RUNNING
        code = jnp.int32(running)
        code = jnp.where(accepted & (~next_model.finite), jnp.int32(TerminationCode.NONFINITE_MODEL), code)
        code = jnp.where((code == running) & (~linear_ok), jnp.int32(TerminationCode.LINEAR_SOLVE_FAILED), code)
        code = jnp.where(
            (code == running) & corr_conv,
            jnp.int32(TerminationCode.CORRECTION_CONVERGED), code,
        )
        code = jnp.where(
            (code == running) & (~accepted) & (damping_trials >= self.max_damping_iters),
            jnp.int32(TerminationCode.DAMPING_FAILED), code,
        )
        code = jnp.where(
            (code == running) & accepted & (stagnant >= _STAGNATION_STEPS),
            jnp.int32(TerminationCode.RMS_STAGNATED), code,
        )
        code = jnp.where(
            (code == running) & accepted & (steps >= self.max_iters),
            jnp.int32(TerminationCode.MAX_ITERS_REACHED), code,
        )

        next_state = _LMState(
            parameters=jnp.where(accepted, candidate, state.parameters),
            model=next_model,
            damping=next_damping,
            steps=steps,
            damping_trials=damping_trials,
            stagnant_steps=stagnant,
            termination_code=code,
        )
        return next_state, accepted

    def _lm_step(self, state: _LMState, inlier_mask: Bool[Array, "N"], ctx: _LMContext) -> tuple[_LMState, Bool[Array, ""]]:
        # Evaluate candidate linearization once and reuse it directly when accepted,
        # avoiding duplicate integrator compilation and double propagation on accepted steps.
        scaled_delta, linear_ok, candidate = self._solve_damped_step(
            state.model.scaled_design, state.model.stacked_residuals, state.model.step_scale,
            state.parameters, state.damping,
        )
        safe_candidate = jnp.where(linear_ok & jnp.all(jnp.isfinite(candidate)), candidate, state.parameters)
        candidate_model = self._linearize(safe_candidate, inlier_mask, ctx)
        return self._apply_lm_trial(
            state, scaled_delta, linear_ok, candidate, candidate_model, inlier_mask, ctx.bound_prior,
        )

    @staticmethod
    @eqx.filter_jit
    def _finalize_inner(
        state: _LMState,
        inlier_mask: Bool[Array, "N"],
        block: ObservationBlock,
        outlier_iterations: Int[Array, ""],
        total_steps: Int[Array, ""],
    ) -> LMSolution:
        model = state.model
        num_p = state.parameters.shape[0]
        dtype = state.parameters.dtype

        def _compute_cov():
            return LevenbergMarquardt._svd_covariance(model.scaled_design, model.step_scale)

        def _invalid_cov():
            return (
                jnp.full((num_p, num_p), jnp.nan, dtype=dtype),
                jnp.int32(0),
                jnp.asarray(jnp.inf, dtype=dtype),
                jnp.asarray(False),
            )

        cov_prior, rank, condition, cov_valid = jax.lax.cond(
            model.finite & (model.active_equations > 0.0), _compute_cov, _invalid_cov,
        )

        dof = model.active_equations - num_p
        sigma0_sq = jnp.where(
            dof > 0.0, jnp.maximum(jnp.sum(model.stacked_residuals ** 2) / jnp.maximum(dof, 1.0), 1.0), 1.0,
        )
        chi2 = CarpinoOutlierPolicy.compute_chi2(
            block, model.whitened_residuals, model.whitened_jacobian, cov_prior, inlier_mask,
        )
        converged = (
            (state.termination_code == TerminationCode.CORRECTION_CONVERGED)
            | (state.termination_code == TerminationCode.RMS_STAGNATED)
        )
        history = LMHistory(
            steps=total_steps, outlier_iterations=outlier_iterations, termination_code=state.termination_code,
            converged=converged, covariance_rank=rank, covariance_condition=condition, covariance_valid=cov_valid,
        )
        return LMSolution(
            parameters=state.parameters, residuals=model.residuals, jacobian=model.jacobian,
            optical_rates=model.optical_rates, whitened_residuals=model.whitened_residuals,
            whitened_jacobian=model.whitened_jacobian, inlier_mask=inlier_mask, chi2=chi2,
            covariance_prior=cov_prior, covariance_posterior=cov_prior * sigma0_sq,
            normalized_rms=model.obs_rms, history=history,
        )

    def _solve_fixed_mask_while(
        self, init_state: _LMState, inlier_mask: Bool[Array, "N"], ctx: _LMContext, callback: EventCallback | None,
    ) -> _LMState:
        def body_fn(st: _LMState) -> _LMState:
            next_st, accepted = self._lm_step(st, inlier_mask, ctx)
            if callback is not None:
                jax.debug.callback(
                    lambda s, r, c, d, a, dt: callback("lm_step", _lm_step_payload(s, r, c, d, a, dt)),
                    next_st.steps, next_st.model.obs_rms, next_st.model.correction_norm,
                    next_st.damping, accepted, next_st.damping_trials,
                )
            return next_st

        return jax.lax.while_loop(lambda st: st.termination_code == TerminationCode.RUNNING, body_fn, init_state)

    @eqx.filter_jit
    def _jit_solve_compiled(
        self,
        initial_parameters: Float[Array, "P"],
        init_mask: Bool[Array, "N"],
        ctx: _LMContext,
        outlier_policy: OutlierPolicy | None,
        run_outer: bool,
        callback: EventCallback | None,
    ) -> LMSolution:
        model0 = self._linearize(initial_parameters, init_mask, ctx)
        init_st = self._init_state(initial_parameters, model0)
        if not run_outer:
            final_st = self._solve_fixed_mask_while(init_st, init_mask, ctx, callback)
            return self._finalize_inner(final_st, init_mask, ctx.block, jnp.int32(0), final_st.steps)

        max_outer = outlier_policy.max_iters
        valid_count = jnp.sum(ctx.block.valid_mask, dtype=jnp.int32)
        sol_struct = jax.eval_shape(
            self._finalize_inner, init_st, init_mask, ctx.block, jnp.int32(0), jnp.int32(0),
        )
        init_sol = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), sol_struct)

        # Single unified outer loop so the inner LM while_loop (and integrator) is traced only once.
        def outer_body(carry: _OuterCarry) -> _OuterCarry:
            solved_st = self._solve_fixed_mask_while(carry.lm_state, carry.mask, ctx, callback)
            next_total = carry.total_steps + solved_st.steps
            sol = self._finalize_inner(solved_st, carry.mask, ctx.block, carry.outer_iter, next_total)

            def _check_outliers():
                new_mask = outlier_policy.update_inlier_mask(
                    ctx.block, carry.mask, sol.whitened_residuals, sol.whitened_jacobian,
                    sol.covariance_prior, chi2=sol.chi2,
                )
                changed = jnp.any(new_mask != carry.mask)
                next_iter = carry.outer_iter + jnp.int32(1)
                if callback is not None:
                    jax.debug.callback(
                        lambda it, inl, val, rms, chg: callback(
                            "outlier_iteration", _outlier_payload(it, inl, val, rms, chg),
                        ),
                        next_iter, jnp.sum(new_mask, dtype=jnp.int32), valid_count,
                        sol.normalized_rms, changed,
                    )

                next_lm = jax.lax.cond(
                    changed,
                    lambda: self._init_state(
                        solved_st.parameters,
                        self._build_linearization(
                            solved_st.parameters, solved_st.model.residuals, solved_st.model.jacobian,
                            solved_st.model.optical_rates, new_mask, ctx.block, ctx.bound_prior,
                        ),
                        damping=self._refit_damping(solved_st.damping),
                    ),
                    lambda: solved_st,
                )
                done_sol = sol._replace(history=sol.history._replace(outlier_iterations=next_iter))
                return next_lm, new_mask, done_sol, next_iter, ~changed

            def _stop_at_limit():
                return solved_st, carry.mask, sol, carry.outer_iter, jnp.asarray(True)

            next_lm, next_mask, next_sol, next_iter, next_done = jax.lax.cond(
                carry.outer_iter < max_outer, _check_outliers, _stop_at_limit,
            )
            return _OuterCarry(
                lm_state=next_lm, mask=next_mask, solution=next_sol,
                outer_iter=next_iter, done=next_done, total_steps=next_total,
            )

        final_carry = jax.lax.while_loop(
            lambda c: ~c.done,
            outer_body,
            _OuterCarry(
                lm_state=init_st, mask=init_mask, solution=init_sol,
                outer_iter=jnp.int32(0), done=jnp.asarray(False), total_steps=jnp.int32(0),
            ),
        )
        return final_carry.solution

    def _solve_host(
        self,
        initial_parameters: Float[Array, "P"],
        init_mask: Bool[Array, "N"],
        ctx: _LMContext,
        outlier_policy: OutlierPolicy | None,
        run_outer: bool,
        callback: EventCallback | None,
    ) -> LMSolution:
        def _run_inner(state: _LMState, mask: Bool[Array, "N"]) -> _LMState:
            while int(state.termination_code) == TerminationCode.RUNNING:
                state, accepted = self._lm_step(state, mask, ctx)
                if callback is not None:
                    callback(
                        "lm_step",
                        _lm_step_payload(
                            state.steps, state.model.obs_rms, state.model.correction_norm,
                            state.damping, accepted, state.damping_trials,
                        ),
                    )
            return state

        mask = init_mask
        state = _run_inner(self._init_state(initial_parameters, self._linearize(initial_parameters, mask, ctx)), mask)
        total_steps = int(state.steps)
        solution = self._finalize_inner(state, mask, ctx.block, jnp.int32(0), jnp.int32(total_steps))

        if run_outer:
            valid_count = int(np.asarray(ctx.block.valid_mask).sum())
            for outer_iter in range(1, outlier_policy.max_iters + 1):
                new_mask = outlier_policy.update_inlier_mask(
                    ctx.block, mask, solution.whitened_residuals, solution.whitened_jacobian,
                    solution.covariance_prior, chi2=solution.chi2,
                )
                changed = bool(jnp.any(new_mask != mask))
                if callback is not None:
                    callback(
                        "outlier_iteration",
                        _outlier_payload(
                            outer_iter, int(np.asarray(new_mask).sum()), valid_count,
                            solution.normalized_rms, changed,
                        ),
                    )
                if changed:
                    mask = new_mask
                    rebuilt = self._build_linearization(
                        state.parameters, state.model.residuals, state.model.jacobian,
                        state.model.optical_rates, mask, ctx.block, ctx.bound_prior,
                    )
                    state = _run_inner(
                        self._init_state(state.parameters, rebuilt, damping=self._refit_damping(state.damping)), mask,
                    )
                    total_steps += int(state.steps)
                    solution = self._finalize_inner(state, mask, ctx.block, jnp.int32(outer_iter), jnp.int32(total_steps))
                else:
                    solution = solution._replace(history=solution.history._replace(outlier_iterations=jnp.int32(outer_iter)))
                    break
        return solution

    def solve(
        self,
        initial_parameters: Float[Array, "P"],
        predictor: ObservationPredictor,
        block: ObservationBlock,
        spec: ParameterSpec,
        outlier_policy: OutlierPolicy | None = None,
        bound_prior: BoundGaussianPrior | None = None,
        *,
        verbose: bool | EventCallback = False,
    ) -> LMSolution:
        """Run LM (and optional outer outlier rejection) on the unified observation block."""
        init_mask = outlier_policy.initial_inlier_mask(block) if outlier_policy is not None else block.valid_mask
        run_outer = outlier_policy is not None and outlier_policy.enable_auto and outlier_policy.max_iters > 0
        callback = self._resolve_callback(verbose, run_outer=run_outer)
        ctx = _LMContext(predictor, block, spec, bound_prior)
        if self.solver_jit:
            return self._jit_solve_compiled(initial_parameters, init_mask, ctx, outlier_policy, run_outer, callback)
        return self._solve_host(initial_parameters, init_mask, ctx, outlier_policy, run_outer, callback)
