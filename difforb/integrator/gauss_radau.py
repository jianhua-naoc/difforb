"""Parameterized-order, multi-precision Gauss-Radau integrator.

Implements :class:`GaussRadauIntegrator`, a concrete :class:`NumericalIntegrator`
supporting any odd collocation order ``order = 2*m + 1 >= 7`` (default ``15``,
the classic IAS15 scheme; higher orders such as ``19``, ``23``, ``27`` for
double-double precision) and arithmetic backends ``"f64"`` and ``"d64"``
(106-bit double-double).

The internal decomposition follows the layered structure of the original
``IAS15`` implementation:

1. Prepared-background helpers for reusing planetary ephemerides across
   corrector iterations.
2. Predictor-corrector substep sweep and convergence loop.
3. One-step Gauss-Radau advance (extrapolation, collocation solve, compensated
   final update, and error diagnostics).
4. Adaptive step-size controller (generalized RS2015 and PRS23).
5. Dense trajectory interpolation and outer adaptive driver.
6. Public :class:`GaussRadauIntegrator` propagator class.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from difforb.core.precision import PrecisionName, PrecisionOps
from difforb.core.validate import normalize_optional_scalar_float, normalize_scalar_float, normalize_scalar_int
from difforb.dynamics.force_model import ForceModel
from difforb.integrator.base import NumericalIntegrator
from difforb.integrator.gauss_radau_tables import GaussRadauTable
from difforb.report.text import build_repr, format_float_array

jax.config.update("jax_enable_x64", True)

ADAPTIVE_MODES = (1, 2)
STATUS_SUCCESS = 0
STATUS_MAX_STEPS = 1
STATUS_NON_FINITE = 2


# ========================================
# 1. Prepared Background Helpers
# ========================================

def _build_background_hooks(
        force_model: ForceModel,
) -> tuple[Callable | None, Callable | None]:
    """Return ``(prepare_fn, eval_prepared_fn)`` when node backgrounds can be reused.

    Preparable force backgrounds depend only on epoch and force parameters, not
    on the integrated body's state, so they are prepared once per trial step
    across all ``m`` Gauss-Radau nodes and reused across corrector sweeps.
    """
    if not (isinstance(force_model, ForceModel) and force_model._is_preparable):
        return None, None

    def _prepare_nodes(node_times, args):
        return jax.vmap(lambda t: force_model._prepare(t, args))(node_times)

    return _prepare_nodes, force_model._evaluate_prepared


def _select_node_background(backgrounds: Any, index: Array) -> Any:
    """Slice one node's prepared background along the leading node axis."""
    return jax.tree_util.tree_map(lambda leaf: leaf[index], backgrounds)


# ========================================
# 2. Predictor & Corrector Loop
# ========================================

class GaussRadauPredCorrState(NamedTuple):
    """State carried across predictor-corrector iterations of one trial step."""

    b: Any
    g: Any
    compensation_b: Any
    error: Array
    last_error: Array
    iter_num: Array


def predict_pos(
        ops,
        table: GaussRadauTable,
        pos0,
        vel0,
        acc0,
        h,
        dt,
        b,
        compensation_pos,
):
    """Predict position at normalized substep ``h in [0, 1]`` (Everhart eq. 7)."""
    coeffs = b * table.inv_pos_denoms
    if not ops.is_d64:
        poly_val = jax.lax.polynomial(h, [coeffs[i] for i in range(table.m)])
    else:
        def _horner(carry, c):
            return carry * h + c, None

        poly_val, _ = jax.lax.scan(_horner, ops.zeros_like(pos0), coeffs[::-1])

    t = h * dt
    t2 = t * t
    base = pos0 + vel0 * t + 0.5 * t2 * acc0
    return ops.sub_compensation(base + poly_val * (t2 * h), compensation_pos)


def predict_vel(
        ops,
        table: GaussRadauTable,
        vel0,
        acc0,
        h,
        dt,
        b,
        compensation_vel,
):
    """Predict velocity at normalized substep ``h in [0, 1]`` (Everhart eq. 6)."""
    coeffs = b * table.inv_vel_denoms
    if not ops.is_d64:
        poly_val = jax.lax.polynomial(h, [coeffs[i] for i in range(table.m)])
    else:
        def _horner(carry, c):
            return carry * h + c, None

        poly_val, _ = jax.lax.scan(_horner, ops.zeros_like(vel0), coeffs[::-1])

    t = h * dt
    base = vel0 + acc0 * t
    return ops.sub_compensation(base + poly_val * (t * h), compensation_vel)


def compute_nth_substep_g(ops, acc_nth, acc0, prev_g, r_inv_nth):
    """Compute divided difference ``g_n`` at the ``n``-th substep (Everhart eq. 5)."""
    init_val = (acc_nth - acc0) * r_inv_nth[0]
    zero_f64 = jnp.asarray(0.0, dtype=jnp.float64)

    def _body(cur_val, elem):
        g_k, r_inv = elem
        is_zero = ops.to_f64(r_inv) == zero_f64
        updated = (cur_val - g_k) * r_inv
        return ops.where(is_zero, cur_val, updated), None

    g_n, _ = jax.lax.scan(_body, init_val, (prev_g[:-1], r_inv_nth[1:]))
    return g_n


def gauss_radau_predictor_corrector_step(
        ops,
        table: GaussRadauTable,
        acc_fn: Callable,
        t0,
        dt,
        pos0,
        vel0,
        acc0,
        b,
        compensation_b,
        g,
        compensation_pos,
        compensation_vel,
        args: Any,
        backgrounds: Any = None,
        eval_prepared_fn: Callable | None = None,
) -> tuple[Any, Any, Any, Array]:
    """Run one predictor-corrector sweep over the ``m`` Gauss-Radau substeps."""
    dt2 = dt * dt
    last_idx = table.m - 1

    def _body(carry, inp):
        cur_b, cur_comp_b, cur_g = carry
        h_n, r_inv_row, b_update_col, pos_eval_row, vel_eval_row, n = inp

        # 1. Predict position and velocity at fixed node h_n using precomputed
        #    evaluation rows (summed high-to-low order to preserve precision)
        #    instead of nested Horner scans.
        t = h_n * dt
        b_rev = cur_b[::-1]
        pos_poly = (pos_eval_row[::-1] @ b_rev) * dt2
        vel_poly = (vel_eval_row[::-1] @ b_rev) * dt
        pos = ops.sub_compensation(pos0 + vel0 * t + 0.5 * (t * t) * acc0 + pos_poly, compensation_pos)
        vel = ops.sub_compensation(vel0 + acc0 * t + vel_poly, compensation_vel)

        # 2. Evaluate acceleration (reusing prepared node background when available).
        if backgrounds is None:
            t_n = t0 + h_n * dt
            acc = acc_fn(t_n, (pos, vel), args)
        else:
            acc = eval_prepared_fn((pos, vel), args, _select_node_background(backgrounds, n))

        # 3. Correct g.
        g_new_n = compute_nth_substep_g(ops, acc, acc0, cur_g, r_inv_row)
        delta_g = g_new_n - cur_g[n]
        new_g = cur_g.at[n].set(g_new_n)

        # 4. Correct b.
        delta_b = b_update_col[:, None] * delta_g[None, :]
        new_b, new_comp_b = ops.add_compensated(cur_b, cur_comp_b, delta_b)

        # 5. Collect convergence statistics at the last node.
        is_last = n == last_idx
        max_acc = jnp.max(jnp.abs(ops.to_f64(acc)))
        max_delta_bm = jnp.max(jnp.abs(ops.to_f64(delta_g)))
        ret_max_acc = jnp.where(is_last, max_acc, 0.0)
        ret_max_delta = jnp.where(is_last, max_delta_bm, 0.0)
        return (new_b, new_comp_b, new_g), (ret_max_acc, ret_max_delta)

    inputs = (
        table.h_sub,
        table.r_inv_mat,
        table.b_update_mat,
        table.pos_eval_mat,
        table.vel_eval_mat,
        jnp.arange(table.m),
    )
    (new_b, new_comp_b, new_g), (ret_max_acc, ret_max_delta) = jax.lax.scan(
        _body, (b, compensation_b, g), inputs
    )
    max_acc = jnp.max(ret_max_acc)
    max_delta = jnp.max(ret_max_delta)
    safe_acc = jnp.where(max_acc > 0.0, max_acc, 1.0)
    error = jnp.where(max_acc > 0.0, max_delta / safe_acc, max_delta)
    return new_b, new_comp_b, new_g, jax.lax.stop_gradient(error)


def gauss_radau_predictor_corrector_loop(
        ops,
        table: GaussRadauTable,
        acc_fn: Callable,
        t0,
        dt,
        state0: tuple[Any, Any],
        acc0,
        init_pred_corr_state: GaussRadauPredCorrState,
        compensation_pos,
        compensation_vel,
        args: Any,
        *,
        pc_tol: float,
        max_pc_iter: int,
        backgrounds: Any = None,
        prepare_fn: Callable | None = None,
        eval_prepared_fn: Callable | None = None,
) -> GaussRadauPredCorrState:
    """Iterate predictor-corrector sweeps for one trial step until convergence."""
    pos0, vel0 = state0
    if backgrounds is None and prepare_fn is not None:
        node_times = t0 + table.h_sub * dt
        backgrounds = prepare_fn(node_times, args)

    def _cond(state: GaussRadauPredCorrState):
        return (
            (state.iter_num < max_pc_iter)
            & (state.error > pc_tol)
            & ((state.iter_num <= 2) | (state.error < state.last_error))
        )

    def _body(state: GaussRadauPredCorrState):
        new_b, new_comp_b, new_g, new_error = gauss_radau_predictor_corrector_step(
            ops,
            table,
            acc_fn,
            t0,
            dt,
            pos0,
            vel0,
            acc0,
            state.b,
            state.compensation_b,
            state.g,
            compensation_pos,
            compensation_vel,
            args,
            backgrounds=backgrounds,
            eval_prepared_fn=eval_prepared_fn,
        )
        return GaussRadauPredCorrState(
            b=new_b,
            g=new_g,
            compensation_b=new_comp_b,
            error=new_error,
            last_error=state.error,
            iter_num=state.iter_num + 1,
        )

    return jax.lax.while_loop(_cond, _body, init_pred_corr_state)


# ========================================
# 3. One-Step Solver
# ========================================

def guess_next_b_and_e(ops, table: GaussRadauTable, prev_b, prev_e, ratio: Array):
    """Extrapolate ``b`` and ``e`` across step-size ratio ``q = dt / prev_dt``."""
    reset_limit = 20.0 ** (7.0 / float(table.m))
    is_reset = ratio > reset_limit

    q = ops.from_f64(jnp.where(is_reset, 0.0, ratio))

    def _pow_scan(carry, _):
        nxt = carry * q
        return nxt, nxt

    _, q_series = jax.lax.scan(_pow_scan, ops.ones(()), None, length=table.m)

    # 1. Guess e: q^{k+1} * (BEZIER_MAT @ prev_b)_k
    new_e = q_series[:, None] * (table.bezier_mat @ prev_b)

    # 2. Guess b
    new_b = new_e + (prev_b - prev_e)

    # 3. Reset extrapolated guess when the step size changes abruptly.
    zeros = ops.zeros_like(prev_b)
    new_e = ops.where(is_reset, zeros, new_e)
    new_b = ops.where(is_reset, zeros, new_b)
    return new_b, new_e


def integrate_final_pos(ops, table: GaussRadauTable, pos0, vel0, acc0, b, compensation_pos, dt):
    """Integrate converged ``b`` to obtain the end-of-step position."""
    dt2 = dt * dt
    delta_pos_b = (b * (table.inv_pos_denoms * dt2))[::-1]
    delta_pos_a = (0.5 * acc0 * dt2)[None, :]
    delta_pos_v = (vel0 * dt)[None, :]
    delta_pos = ops.concatenate([delta_pos_b, delta_pos_a, delta_pos_v], axis=0)

    def _body(carry, delta):
        pos, comp = carry
        return ops.add_compensated(pos, comp, delta), None

    (final_pos, final_comp), _ = jax.lax.scan(_body, (pos0, compensation_pos), delta_pos)
    return final_pos, final_comp


def integrate_final_vel(ops, table: GaussRadauTable, vel0, acc0, b, compensation_vel, dt):
    """Integrate converged ``b`` to obtain the end-of-step velocity."""
    delta_vel_b = (b * (table.inv_vel_denoms * dt))[::-1]
    delta_vel_a = (acc0 * dt)[None, :]
    delta_vel = ops.concatenate([delta_vel_b, delta_vel_a], axis=0)

    def _body(carry, delta):
        vel, comp = carry
        return ops.add_compensated(vel, comp, delta), None

    (final_vel, final_comp), _ = jax.lax.scan(_body, (vel0, compensation_vel), delta_vel)
    return final_vel, final_comp


class GaussRadauSolverState(NamedTuple):
    """Persistent solver state carried between accepted Gauss-Radau steps."""

    prev_b: Any
    prev_e: Any
    prev_acc1: Any
    prev_compensation_pos: Any
    prev_compensation_vel: Any
    prev_dt: Array


def gauss_radau_init_state(
        ops,
        table: GaussRadauTable,
        acc_fn: Callable,
        y0: tuple[Any, Any],
        args: Any,
        *,
        prepare_fn: Callable | None = None,
        eval_prepared_fn: Callable | None = None,
) -> GaussRadauSolverState:
    """Initialize :class:`GaussRadauSolverState` at ``t = 0``."""
    pos0, vel0 = y0
    if prepare_fn is not None and eval_prepared_fn is not None:
        # Match the (m + 1,) node-batch shape used in gauss_radau_step so XLA
        # compiles only one prepared-background graph instead of a separate
        # scalar copy of ForceModel / EphemerisBodyBatch.
        bg0 = _select_node_background(prepare_fn(ops.zeros((table.m + 1,)), args), 0)
        acc0 = eval_prepared_fn(y0, args, bg0)
    else:
        acc0 = acc_fn(ops.zeros(()), y0, args)
    return GaussRadauSolverState(
        prev_b=ops.zeros((table.m, 3)),
        prev_e=ops.zeros((table.m, 3)),
        prev_acc1=acc0,
        prev_compensation_pos=ops.zero_compensation(pos0),
        prev_compensation_vel=ops.zero_compensation(vel0),
        prev_dt=jnp.asarray(0.0, dtype=jnp.float64),
    )


def gauss_radau_step(
        ops,
        table: GaussRadauTable,
        acc_fn: Callable,
        t0,
        t1,
        dt,
        y0: tuple[Any, Any],
        args: Any,
        solver_state: GaussRadauSolverState,
        *,
        pc_tol: float,
        max_pc_iter: int,
        prepare_fn: Callable | None = None,
        eval_prepared_fn: Callable | None = None,
) -> tuple[tuple[Any, Any], dict[str, Array], Any, GaussRadauSolverState]:
    """Perform one trial Gauss-Radau step from ``t0`` to ``t1 = t0 + dt``."""
    pos0, vel0 = y0
    acc0 = solver_state.prev_acc1
    dt_abs_f64 = jax.lax.stop_gradient(jnp.abs(ops.to_f64(dt)))

    # 1. Guess b, e, and g from the previous accepted step.
    safe_prev_dt = jnp.where(solver_state.prev_dt == 0.0, 1.0, solver_state.prev_dt)
    ratio = jnp.where(solver_state.prev_dt == 0.0, 1.0e6, dt_abs_f64 / safe_prev_dt)
    guess_b, guess_e = guess_next_b_and_e(ops, table, solver_state.prev_b, solver_state.prev_e, ratio)
    guess_g = table.g_update_mat @ guess_b

    # 2. Prepare force backgrounds for all m collocation nodes plus the step
    #    endpoint t1 in one batched call (eliminating a duplicate scalar SPK
    #    evaluation graph at t1), then run the predictor-corrector loop.
    if prepare_fn is not None:
        all_times = ops.concatenate([t0 + table.h_sub * dt, t1[None]], axis=0)
        all_backgrounds = prepare_fn(all_times, args)
        node_backgrounds = jax.tree_util.tree_map(lambda leaf: leaf[:table.m], all_backgrounds)
        end_background = _select_node_background(all_backgrounds, table.m)
    else:
        node_backgrounds = None
        end_background = None

    init_pred_corr_state = GaussRadauPredCorrState(
        b=guess_b,
        g=guess_g,
        compensation_b=ops.zero_compensation(guess_b),
        error=jnp.asarray(1.0e50, dtype=jnp.float64),
        last_error=jnp.asarray(1.0e50, dtype=jnp.float64),
        iter_num=jnp.asarray(0, dtype=jnp.int32),
    )
    final_pc = gauss_radau_predictor_corrector_loop(
        ops,
        table,
        acc_fn,
        t0,
        dt,
        y0,
        acc0,
        init_pred_corr_state,
        solver_state.prev_compensation_pos,
        solver_state.prev_compensation_vel,
        args,
        pc_tol=pc_tol,
        max_pc_iter=max_pc_iter,
        backgrounds=node_backgrounds,
        eval_prepared_fn=eval_prepared_fn,
    )
    b = final_pc.b

    # 3. Integrate to obtain position and velocity at t1.
    pos1, comp_pos1 = integrate_final_pos(
        ops, table, pos0, vel0, acc0, b, solver_state.prev_compensation_pos, dt
    )
    vel1, comp_vel1 = integrate_final_vel(
        ops, table, vel0, acc0, b, solver_state.prev_compensation_vel, dt
    )

    # 4. Evaluate acceleration at t1 (reusing the batched endpoint background).
    y1 = (pos1, vel1)
    acc1 = acc_fn(t1, y1, args) if end_background is None else eval_prepared_fn(y1, args, end_background)

    # 5. Compute step-size control diagnostics in float64 (stopped gradients).
    b_f64 = jax.lax.stop_gradient(ops.to_f64(b))
    acc0_f64 = jax.lax.stop_gradient(ops.to_f64(acc0))
    acc1_poly = acc0_f64 + jnp.sum(b_f64, axis=0)

    # 5.1 Generalized RS2015
    max_bm = jnp.max(jnp.abs(b_f64[-1]))
    max_acc = jnp.max(jnp.abs(acc1_poly))
    safe_max_acc = jnp.where(max_acc > 0.0, max_acc, 1.0)
    step_error = jnp.where(max_acc > 0.0, max_bm / safe_max_acc, max_bm)

    # 5.2 Generalized PRS23
    k_vec = jnp.arange(1, table.m + 1, dtype=jnp.float64)
    y2_2 = jnp.sum(acc1_poly * acc1_poly)
    jerk_dt_vec = jnp.sum(b_f64 * k_vec[:, None], axis=0)
    y3_2 = jnp.sum(jerk_dt_vec * jerk_dt_vec)
    snap_dt2_vec = jnp.sum(b_f64 * (k_vec * (k_vec - 1.0))[:, None], axis=0)
    y4_2 = jnp.sum(snap_dt2_vec * snap_dt2_vec)

    # 5.3 Straight-line / free-fall metric
    pos0_f64 = jax.lax.stop_gradient(ops.to_f64(pos0))
    vel0_f64 = jax.lax.stop_gradient(ops.to_f64(vel0))
    v2 = jnp.sum(vel0_f64 * vel0_f64)
    x2 = jnp.sum(pos0_f64 * pos0_f64)
    safe_x2 = jnp.where(x2 > 0.0, x2, 1.0)
    straight_line_metric = jnp.where(x2 > 0.0, (v2 * dt_abs_f64 * dt_abs_f64) / safe_x2, 0.0)

    error_info = {
        "RS2015_step_error": step_error,
        "y2_2": y2_2,
        "y3_2": y3_2,
        "y4_2": y4_2,
        "straight_line_metric": straight_line_metric,
        "pc_error": final_pc.error,
    }

    # 6. Build candidate next solver state.
    new_solver_state = GaussRadauSolverState(
        prev_b=b,
        prev_e=guess_e,
        prev_acc1=acc1,
        prev_compensation_pos=comp_pos1,
        prev_compensation_vel=comp_vel1,
        prev_dt=dt_abs_f64,
    )
    return y1, error_info, b, new_solver_state


# ========================================
# 4. Step-Size Controller
# ========================================

class GaussRadauStepSizeController(eqx.Module):
    """Adaptive step-size controller for arbitrary-order Gauss-Radau solvers."""

    tol: float = 1e-12
    order: int = eqx.field(static=True, default=15)
    adaptive_mode: int = eqx.field(static=True, default=2)
    safety_factor: float = 0.25
    min_step: float = 0.0
    pc_reject_tol: float = 1e-10
    tail_reject_tol: float = 1e-6

    def __init__(
            self,
            tol: float = 1e-12,
            adaptive_mode: int = 2,
            safety_factor: float = 0.25,
            min_step: float = 0.0,
            *,
            order: int = 15,
            pc_reject_tol: float = 1e-10,
            tail_reject_tol: float = 1e-6,
    ) -> None:
        self.tol = normalize_scalar_float("tol", tol)
        self.order = GaussRadauTable.validate_order(normalize_scalar_int("order", order))
        self.adaptive_mode = normalize_scalar_int("adaptive_mode", adaptive_mode)
        if self.adaptive_mode not in ADAPTIVE_MODES:
            raise ValueError(f"adaptive_mode must be one of {ADAPTIVE_MODES}.")
        self.safety_factor = normalize_scalar_float("safety_factor", safety_factor)
        self.min_step = normalize_scalar_float("min_step", min_step)
        self.pc_reject_tol = normalize_scalar_float("pc_reject_tol", pc_reject_tol)
        self.tail_reject_tol = normalize_scalar_float("tail_reject_tol", tail_reject_tol)

    def propose_step(
            self,
            dt_abs: Array,
            error_info: dict[str, Array],
            table: GaussRadauTable,
    ) -> tuple[Array, Array]:
        """Return ``(keep_step, next_dt_abs)`` in ``float64`` with stopped gradients."""
        error_info = jax.tree_util.tree_map(jax.lax.stop_gradient, error_info)
        dt_abs = jax.lax.stop_gradient(jnp.asarray(dt_abs, dtype=jnp.float64))
        tiny = jnp.finfo(jnp.float64).tiny
        inv_m = 1.0 / float(table.m)
        fallback_ratio = 1.0 / self.safety_factor

        # 1. Compute step-size ratio.
        if self.adaptive_mode == 1:
            # Mode 1: Generalized Rein & Spiegel (2015) eq. (11)
            step_error = error_info["RS2015_step_error"]
            safe_err = jnp.where(step_error > tiny, step_error, 1.0)
            raw_ratio_candidate = jnp.power(self.tol / safe_err, inv_m)
            raw_ratio_candidate = jnp.nan_to_num(
                raw_ratio_candidate, nan=fallback_ratio, posinf=fallback_ratio, neginf=0.0,
            )
            valid = jnp.isfinite(step_error) & (step_error > tiny)
            raw_ratio = jnp.where(valid, raw_ratio_candidate, fallback_ratio)
        else:
            # Mode 2: Generalized PRS23 (2024) eqs. (16)-(17)
            y2_2 = error_info["y2_2"]
            y3_2 = error_info["y3_2"]
            y4_2 = error_info["y4_2"]
            denom = y3_2 + jnp.sqrt(jnp.maximum(y2_2, 0.0)) * jnp.sqrt(jnp.maximum(y4_2, 0.0))
            safe_denom = jnp.where(denom > tiny, denom, 1.0)
            timescale_ratio = 2.0 * y2_2 / safe_denom
            valid = jnp.isfinite(timescale_ratio) & (denom > tiny) & (timescale_ratio > tiny)
            safe_ts = jnp.where(valid, timescale_ratio, 1.0)
            raw_ratio_candidate = jnp.power(table.factorial_m * self.tol, inv_m) * jnp.sqrt(safe_ts)
            raw_ratio = jnp.where(valid, raw_ratio_candidate, fallback_ratio)

        straight_line_metric = error_info["straight_line_metric"]
        is_free_fall = jnp.isfinite(straight_line_metric) & (straight_line_metric < 1e-16)
        raw_ratio = jnp.where(is_free_fall, fallback_ratio, raw_ratio)

        # 2. Guard against predictor-corrector non-convergence and, in Mode 2,
        #    against unresolved close encounters whose collocation tail fails to
        #    decay (with floor well above SPK chunk-boundary noise ~1e-10).
        pc_error = error_info["pc_error"]
        pc_ok = jnp.isfinite(pc_error) & (pc_error <= self.pc_reject_tol)

        if self.adaptive_mode == 2:
            step_error = error_info["RS2015_step_error"]
            tail_tol = jnp.maximum(jnp.sqrt(self.tol), self.tail_reject_tol)
            safe_tail_err = jnp.where(step_error > tiny, step_error, 1.0)
            tail_ok = jnp.isfinite(step_error) & (step_error <= tail_tol)
            tail_shrink = jnp.minimum(0.5, jnp.power(tail_tol / safe_tail_err, inv_m))
        else:
            tail_ok = jnp.asarray(True)
            tail_shrink = jnp.asarray(0.5, dtype=jnp.float64)

        # 3. Accept / reject and bound the next step size.
        keep_step = (raw_ratio >= self.safety_factor) & pc_ok & tail_ok
        upper_ratio = 1.0 / self.safety_factor
        actual_ratio = jnp.where(
            pc_ok,
            jnp.where(tail_ok, jnp.minimum(raw_ratio, upper_ratio), tail_shrink),
            0.5,
        )
        proposed_dt = dt_abs * actual_ratio
        next_dt_abs = jnp.where(pc_ok & tail_ok, jnp.maximum(self.min_step, proposed_dt), proposed_dt)
        return jax.lax.stop_gradient(keep_step), jax.lax.stop_gradient(next_dt_abs)


# ========================================
# 5. Dense Interpolation & Adaptive Driver
# ========================================

class GaussRadauDenseSolution(eqx.Module):
    """Dense polynomial trajectory produced by :func:`solve_gauss_radau`."""

    t0: Any
    t1: Any
    direction: Array
    num_steps: Array
    s0: Any
    s1: Any
    dt: Any
    y0_pos: Any
    y0_vel: Any
    acc0: Any
    b: Any
    status: Array
    order: int = eqx.field(static=True)
    precision: str = eqx.field(static=True)

    def evaluate(self, tau: Any) -> tuple[Any, Any]:
        """Evaluate interpolated ``(pos, vel)`` at offset ``tau`` from ``t0``."""
        ops = PrecisionOps.from_name(self.precision)
        table = GaussRadauTable.from_order(self.order, self.precision)

        tau_val = ops.ensure(tau)
        s = ops.from_f64(self.direction) * tau_val

        last_idx = jnp.maximum(self.num_steps - 1, 0)
        idx = jnp.searchsorted(ops.to_f64(self.s1), ops.to_f64(s), side="left")
        idx = jnp.minimum(idx, last_idx)

        if ops.is_d64:
            def _tie_cond(i):
                return (i < last_idx) & (self.s1[i] < s)

            idx = jax.lax.while_loop(_tie_cond, lambda i: i + 1, idx)

        s0_i = ops.stop_gradient(self.s0[idx])
        dt_i = ops.stop_gradient(self.dt[idx])
        pos0_i = self.y0_pos[idx]
        vel0_i = self.y0_vel[idx]
        acc0_i = self.acc0[idx]
        b_i = self.b[idx]

        h = (s - s0_i) / abs(dt_i)
        zero_comp = ops.zero_compensation(pos0_i)
        pos_t = predict_pos(ops, table, pos0_i, vel0_i, acc0_i, h, dt_i, b_i, zero_comp)
        vel_t = predict_vel(ops, table, vel0_i, acc0_i, h, dt_i, b_i, zero_comp)
        return pos_t, vel_t


class GaussRadauState(NamedTuple):
    """Outer adaptive integration loop state for :func:`solve_gauss_radau`."""

    s_cur: Any
    dt_abs: Array
    y_cur: tuple[Any, Any]
    solver_state: GaussRadauSolverState
    step_idx: Array
    trial_idx: Array
    done: Array
    status: Array
    s0_buf: Any
    s1_buf: Any
    dt_buf: Any
    y0_pos_buf: Any
    y0_vel_buf: Any
    acc0_buf: Any
    b_buf: Any


def solve_gauss_radau(
        acc_fn: Callable,
        t_end: Any,
        dt0: ArrayLike,
        y0: tuple[Any, Any],
        args: Any,
        *,
        order: int,
        precision: str,
        step_controller: GaussRadauStepSizeController,
        max_steps: int,
        pc_tol: float,
        max_pc_iter: int,
        prepare_fn: Callable | None = None,
        eval_prepared_fn: Callable | None = None,
) -> GaussRadauDenseSolution:
    """Integrate ``y'' = acc_fn(t, (y, y'), args)`` from ``0`` to ``t_end``."""
    ops = PrecisionOps.from_name(precision)
    table = GaussRadauTable.from_order(order, precision)

    y0_val = (ops.ensure(y0[0]), ops.ensure(y0[1]))
    t_end_val = ops.ensure(t_end)
    t_end_f64 = jax.lax.stop_gradient(ops.to_f64(t_end_val))
    dt0_f64 = jax.lax.stop_gradient(jnp.asarray(dt0, dtype=jnp.float64))

    direction = jnp.where(
        t_end_f64 > 0.0,
        1.0,
        jnp.where(t_end_f64 < 0.0, -1.0, jnp.where(dt0_f64 >= 0.0, 1.0, -1.0)),
    )
    dir_val = ops.from_f64(direction)
    s_end = ops.stop_gradient(abs(t_end_val))
    zero_t = ops.zeros(())
    is_trivial = ops.eq(s_end, zero_t)

    init_solver_state = gauss_radau_init_state(
        ops,
        table,
        acc_fn,
        y0_val,
        args,
        prepare_fn=prepare_fn,
        eval_prepared_fn=eval_prepared_fn,
    )

    inf_arr = jnp.full((max_steps,), jnp.inf, dtype=jnp.float64)
    init_state = GaussRadauState(
        s_cur=zero_t,
        dt_abs=jnp.abs(dt0_f64),
        y_cur=y0_val,
        solver_state=init_solver_state,
        step_idx=jnp.asarray(0, dtype=jnp.int32),
        trial_idx=jnp.asarray(0, dtype=jnp.int32),
        done=is_trivial,
        status=jnp.asarray(STATUS_SUCCESS, dtype=jnp.int32),
        s0_buf=ops.zeros((max_steps,)),
        s1_buf=ops.from_f64(inf_arr),
        dt_buf=ops.ones((max_steps,)),
        y0_pos_buf=ops.zeros((max_steps, 3)).at[0].set(y0_val[0]),
        y0_vel_buf=ops.zeros((max_steps, 3)).at[0].set(y0_val[1]),
        acc0_buf=ops.zeros((max_steps, 3)).at[0].set(init_solver_state.prev_acc1),
        b_buf=ops.zeros((max_steps, table.m, 3)),
    )

    max_trials = max(max_steps * 8, 64)

    def _cond(st: GaussRadauState):
        return (~st.done) & (st.step_idx < max_steps) & (st.trial_idx < max_trials)

    def _body(st: GaussRadauState):
        # 1. Clip trial step size to hit the endpoint exactly in working precision.
        remaining = s_end - st.s_cur
        dt_prop = ops.from_f64(st.dt_abs)
        is_last_step = dt_prop >= remaining
        dt_abs = ops.stop_gradient(ops.where(is_last_step, remaining, dt_prop))
        dt_abs_f64 = jax.lax.stop_gradient(ops.to_f64(dt_abs))

        dt_signed = ops.stop_gradient(dir_val * dt_abs)
        t0_signed = ops.stop_gradient(dir_val * st.s_cur)
        s1_trial = ops.stop_gradient(ops.where(is_last_step, s_end, st.s_cur + dt_abs))
        t1_signed = ops.stop_gradient(dir_val * s1_trial)

        # 2. Execute one Gauss-Radau trial step.
        y1, error_info, b, candidate_solver_state = gauss_radau_step(
            ops,
            table,
            acc_fn,
            t0_signed,
            t1_signed,
            dt_signed,
            st.y_cur,
            args,
            st.solver_state,
            pc_tol=pc_tol,
            max_pc_iter=max_pc_iter,
            prepare_fn=prepare_fn,
            eval_prepared_fn=eval_prepared_fn,
        )

        # 3. Accept/reject step and propose next step size.
        keep_step, next_dt_abs_f64 = step_controller.propose_step(dt_abs_f64, error_info, table)
        state_finite = (
            jnp.all(jnp.isfinite(ops.to_f64(y1[0])))
            & jnp.all(jnp.isfinite(ops.to_f64(y1[1])))
            & jnp.all(jnp.isfinite(ops.to_f64(candidate_solver_state.prev_acc1)))
        )
        keep_step = keep_step & state_finite

        # 4. Record accepted step in dense buffers and advance driver state.
        idx = st.step_idx
        new_solver_state = jax.tree_util.tree_map(
            lambda new_v, old_v: jnp.where(keep_step, new_v, old_v),
            candidate_solver_state,
            st.solver_state,
        )
        return GaussRadauState(
            s_cur=ops.where(keep_step, s1_trial, st.s_cur),
            dt_abs=next_dt_abs_f64,
            y_cur=(ops.where(keep_step, y1[0], st.y_cur[0]), ops.where(keep_step, y1[1], st.y_cur[1])),
            solver_state=new_solver_state,
            step_idx=jnp.where(keep_step, idx + 1, idx),
            trial_idx=st.trial_idx + 1,
            done=(keep_step & is_last_step) | (~state_finite),
            status=jnp.where(state_finite, st.status, jnp.asarray(STATUS_NON_FINITE, dtype=jnp.int32)),
            s0_buf=st.s0_buf.at[idx].set(ops.where(keep_step, st.s_cur, st.s0_buf[idx])),
            s1_buf=st.s1_buf.at[idx].set(ops.where(keep_step, s1_trial, st.s1_buf[idx])),
            dt_buf=st.dt_buf.at[idx].set(ops.where(keep_step, dt_signed, st.dt_buf[idx])),
            y0_pos_buf=st.y0_pos_buf.at[idx].set(ops.where(keep_step, st.y_cur[0], st.y0_pos_buf[idx])),
            y0_vel_buf=st.y0_vel_buf.at[idx].set(ops.where(keep_step, st.y_cur[1], st.y0_vel_buf[idx])),
            acc0_buf=st.acc0_buf.at[idx].set(ops.where(keep_step, st.solver_state.prev_acc1, st.acc0_buf[idx])),
            b_buf=st.b_buf.at[idx].set(ops.where(keep_step, b, st.b_buf[idx])),
        )

    final_state = jax.lax.while_loop(_cond, _body, init_state)
    final_status = jnp.where(
        final_state.done,
        final_state.status,
        jnp.asarray(STATUS_MAX_STEPS, dtype=jnp.int32),
    )
    return GaussRadauDenseSolution(
        t0=zero_t,
        t1=t_end_val,
        direction=direction,
        num_steps=final_state.step_idx,
        s0=final_state.s0_buf,
        s1=final_state.s1_buf,
        dt=final_state.dt_buf,
        y0_pos=final_state.y0_pos_buf,
        y0_vel=final_state.y0_vel_buf,
        acc0=final_state.acc0_buf,
        b=final_state.b_buf,
        status=final_status,
        order=order,
        precision=precision,
    )


# ========================================
# 6. Concrete GaussRadauIntegrator NumericalIntegrator
# ========================================

class GaussRadauIntegrator(NumericalIntegrator):
    """Adaptive high-order Gauss-Radau numerical integrator.

    Supports any odd order ``order = 2*m + 1 >= 7`` (default ``15``, the
    classic IAS15 scheme, as well as higher orders such as ``19``, ``23``, and
    ``27`` for double-double precision) and arithmetic backends ``"f64"``
    (IEEE-754 double precision) and ``"d64"`` (106-bit double-double precision).

    Parameters
    ----------
    order : int, default=15
        Odd Gauss-Radau collocation order ``order = 2*m + 1 >= 7``.
    tol : float, optional
        Adaptive step-size tolerance. If ``None``, defaults to ``1e-12`` for
        ``"f64"`` and ``1e-16`` for ``"d64"``.
    max_steps : int, default=2048
        Maximum number of accepted integration steps per propagation direction
        (forward and backward).
    precision : {"f64", "d64"}, default="f64"
        Working floating-point precision for internal propagation and dense
        polynomial storage.
    initial_step : float, default=1e-6
        Initial trial step size in days.
    adaptive_mode : {1, 2}, default=2
        Adaptive step-size error norm mode (``1`` for global acceleration norm,
        ``2`` for componentwise PRS23 norm).
    safety_factor : float, default=0.25
        Step-size safety scaling factor applied during step-size updates.
    min_step : float, default=0.0
        Minimum allowed step size in days (``0.0`` disables the lower bound).

    Notes
    -----
    Calling an instance integrates a ``ForceModel`` over ``[t_start, t_end]``
    and returns a ``BiDirectionalInterpolator`` for dense trajectory evaluation
    at arbitrary epochs inside the propagated interval.
    """

    precision: str = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    initial_step: float = eqx.field(static=True)
    order: int = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    adaptive_mode: int = eqx.field(static=True)
    safety_factor: float = eqx.field(static=True)
    min_step: float = eqx.field(static=True)
    step_controller: GaussRadauStepSizeController

    def __init__(
            self,
            order: int = 15,
            tol: float | None = None,
            max_steps: int = 2048,
            *,
            precision: PrecisionName = "f64",
            initial_step: float = 1e-6,
            adaptive_mode: int = 2,
            safety_factor: float = 0.25,
            min_step: float = 0.0,
    ) -> None:
        order = GaussRadauTable.validate_order(normalize_scalar_int("order", order))
        ops = PrecisionOps.from_name(precision)
        precision = ops.name
        tol_val = normalize_optional_scalar_float("tol", tol)
        # Default tolerance scales with working precision so d64 propagation
        # does not silently run with an f64 step-size tolerance.
        tol = (1.0e-16 if ops.is_d64 else 1.0e-12) if tol_val is None else tol_val
        max_steps = normalize_scalar_int("max_steps", max_steps)
        initial_step = normalize_scalar_float("initial_step", initial_step)
        adaptive_mode = normalize_scalar_int("adaptive_mode", adaptive_mode)
        safety_factor = normalize_scalar_float("safety_factor", safety_factor)
        min_step = normalize_scalar_float("min_step", min_step)

        self._validate_scalar_option("tol", tol)
        self._validate_scalar_option("max_steps", max_steps, integer_only=True)
        self._validate_scalar_option("initial_step", initial_step)
        self._validate_scalar_option("safety_factor", safety_factor)
        self._validate_scalar_option("min_step", min_step, allow_zero=True)
        if adaptive_mode not in ADAPTIVE_MODES:
            raise ValueError(f"adaptive_mode must be one of {ADAPTIVE_MODES}.")

        self.order = order
        self.precision = precision
        self.tol = tol
        self.max_steps = max_steps
        self.initial_step = initial_step
        self.adaptive_mode = adaptive_mode
        self.safety_factor = safety_factor
        self.min_step = min_step
        self.step_controller = GaussRadauStepSizeController(
            tol=tol,
            order=order,
            adaptive_mode=adaptive_mode,
            safety_factor=safety_factor,
            min_step=min_step,
        )

    def _solve_core(
            self,
            force_model: ForceModel,
            y0: Any,
            t0_jd1: Any,
            t0_jd2: Any,
            tau_fwd: Any,
            tau_bwd: Any,
    ) -> Tuple[GaussRadauDenseSolution, GaussRadauDenseSolution]:
        ops = PrecisionOps.from_name(self.precision)
        m = (self.order - 1) // 2
        pc_tol = 1.0e-29 if ops.is_d64 else 1.0e-16
        max_pc_iter = max(24, 2 * m + 10) if ops.is_d64 else max(12, m + 5)
        args = (t0_jd1, t0_jd2)
        y0_pair = (y0[:3], y0[3:6])
        prepare_fn, eval_prepared_fn = _build_background_hooks(force_model)

        def solve_direction(inputs) -> GaussRadauDenseSolution:
            end, initial_step = inputs
            return solve_gauss_radau(
                force_model,
                end,
                initial_step,
                y0_pair,
                args,
                order=self.order,
                precision=self.precision,
                step_controller=self.step_controller,
                max_steps=self.max_steps,
                pc_tol=pc_tol,
                max_pc_iter=max_pc_iter,
                prepare_fn=prepare_fn,
                eval_prepared_fn=eval_prepared_fn,
            )

        solutions = jax.lax.map(
            solve_direction,
            (
                ops.stack((ops.ensure(tau_fwd), ops.ensure(tau_bwd))),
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
                ("order", str(self.order)),
                ("precision", self.precision),
                ("tol", format_float_array(self.tol)),
                ("max_steps", str(self.max_steps)),
                ("initial_step", format_float_array(self.initial_step)),
                ("adaptive_mode", str(self.adaptive_mode)),
                ("safety_factor", format_float_array(self.safety_factor)),
                ("min_step", format_float_array(self.min_step)),
            ],
        )
