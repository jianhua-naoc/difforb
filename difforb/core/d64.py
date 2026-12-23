"""Double-double (106-bit significand) floating-point arithmetic for JAX.

A ``Double64`` value represents an unevaluated sum ``hi + lo`` of two
IEEE 754 ``float64`` arrays satisfying ``|lo| <= 0.5 * ulp(hi)``. All
error-free transformations insert ``jax.lax.optimization_barrier`` so XLA
algebraic simplification cannot fold away error terms under ``jax.jit``.

Core arithmetic primitives define ``@jax.custom_jvp`` rules in double-double
arithmetic so forward-mode differentiation (``jax.jvp`` / ``d64_jacfwd``) keeps
compact XLA graphs and full double-double tangent precision.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any, Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

jax.config.update("jax_enable_x64", True)

_SPLIT_MASK_U64 = jnp.uint64(0xFFFFFFFFF8000000)


# =============================================================================
# Error-free transformations (protected against XLA/LLVM reassociation & FMA)
# =============================================================================

def _two_sum(a: Array, b: Array) -> tuple[Array, Array]:
    """Knuth's error-free transformation for ``a + b = s + e``."""
    s = jax.lax.optimization_barrier(a + b)
    v = jax.lax.optimization_barrier(s - a)
    a_virtual = jax.lax.optimization_barrier(s - v)
    e = (a - a_virtual) + (b - v)
    return s, e


def _quick_two_sum(a: Array, b: Array) -> tuple[Array, Array]:
    """Dekker's fast error-free sum assuming ``|a| >= |b|``."""
    s = jax.lax.optimization_barrier(a + b)
    e = b - jax.lax.optimization_barrier(s - a)
    return s, e


def _split_f64(a: Array) -> tuple[Array, Array]:
    """Split a ``float64`` value into 26-bit ``a_hi`` and 27-bit ``a_lo``.

    Uses an IEEE 754 ``uint64`` mantissa bitmask instead of Veltkamp's
    ``(2**27 + 1) * a - a`` so LLVM FMA contraction cannot fold away the
    rounding step, and so values of any finite magnitude split without overflow.
    """
    bits = jax.lax.bitcast_convert_type(a, jnp.uint64)
    a_hi = jax.lax.bitcast_convert_type(jnp.bitwise_and(bits, _SPLIT_MASK_U64), jnp.float64)
    a_lo = a - a_hi
    return a_hi, a_lo


@jax.custom_jvp
def _freeze_f64(x: Array) -> Array:
    """Force IEEE 754 ``float64`` rounding and block LLVM FMA contraction.

    ``jax.lax.optimization_barrier`` blocks XLA HLO algebraic passes, while
    ``copysign(abs(x), x)`` is a bit-exact identity on all IEEE 754 values
    that prevents downstream LLVM codegen from contracting a preceding multiply
    into an FMA with a subsequent add/subtract.
    """
    return jax.lax.optimization_barrier(jnp.copysign(jnp.abs(x), x))


def _freeze_f64_jvp(primals, tangents):
    (x,) = primals
    (t,) = tangents
    if _is_symbolic_zero(t):
        return _freeze_f64(x), t
    return _freeze_f64(x), _freeze_f64(t)


_freeze_f64.defjvp(_freeze_f64_jvp, symbolic_zeros=True)


def _two_prod(a: Array, b: Array) -> tuple[Array, Array]:
    """Dekker's error-free transformation for ``a * b = p + e``."""
    p = _freeze_f64(a * b)
    a_hi, a_lo = _split_f64(a)
    b_hi, b_lo = _split_f64(b)
    err = jax.lax.optimization_barrier(a_hi * b_hi - p)
    err = jax.lax.optimization_barrier(err + a_hi * b_lo)
    err = jax.lax.optimization_barrier(err + a_lo * b_hi)
    err = err + _freeze_f64(a_lo * b_lo)
    return p, err


# =============================================================================
# Primal double-double kernels
# =============================================================================

def _d64_add_primal(a_hi: Array, a_lo: Array, b_hi: Array, b_lo: Array) -> tuple[Array, Array]:
    """IEEE-accurate double-double addition safe under catastrophic cancellation."""
    s1, s2 = _two_sum(a_hi, b_hi)
    t1, t2 = _two_sum(a_lo, b_lo)
    c = s2 + t1
    v_hi, v_lo = _quick_two_sum(s1, c)
    w = t2 + v_lo
    return _quick_two_sum(v_hi, w)


def _d64_mul_primal(a_hi: Array, a_lo: Array, b_hi: Array, b_lo: Array) -> tuple[Array, Array]:
    """Accurate double-double multiplication."""
    p1, p2 = _two_prod(a_hi, b_hi)
    p2 = p2 + (a_hi * b_lo + a_lo * b_hi)
    return _quick_two_sum(p1, p2)


def _d64_div_primal(a_hi: Array, a_lo: Array, b_hi: Array, b_lo: Array) -> tuple[Array, Array]:
    """Three-term accurate double-double division."""
    q1 = a_hi / b_hi
    z1 = jnp.zeros_like(q1)
    p_hi, p_lo = _d64_mul_primal(q1, z1, b_hi, b_lo)
    r_hi, r_lo = _d64_add_primal(a_hi, a_lo, -p_hi, -p_lo)
    q2 = r_hi / b_hi
    z2 = jnp.zeros_like(q2)
    p2_hi, p2_lo = _d64_mul_primal(q2, z2, b_hi, b_lo)
    r2_hi, _ = _d64_add_primal(r_hi, r_lo, -p2_hi, -p2_lo)
    q3 = r2_hi / b_hi
    s_hi, s_lo = _quick_two_sum(q1, q2)
    return _d64_add_primal(s_hi, s_lo, q3, jnp.zeros_like(q3))


def _d64_sqrt_primal(a_hi: Array, a_lo: Array) -> tuple[Array, Array]:
    """Double-double square root via one Newton-Raphson refinement."""
    is_zero = (a_hi == 0.0) & (a_lo == 0.0)
    safe_hi = jnp.where(is_zero, 1.0, a_hi)
    safe_lo = jnp.where(is_zero, 0.0, a_lo)
    x0 = jnp.sqrt(safe_hi)
    sq_hi, sq_lo = _two_prod(x0, x0)
    rem_hi, _ = _d64_add_primal(safe_hi, safe_lo, -sq_hi, -sq_lo)
    corr = rem_hi / (2.0 * x0)
    hi, lo = _quick_two_sum(x0, corr)
    zero = jnp.zeros_like(hi)
    return jnp.where(is_zero, zero, hi), jnp.where(is_zero, zero, lo)


def _d64_rsqrt_primal(a_hi: Array, a_lo: Array) -> tuple[Array, Array]:
    """Double-double reciprocal square root via one Newton-Raphson step."""
    y0 = jax.lax.rsqrt(a_hi)
    y0_sq_hi, y0_sq_lo = _two_prod(y0, y0)
    ay2_hi, ay2_lo = _d64_mul_primal(a_hi, a_lo, y0_sq_hi, y0_sq_lo)
    # ay2_hi is within ~1e-15 of 1, so (1.0 - ay2_hi) is exact by Sterbenz's
    # lemma and the O(1e-16) Newton residual only needs float64 arithmetic to
    # reach full 106-bit accuracy (saving two d64 adds and one d64 mul).
    res = jax.lax.optimization_barrier(1.0 - ay2_hi) - ay2_lo
    corr = (0.5 * y0) * res
    return _quick_two_sum(y0, corr)


# =============================================================================
# Double64 PyTree container
# =============================================================================

class _D64IndexUpdateRef:
    """Lightweight ``.at[idx].set(value)`` helper matching JAX's ``Array.at`` API."""

    def __init__(self, target: "Double64", idx: Any) -> None:
        self._target = target
        self._idx = idx

    def set(self, value: "Double64 | ArrayLike") -> "Double64":
        val = as_d64(value)
        return Double64(
            self._target.hi.at[self._idx].set(val.hi),
            self._target.lo.at[self._idx].set(val.lo),
        )


class _D64IndexUpdateHelper:
    """Proxy returned by :attr:`Double64.at`."""

    def __init__(self, target: "Double64") -> None:
        self._target = target

    def __getitem__(self, idx: Any) -> _D64IndexUpdateRef:
        return _D64IndexUpdateRef(self._target, idx)


class Double64(eqx.Module):
    """JAX PyTree storing a double-double array as ``(hi, lo)`` ``float64`` pairs."""

    hi: Array
    lo: Array

    def __init__(self, hi: ArrayLike, lo: ArrayLike | None = None) -> None:
        hi_arr = jnp.asarray(hi, dtype=jnp.float64)
        if lo is None:
            lo_arr = jnp.zeros_like(hi_arr)
        else:
            lo_arr = jnp.asarray(lo, dtype=jnp.float64)
            hi_arr, lo_arr = jnp.broadcast_arrays(hi_arr, lo_arr)
        self.hi = hi_arr
        self.lo = lo_arr

    @classmethod
    def from_f64(cls, value: ArrayLike) -> "Double64":
        """Promote a ``float64`` array-like value to ``Double64`` with zero low part."""
        if isinstance(value, cls):
            return value
        hi = _freeze_f64(jnp.asarray(value, dtype=jnp.float64))
        return cls(hi, jnp.zeros_like(hi))

    @classmethod
    def from_pair(cls, hi: ArrayLike, lo: ArrayLike) -> "Double64":
        """Construct a normalized ``Double64`` from two ``float64`` parts."""
        hi_arr = jnp.asarray(hi, dtype=jnp.float64)
        lo_arr = jnp.asarray(lo, dtype=jnp.float64)
        hi_arr, lo_arr = jnp.broadcast_arrays(hi_arr, lo_arr)
        s_hi, s_lo = _two_sum(hi_arr, lo_arr)
        return cls(s_hi, s_lo)

    @classmethod
    def from_decimal(cls, value: Decimal | int | float | str) -> "Double64":
        """Convert a high-precision ``Decimal`` (or scalar) to a scalar ``Double64``."""
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 60)
            dec = value if isinstance(value, Decimal) else Decimal(str(value))
            hi = float(dec)
            lo = float(dec - Decimal.from_float(hi))
        return cls(jnp.asarray(hi, dtype=jnp.float64), jnp.asarray(lo, dtype=jnp.float64))

    @classmethod
    def from_decimals(cls, values: Any) -> "Double64":
        """Convert a nested sequence of ``Decimal``/scalars into a ``Double64`` array."""
        if isinstance(values, (Decimal, int, float, str)):
            return cls.from_decimal(values)

        def _split_nested(obj):
            if isinstance(obj, (Decimal, int, float, str)):
                dec = obj if isinstance(obj, Decimal) else Decimal(str(obj))
                hi = float(dec)
                lo = float(dec - Decimal.from_float(hi))
                return hi, lo
            pairs = [_split_nested(item) for item in obj]
            return [p[0] for p in pairs], [p[1] for p in pairs]

        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 60)
            hi_nested, lo_nested = _split_nested(values)
        return cls(jnp.asarray(hi_nested, dtype=jnp.float64), jnp.asarray(lo_nested, dtype=jnp.float64))

    def to_f64(self) -> Array:
        """Round back to IEEE 754 ``float64``."""
        return self.hi + self.lo

    @property
    def shape(self) -> tuple[int, ...]:
        return self.hi.shape

    @property
    def ndim(self) -> int:
        return self.hi.ndim

    @property
    def size(self) -> int:
        return self.hi.size

    @property
    def dtype(self) -> jnp.dtype:
        return self.hi.dtype

    def reshape(self, *shape) -> "Double64":
        return Double64(self.hi.reshape(*shape), self.lo.reshape(*shape))

    def __getitem__(self, key: Any) -> "Double64":
        return Double64(self.hi[key], self.lo[key])

    @property
    def at(self) -> _D64IndexUpdateHelper:
        """Functional index update matching JAX's ``arr.at[idx].set(val)``."""
        return _D64IndexUpdateHelper(self)

    def __neg__(self) -> "Double64":
        return Double64(-self.hi, -self.lo)

    def __pos__(self) -> "Double64":
        return self

    def __abs__(self) -> "Double64":
        return d64_abs(self)

    def __add__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_add(self, as_d64(other))

    def __radd__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_add(as_d64(other), self)

    def __sub__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_sub(self, as_d64(other))

    def __rsub__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_sub(as_d64(other), self)

    def __mul__(self, other: "Double64 | ArrayLike") -> "Double64":
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            val = float(other)
            if val == 1.0:
                return self
            if val == -1.0:
                return -self
            if val in (2.0, -2.0, 4.0, -4.0, 0.5, -0.5):
                return d64_scale_pow2(self, val)
        return d64_mul(self, as_d64(other))

    def __rmul__(self, other: "Double64 | ArrayLike") -> "Double64":
        return self.__mul__(other)

    def __truediv__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_div(self, as_d64(other))

    def __rtruediv__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_div(as_d64(other), self)

    def __matmul__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_matmul(self, as_d64(other))

    def __rmatmul__(self, other: "Double64 | ArrayLike") -> "Double64":
        return d64_matmul(as_d64(other), self)

    def __lt__(self, other: "Double64 | ArrayLike") -> Array:
        return d64_lt(self, as_d64(other))

    def __le__(self, other: "Double64 | ArrayLike") -> Array:
        return d64_le(self, as_d64(other))

    def __gt__(self, other: "Double64 | ArrayLike") -> Array:
        return d64_gt(self, as_d64(other))

    def __ge__(self, other: "Double64 | ArrayLike") -> Array:
        return d64_ge(self, as_d64(other))


def as_d64(x: Double64 | ArrayLike) -> Double64:
    """Coerce an array-like or ``Double64`` to ``Double64``."""
    if isinstance(x, Double64):
        return x
    return Double64.from_f64(x)


def d64_scale_pow2(x: Double64, factor: float) -> Double64:
    """Multiply by an exact power of two (e.g. ``0.5``, ``2.0``, ``-0.5``)."""
    return Double64(x.hi * factor, x.lo * factor)


# =============================================================================
# Differentiable Double64 primitives with exact d64-precision custom JVP rules
# =============================================================================

# Symbolic-zero JVP helpers: Double64 kernels contain optimization barriers that
# prevent XLA from constant-folding materialized zero tangents. Handling
# SymbolicZero directly skips dead tangent arithmetic for constant operands.

def _is_symbolic_zero(x: Any) -> bool:
    return isinstance(x, SymbolicZero)


def _d64_tangent_is_zero(dx: Double64) -> bool:
    return _is_symbolic_zero(dx.hi) and _is_symbolic_zero(dx.lo)


def _d64_symbolic_zero_like(out: Double64) -> Double64:
    zero = SymbolicZero(jax.core.ShapedArray(out.shape, jnp.float64))
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(out), [zero, zero])


def _materialize_d64_tangent(dx: Double64) -> Double64:
    hi = jnp.zeros(dx.hi.aval.shape, dtype=jnp.float64) if _is_symbolic_zero(dx.hi) else dx.hi
    lo = jnp.zeros(dx.lo.aval.shape, dtype=jnp.float64) if _is_symbolic_zero(dx.lo) else dx.lo
    return Double64(hi, lo)


def _broadcast_d64_tangent(dx: Double64, shape: tuple[int, ...]) -> Double64:
    val = _materialize_d64_tangent(dx)
    if val.shape == shape:
        return val
    return Double64(jnp.broadcast_to(val.hi, shape), jnp.broadcast_to(val.lo, shape))


@jax.custom_jvp
def d64_add(a: Double64, b: Double64) -> Double64:
    """Add two ``Double64`` arrays."""
    hi, lo = _d64_add_primal(a.hi, a.lo, b.hi, b.lo)
    return Double64(hi, lo)


def _d64_add_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    out = d64_add(a, b)
    za, zb = _d64_tangent_is_zero(da), _d64_tangent_is_zero(db)
    if za and zb:
        return out, _d64_symbolic_zero_like(out)
    if zb:
        return out, _broadcast_d64_tangent(da, out.shape)
    if za:
        return out, _broadcast_d64_tangent(db, out.shape)
    return out, d64_add(_materialize_d64_tangent(da), _materialize_d64_tangent(db))


d64_add.defjvp(_d64_add_jvp, symbolic_zeros=True)


@jax.custom_jvp
def d64_sub(a: Double64, b: Double64) -> Double64:
    """Subtract two ``Double64`` arrays."""
    hi, lo = _d64_add_primal(a.hi, a.lo, -b.hi, -b.lo)
    return Double64(hi, lo)


def _d64_sub_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    out = d64_sub(a, b)
    za, zb = _d64_tangent_is_zero(da), _d64_tangent_is_zero(db)
    if za and zb:
        return out, _d64_symbolic_zero_like(out)
    if zb:
        return out, _broadcast_d64_tangent(da, out.shape)
    if za:
        return out, -_broadcast_d64_tangent(db, out.shape)
    return out, d64_sub(_materialize_d64_tangent(da), _materialize_d64_tangent(db))


d64_sub.defjvp(_d64_sub_jvp, symbolic_zeros=True)


@jax.custom_jvp
def d64_mul(a: Double64, b: Double64) -> Double64:
    """Multiply two ``Double64`` arrays."""
    hi, lo = _d64_mul_primal(a.hi, a.lo, b.hi, b.lo)
    return Double64(hi, lo)


def _d64_mul_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    out = d64_mul(a, b)
    za, zb = _d64_tangent_is_zero(da), _d64_tangent_is_zero(db)
    if za and zb:
        return out, _d64_symbolic_zero_like(out)
    if zb:
        return out, d64_mul(_materialize_d64_tangent(da), b)
    if za:
        return out, d64_mul(a, _materialize_d64_tangent(db))
    return out, d64_add(
        d64_mul(_materialize_d64_tangent(da), b),
        d64_mul(a, _materialize_d64_tangent(db)),
    )


d64_mul.defjvp(_d64_mul_jvp, symbolic_zeros=True)


@jax.custom_jvp
def d64_div(a: Double64, b: Double64) -> Double64:
    """Divide two ``Double64`` arrays."""
    hi, lo = _d64_div_primal(a.hi, a.lo, b.hi, b.lo)
    return Double64(hi, lo)


def _d64_div_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    q = d64_div(a, b)
    za, zb = _d64_tangent_is_zero(da), _d64_tangent_is_zero(db)
    if za and zb:
        return q, _d64_symbolic_zero_like(q)
    if zb:
        return q, d64_div(_materialize_d64_tangent(da), b)
    if za:
        return q, d64_div(-d64_mul(q, _materialize_d64_tangent(db)), b)
    dq = d64_div(d64_sub(_materialize_d64_tangent(da), d64_mul(q, _materialize_d64_tangent(db))), b)
    return q, dq


d64_div.defjvp(_d64_div_jvp, symbolic_zeros=True)


@jax.custom_jvp
def d64_sqrt(a: Double64) -> Double64:
    """Compute the square root of a non-negative ``Double64`` array."""
    hi, lo = _d64_sqrt_primal(a.hi, a.lo)
    return Double64(hi, lo)


def _d64_sqrt_jvp(primals, tangents):
    (a,) = primals
    (da,) = tangents
    s = d64_sqrt(a)
    if _d64_tangent_is_zero(da):
        return s, _d64_symbolic_zero_like(s)
    is_zero = (a.hi == 0.0) & (a.lo == 0.0)
    one = d64_ones(s.shape)
    safe_s = d64_where(is_zero, one, s)
    ds = d64_div(_materialize_d64_tangent(da), d64_scale_pow2(safe_s, 2.0))
    ds = d64_where(is_zero, d64_zeros_like(ds), ds)
    return s, ds


d64_sqrt.defjvp(_d64_sqrt_jvp, symbolic_zeros=True)


@jax.custom_jvp
def d64_rsqrt(a: Double64) -> Double64:
    """Compute ``a^(-1/2)`` for a positive ``Double64`` array."""
    hi, lo = _d64_rsqrt_primal(a.hi, a.lo)
    return Double64(hi, lo)


def _d64_rsqrt_jvp(primals, tangents):
    (a,) = primals
    (da,) = tangents
    r = d64_rsqrt(a)
    if _d64_tangent_is_zero(da):
        return r, _d64_symbolic_zero_like(r)
    r3 = d64_mul(r, d64_mul(r, r))
    dr = d64_mul(d64_scale_pow2(r3, -0.5), _materialize_d64_tangent(da))
    return r, dr


d64_rsqrt.defjvp(_d64_rsqrt_jvp, symbolic_zeros=True)


def d64_floor(a: Double64) -> Array:
    """Return the exact mathematical floor of a ``Double64`` as ``float64``."""
    f_hi = jnp.floor(a.hi)
    return jnp.where((f_hi == a.hi) & (a.lo < 0.0), f_hi - 1.0, f_hi)


def d64_neg(a: Double64) -> Double64:
    """Negate a ``Double64`` array."""
    return Double64(-a.hi, -a.lo)


def d64_abs(a: Double64) -> Double64:
    """Return the exact absolute value of a ``Double64`` array."""
    is_neg = (a.hi < 0.0) | ((a.hi == 0.0) & (a.lo < 0.0))
    return Double64(jnp.where(is_neg, -a.hi, a.hi), jnp.where(is_neg, -a.lo, a.lo))


# =============================================================================
# Comparisons, selection, construction, and linear algebra
# =============================================================================

def d64_where(cond: ArrayLike, x: Double64, y: Double64) -> Double64:
    """Elementwise select between two ``Double64`` arrays."""
    return Double64(jnp.where(cond, x.hi, y.hi), jnp.where(cond, x.lo, y.lo))


def d64_lt(a: Double64, b: Double64) -> Array:
    """Exact ``a < b`` comparison."""
    return (a.hi < b.hi) | ((a.hi == b.hi) & (a.lo < b.lo))


def d64_le(a: Double64, b: Double64) -> Array:
    """Exact ``a <= b`` comparison."""
    return (a.hi < b.hi) | ((a.hi == b.hi) & (a.lo <= b.lo))


def d64_gt(a: Double64, b: Double64) -> Array:
    """Exact ``a > b`` comparison."""
    return (a.hi > b.hi) | ((a.hi == b.hi) & (a.lo > b.lo))


def d64_ge(a: Double64, b: Double64) -> Array:
    """Exact ``a >= b`` comparison."""
    return (a.hi > b.hi) | ((a.hi == b.hi) & (a.lo >= b.lo))


def d64_eq(a: Double64, b: Double64) -> Array:
    """Exact ``a == b`` comparison."""
    return (a.hi == b.hi) & (a.lo == b.lo)


def d64_minimum(a: Double64, b: Double64) -> Double64:
    """Elementwise minimum of two ``Double64`` arrays."""
    return d64_where(d64_le(a, b), a, b)


def d64_maximum(a: Double64, b: Double64) -> Double64:
    """Elementwise maximum of two ``Double64`` arrays."""
    return d64_where(d64_ge(a, b), a, b)


def d64_zeros(shape: tuple[int, ...] | int = ()) -> Double64:
    """Create a ``Double64`` array filled with zeros."""
    z = jnp.zeros(shape, dtype=jnp.float64)
    return Double64(z, z)


def d64_zeros_like(x: Double64) -> Double64:
    """Create a zero ``Double64`` array with the same shape as ``x``."""
    z = jnp.zeros_like(x.hi)
    return Double64(z, z)


def d64_ones(shape: tuple[int, ...] | int = ()) -> Double64:
    """Create a ``Double64`` array filled with ones."""
    return Double64(jnp.ones(shape, dtype=jnp.float64), jnp.zeros(shape, dtype=jnp.float64))


def d64_stack(values: Sequence[Double64], axis: int = 0) -> Double64:
    """Stack a sequence of ``Double64`` arrays along ``axis``."""
    return Double64(
        jnp.stack([v.hi for v in values], axis=axis),
        jnp.stack([v.lo for v in values], axis=axis),
    )


def d64_concatenate(values: Sequence[Double64], axis: int = 0) -> Double64:
    """Concatenate a sequence of ``Double64`` arrays along ``axis``."""
    return Double64(
        jnp.concatenate([v.hi for v in values], axis=axis),
        jnp.concatenate([v.lo for v in values], axis=axis),
    )


def d64_stop_gradient(x: Double64) -> Double64:
    """Stop gradients through both halves of a ``Double64`` array."""
    return Double64(jax.lax.stop_gradient(x.hi), jax.lax.stop_gradient(x.lo))


def d64_sum(x: Double64, axis: int | None = None) -> Double64:
    """Sum a ``Double64`` array along ``axis`` (or all axes when ``None``)."""
    if axis is None:
        flat = Double64(x.hi.reshape(-1), x.lo.reshape(-1))
        return d64_sum(flat, axis=0)
    axis = axis % x.ndim
    moved_hi = jnp.moveaxis(x.hi, axis, 0)
    moved_lo = jnp.moveaxis(x.lo, axis, 0)
    n = moved_hi.shape[0]
    if n == 0:
        return d64_zeros(moved_hi.shape[1:])
    if n == 1:
        return Double64(moved_hi[0], moved_lo[0])
    # Unroll tiny reductions (e.g. 3D vectors) to keep HLO compact and L1-cache friendly.
    if n <= 4:
        acc = Double64(moved_hi[0], moved_lo[0])
        for i in range(1, n):
            acc = d64_add(acc, Double64(moved_hi[i], moved_lo[i]))
        return acc

    def _body(carry, elem):
        return d64_add(carry, Double64(elem[0], elem[1])), None

    init = Double64(moved_hi[0], moved_lo[0])
    total, _ = jax.lax.scan(_body, init, (moved_hi[1:], moved_lo[1:]))
    return total


def d64_dot(a: Double64, b: Double64) -> Double64:
    """Inner product along the last axis of two ``Double64`` arrays."""
    return d64_sum(d64_mul(a, b), axis=-1)


def d64_matmul(a: Double64, b: Double64) -> Double64:
    """Matrix-vector, vector-matrix, or matrix-matrix multiplication for ``Double64``."""
    if a.ndim == 1 and b.ndim == 2:
        # (K,) @ (K, N) -> (N,)
        prod = d64_mul(Double64(a.hi[:, None], a.lo[:, None]), b)
        return d64_sum(prod, axis=0)
    if a.ndim == 2 and b.ndim == 1:
        # (M, K) @ (K,) -> (M,)
        prod = d64_mul(a, Double64(b.hi[None, :], b.lo[None, :]))
        return d64_sum(prod, axis=-1)
    if a.ndim == 2 and b.ndim == 2:
        # (M, K) @ (K, N) -> (M, N)
        a_exp = Double64(a.hi[:, :, None], a.lo[:, :, None])
        b_exp = Double64(b.hi[None, :, :], b.lo[None, :, :])
        return d64_sum(d64_mul(a_exp, b_exp), axis=1)
    raise ValueError(
        f"d64_matmul expects 1D@2D, 2D@1D, or 2D@2D arrays, got shapes {a.shape} and {b.shape}."
    )


def d64_jacfwd(
        fn: Callable[..., Any],
        params: Double64,
        *,
        has_aux: bool = False,
) -> Any:
    """Compute a forward-mode Jacobian with one column per physical Double64 parameter.

    Unlike calling ``jax.jacfwd`` directly on a ``Double64`` PyTree (which
    treats ``hi`` and ``lo`` as separate inputs and doubles the column count),
    this helper seeds one unit ``Double64`` tangent ``Double64(e_j, 0)`` per
    parameter and propagates full double-double tangents through ``jax.jvp``.
    """
    if params.ndim != 1:
        raise ValueError(f"d64_jacfwd expects a 1D parameter vector, got shape {params.shape}.")
    n_params = params.shape[0]
    eye = jnp.eye(n_params, dtype=jnp.float64)
    zeros = jnp.zeros_like(eye)

    if has_aux:
        def _jvp_one(tangent_hi, tangent_lo):
            tangent = Double64(tangent_hi, tangent_lo)
            (primal, aux), (d_primal, _) = jax.jvp(fn, (params,), (tangent,))
            return d_primal, aux

        jac_cols, aux_batched = jax.vmap(_jvp_one)(eye, zeros)
        jac = jax.tree_util.tree_map(lambda leaf: jnp.moveaxis(leaf, 0, -1), jac_cols)
        aux = jax.tree_util.tree_map(lambda leaf: leaf[0] if eqx.is_array(leaf) else leaf, aux_batched)
        return jac, aux

    def _jvp_one(tangent_hi, tangent_lo):
        tangent = Double64(tangent_hi, tangent_lo)
        _, d_primal = jax.jvp(fn, (params,), (tangent,))
        return d_primal

    jac_cols = jax.vmap(_jvp_one)(eye, zeros)
    return jax.tree_util.tree_map(lambda leaf: jnp.moveaxis(leaf, 0, -1), jac_cols)
