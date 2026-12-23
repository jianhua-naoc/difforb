"""Static precision backends unifying ``"f64"`` and ``"d64"``.

Arithmetic and comparisons use standard Python operators (overloaded on
:class:`Double64`). This module provides :class:`PrecisionOps`, an abstract
static backend resolved at JAX trace time for the non-operator JAX primitives
that cannot be overloaded via Python's data model (array constructors,
``where``, ``rsqrt``, ``dot``, ``floor``, ``stack``, compensated summation,
and forward-mode Jacobians).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Literal, Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from difforb.core.d64 import (
    Double64,
    as_d64,
    d64_add,
    d64_concatenate,
    d64_dot,
    d64_eq,
    d64_floor,
    d64_jacfwd,
    d64_maximum,
    d64_minimum,
    d64_ones,
    d64_rsqrt,
    d64_sqrt,
    d64_stack,
    d64_stop_gradient,
    d64_sum,
    d64_where,
    d64_zeros,
    d64_zeros_like,
)

jax.config.update("jax_enable_x64", True)

PrecisionName = Literal["f64", "d64"]
SUPPORTED_PRECISIONS: tuple[PrecisionName, ...] = ("f64", "d64")


def kahan_add(total: Array, compensation: Array, delta: Array) -> tuple[Array, Array]:
    """Kahan compensated summation protected against XLA reassociation."""
    y = delta - compensation
    t = total + y
    t_safe = jax.lax.optimization_barrier(t)
    new_comp = (t_safe - total) - y
    return t, new_comp


class PrecisionOps(ABC):
    """Abstract static precision backend for ``"f64"`` and ``"d64"`` arithmetic."""

    name: PrecisionName
    dtype: jnp.dtype
    is_d64: bool

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        missing = [
            name
            for name in getattr(PrecisionOps, "__abstractmethods__", ())
            if getattr(getattr(cls, name, None), "__isabstractmethod__", False)
        ]
        if missing:
            raise TypeError(f"{cls.__name__} must implement abstract methods: {', '.join(sorted(missing))}")

    @classmethod
    def from_name(cls, precision: PrecisionName) -> type["PrecisionOps"]:
        """Return the static precision backend for ``"f64"`` or ``"d64"``."""
        if precision == "f64":
            return F64Ops
        if precision == "d64":
            return D64Ops
        supported = "', '".join(SUPPORTED_PRECISIONS)
        raise ValueError(f"Unknown precision: {precision!r}. Supported precisions: '{supported}'.")

    @classmethod
    def for_values(cls, *values: Any) -> type["PrecisionOps"]:
        """Infer the static precision backend from runtime/traced argument types.

        Returns :class:`D64Ops` if any argument is a :class:`Double64`, and
        :class:`F64Ops` otherwise.
        """
        return D64Ops if any(isinstance(v, Double64) for v in values) else F64Ops

    @classmethod
    @abstractmethod
    def from_f64(cls, value: ArrayLike) -> Any:
        """Promote a ``float64`` array-like value into this backend."""

    @classmethod
    @abstractmethod
    def from_hi_lo(cls, hi: ArrayLike, lo: ArrayLike) -> Any:
        """Construct a backend array from pre-split ``(hi, lo)`` ``float64`` parts."""

    @classmethod
    @abstractmethod
    def ensure(cls, value: Any) -> Any:
        """Convert any supported value into this backend's representation."""

    @classmethod
    @abstractmethod
    def to_f64(cls, value: Any) -> Array:
        """Extract or round a backend value to IEEE 754 ``float64``."""

    @classmethod
    @abstractmethod
    def zeros(cls, shape: tuple[int, ...] | int = ()) -> Any:
        """Return an array of zeros with ``shape``."""

    @classmethod
    @abstractmethod
    def zeros_like(cls, x: Any) -> Any:
        """Return an array of zeros matching ``x``."""

    @classmethod
    @abstractmethod
    def ones(cls, shape: tuple[int, ...] | int = ()) -> Any:
        """Return an array of ones with ``shape``."""

    @classmethod
    @abstractmethod
    def sqrt(cls, a: Any) -> Any:
        """Elementwise square root."""

    @classmethod
    @abstractmethod
    def rsqrt(cls, a: Any) -> Any:
        """Elementwise reciprocal square root."""

    @classmethod
    @abstractmethod
    def floor(cls, a: Any) -> Array:
        """Elementwise floor returned as ``float64``."""

    @classmethod
    @abstractmethod
    def sum(cls, x: Any, axis: int | None = None) -> Any:
        """Sum elements along ``axis`` (or all axes when ``None``)."""

    @classmethod
    @abstractmethod
    def dot(cls, a: Any, b: Any) -> Any:
        """Inner product along the last axis."""

    @classmethod
    @abstractmethod
    def where(cls, cond: ArrayLike, x: Any, y: Any) -> Any:
        """Elementwise selection between ``x`` and ``y``."""

    @classmethod
    @abstractmethod
    def eq(cls, a: Any, b: Any) -> Array:
        """Elementwise equality comparison."""

    @classmethod
    @abstractmethod
    def minimum(cls, a: Any, b: Any) -> Any:
        """Elementwise minimum."""

    @classmethod
    @abstractmethod
    def maximum(cls, a: Any, b: Any) -> Any:
        """Elementwise maximum."""

    @classmethod
    @abstractmethod
    def stack(cls, values: Sequence[Any], axis: int = 0) -> Any:
        """Stack a sequence of arrays along a new ``axis``."""

    @classmethod
    @abstractmethod
    def concatenate(cls, values: Sequence[Any], axis: int = 0) -> Any:
        """Concatenate a sequence of arrays along ``axis``."""

    @classmethod
    @abstractmethod
    def stop_gradient(cls, x: Any) -> Any:
        """Stop automatic differentiation through ``x``."""

    @classmethod
    @abstractmethod
    def zero_compensation(cls, x: Any) -> Any:
        """Return an initial compensation state for :meth:`add_compensated`."""

    @classmethod
    @abstractmethod
    def add_compensated(cls, total: Any, comp: Any, delta: Any) -> tuple[Any, Any]:
        """Accumulate ``delta`` into ``total`` with backend-appropriate compensation."""

    @classmethod
    @abstractmethod
    def sub_compensation(cls, value: Any, comp: Any) -> Any:
        """Subtract accumulated compensation from ``value``."""

    @classmethod
    @abstractmethod
    def jacfwd(cls, fn: Callable[..., Any], params: Any, *, has_aux: bool = False) -> Any:
        """Compute forward-mode Jacobian of ``fn`` with respect to ``params``."""


class F64Ops(PrecisionOps):
    """Standard IEEE 754 ``float64`` precision backend."""

    name: PrecisionName = "f64"
    dtype: jnp.dtype = jnp.float64
    is_d64: bool = False

    @classmethod
    def from_f64(cls, value: ArrayLike) -> Array:
        return jnp.asarray(value, dtype=cls.dtype)

    @classmethod
    def from_hi_lo(cls, hi: ArrayLike, lo: ArrayLike) -> Array:
        return jnp.asarray(hi, dtype=cls.dtype)

    @classmethod
    def ensure(cls, value: Any) -> Array:
        if isinstance(value, Double64):
            return jnp.asarray(value.to_f64(), dtype=cls.dtype)
        return jnp.asarray(value, dtype=cls.dtype)

    @classmethod
    def to_f64(cls, value: Array) -> Array:
        return jnp.asarray(value, dtype=jnp.float64)

    @classmethod
    def zeros(cls, shape: tuple[int, ...] | int = ()) -> Array:
        return jnp.zeros(shape, dtype=cls.dtype)

    @classmethod
    def zeros_like(cls, x: Array) -> Array:
        return jnp.zeros_like(x, dtype=cls.dtype)

    @classmethod
    def ones(cls, shape: tuple[int, ...] | int = ()) -> Array:
        return jnp.ones(shape, dtype=cls.dtype)

    @classmethod
    def sqrt(cls, a: Array) -> Array:
        return jnp.sqrt(a)

    @classmethod
    def rsqrt(cls, a: Array) -> Array:
        return jax.lax.rsqrt(a)

    @classmethod
    def floor(cls, a: Array) -> Array:
        return jnp.floor(a)

    @classmethod
    def sum(cls, x: Array, axis: int | None = None) -> Array:
        return jnp.sum(x, axis=axis)

    @classmethod
    def dot(cls, a: Array, b: Array) -> Array:
        return jnp.sum(a * b, axis=-1)

    @classmethod
    def where(cls, cond: ArrayLike, x: Array, y: Array) -> Array:
        return jnp.where(cond, x, y)

    @classmethod
    def eq(cls, a: Array, b: Array) -> Array:
        return a == b

    @classmethod
    def minimum(cls, a: Array, b: Array) -> Array:
        return jnp.minimum(a, b)

    @classmethod
    def maximum(cls, a: Array, b: Array) -> Array:
        return jnp.maximum(a, b)

    @classmethod
    def stack(cls, values: Sequence[Array], axis: int = 0) -> Array:
        return jnp.stack(values, axis=axis)

    @classmethod
    def concatenate(cls, values: Sequence[Array], axis: int = 0) -> Array:
        return jnp.concatenate(values, axis=axis)

    @classmethod
    def stop_gradient(cls, x: Array) -> Array:
        return jax.lax.stop_gradient(x)

    @classmethod
    def zero_compensation(cls, x: Array) -> Array:
        return jnp.zeros_like(x, dtype=cls.dtype)

    @classmethod
    def add_compensated(cls, total: Array, comp: Array, delta: Array) -> tuple[Array, Array]:
        return kahan_add(total, comp, delta)

    @classmethod
    def sub_compensation(cls, value: Array, comp: Array) -> Array:
        return value - comp

    @classmethod
    def jacfwd(cls, fn: Callable[..., Any], params: Array, *, has_aux: bool = False) -> Any:
        return jax.jacfwd(fn, has_aux=has_aux)(params)


class D64Ops(PrecisionOps):
    """Double-double (106-bit significand) precision backend."""

    name: PrecisionName = "d64"
    dtype: jnp.dtype = jnp.float64
    is_d64: bool = True

    @classmethod
    def from_f64(cls, value: ArrayLike) -> Double64:
        return Double64.from_f64(value)

    @classmethod
    def from_hi_lo(cls, hi: ArrayLike, lo: ArrayLike) -> Double64:
        return Double64(jnp.asarray(hi, dtype=jnp.float64), jnp.asarray(lo, dtype=jnp.float64))

    @classmethod
    def ensure(cls, value: Any) -> Double64:
        return as_d64(value)

    @classmethod
    def to_f64(cls, value: Double64) -> Array:
        return value.hi

    @classmethod
    def zeros(cls, shape: tuple[int, ...] | int = ()) -> Double64:
        return d64_zeros(shape)

    @classmethod
    def zeros_like(cls, x: Double64) -> Double64:
        return d64_zeros_like(x)

    @classmethod
    def ones(cls, shape: tuple[int, ...] | int = ()) -> Double64:
        return d64_ones(shape)

    @classmethod
    def sqrt(cls, a: Double64) -> Double64:
        return d64_sqrt(a)

    @classmethod
    def rsqrt(cls, a: Double64) -> Double64:
        return d64_rsqrt(a)

    @classmethod
    def floor(cls, a: Double64) -> Array:
        return d64_floor(a)

    @classmethod
    def sum(cls, x: Double64, axis: int | None = None) -> Double64:
        return d64_sum(x, axis=axis)

    @classmethod
    def dot(cls, a: Double64, b: Double64) -> Double64:
        return d64_dot(a, b)

    @classmethod
    def where(cls, cond: ArrayLike, x: Double64, y: Double64) -> Double64:
        return d64_where(cond, x, y)

    @classmethod
    def eq(cls, a: Double64, b: Double64) -> Array:
        return d64_eq(a, b)

    @classmethod
    def minimum(cls, a: Double64, b: Double64) -> Double64:
        return d64_minimum(a, b)

    @classmethod
    def maximum(cls, a: Double64, b: Double64) -> Double64:
        return d64_maximum(a, b)

    @classmethod
    def stack(cls, values: Sequence[Double64], axis: int = 0) -> Double64:
        return d64_stack(values, axis=axis)

    @classmethod
    def concatenate(cls, values: Sequence[Double64], axis: int = 0) -> Double64:
        return d64_concatenate(values, axis=axis)

    @classmethod
    def stop_gradient(cls, x: Double64) -> Double64:
        return d64_stop_gradient(x)

    @classmethod
    def zero_compensation(cls, x: Double64) -> None:
        return None

    @classmethod
    def add_compensated(cls, total: Double64, comp: None, delta: Double64) -> tuple[Double64, None]:
        return d64_add(total, delta), None

    @classmethod
    def sub_compensation(cls, value: Double64, comp: None) -> Double64:
        return value

    @classmethod
    def jacfwd(cls, fn: Callable[..., Any], params: Double64, *, has_aux: bool = False) -> Any:
        return d64_jacfwd(fn, params, has_aux=has_aux)
