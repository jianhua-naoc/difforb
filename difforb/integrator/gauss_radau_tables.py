"""High-precision Gauss-Radau node and polynomial coefficient table generator.

Generates exact left Gauss-Radau nodes ``0 = h_0 < h_1 < ... < h_m < 1`` and
Everhart / IAS15 polynomial conversion matrices for any odd integration order
``order = 2*m + 1 >= 7`` (e.g. ``15`` for IAS15, ``19`` for RADAU19, ``23`` for
RADAU23, ``27`` for RADAU27). All constants are computed in 60-digit
``decimal.Decimal`` arithmetic (standard library, zero extra dependencies) and
cast into the requested precision backend (``"f64"`` or ``"d64"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from math import comb, factorial
from typing import Any, ClassVar

import numpy as np

from difforb.core.precision import PrecisionName, PrecisionOps


@dataclass(frozen=True)
class GaussRadauTable:
    """Precision-cast Gauss-Radau constants for order ``2*m + 1``."""

    _DECIMAL_PREC: ClassVar[int] = 60

    order: int
    m: int
    precision: str
    factorial_m: float
    h: Any
    h_sub: Any
    r_inv_mat: Any
    b_update_mat: Any
    g_update_mat: Any
    bezier_mat: Any
    inv_pos_denoms: Any
    inv_vel_denoms: Any
    pos_eval_mat: Any
    vel_eval_mat: Any

    @staticmethod
    def validate_order(order: int) -> int:
        """Validate that ``order`` is an odd integer ``>= 7``."""
        if not isinstance(order, int) or isinstance(order, bool):
            raise ValueError("order must be an odd integer >= 7.")
        if order < 7 or order % 2 == 0:
            raise ValueError(f"Gauss-Radau order must be an odd integer >= 7, got {order}.")
        return order

    @staticmethod
    def _legendre_and_deriv(n: int, x: Decimal) -> tuple[Decimal, Decimal]:
        """Evaluate ``P_n(x)`` and ``P'_n(x)`` using three-term recurrences."""
        if n == 0:
            return Decimal(1), Decimal(0)
        if n == 1:
            return x, Decimal(1)
        p_prev = Decimal(1)
        p_curr = x
        dp_prev = Decimal(0)
        dp_curr = Decimal(1)
        for k in range(2, n + 1):
            dk = Decimal(k)
            two_k_minus_1 = Decimal(2 * k - 1)
            k_minus_1 = Decimal(k - 1)
            p_next = (two_k_minus_1 * x * p_curr - k_minus_1 * p_prev) / dk
            dp_next = (two_k_minus_1 * (p_curr + x * dp_curr) - k_minus_1 * dp_prev) / dk
            p_prev, p_curr = p_curr, p_next
            dp_prev, dp_curr = dp_curr, dp_next
        return p_curr, dp_curr

    @classmethod
    def _compute_radau_nodes(cls, m: int) -> list[Decimal]:
        """Compute left Gauss-Radau nodes ``[h_0=0, h_1, ..., h_m]`` on ``[0, 1]``.

        The non-zero nodes are ``h_k = (1 + x_k) / 2`` where ``x_k`` are the roots
        of ``P_m(x) + P_{m+1}(x) = 0`` on ``(-1, 1)`` (equivalently the roots of
        the Jacobi polynomial ``P_m^{(0, 1)}(x)``).
        """
        # Initial 15-digit guesses via Golub-Welsch for Jacobi P_m^{(0, 1)}(x).
        k = np.arange(m, dtype=np.float64)
        diag = 1.0 / ((2.0 * k + 1.0) * (2.0 * k + 3.0))
        k_off = np.arange(1, m, dtype=np.float64)
        off = np.sqrt(k_off * (k_off + 1.0)) / (2.0 * k_off + 1.0)
        jacobi = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        init_xs = np.linalg.eigvalsh(jacobi)

        nodes = [Decimal(0)]
        one = Decimal(1)
        two = Decimal(2)
        tol = Decimal(10) ** (-(cls._DECIMAL_PREC - 6))

        with localcontext() as ctx:
            ctx.prec = cls._DECIMAL_PREC
            for x0 in init_xs:
                x = Decimal.from_float(float(x0))
                for _ in range(12):
                    pm, dpm = cls._legendre_and_deriv(m, x)
                    pm1, dpm1 = cls._legendre_and_deriv(m + 1, x)
                    f = pm + pm1
                    df = dpm + dpm1
                    step = f / df
                    x = x - step
                    if abs(step) <= tol:
                        break
                nodes.append((one + x) / two)
        return nodes

    @classmethod
    def _compute_tables(cls, m: int) -> dict[str, Any]:
        """Compute all exact Decimal tables for ``m`` Gauss-Radau substeps."""
        with localcontext() as ctx:
            ctx.prec = cls._DECIMAL_PREC
            zero = Decimal(0)
            one = Decimal(1)

            h = cls._compute_radau_nodes(m)  # length m + 1, h[0] == 0

            # Lower-triangular divided-difference inverse matrix (m, m):
            # R_inv[n, k] = 1 / (h[n+1] - h[k]) for 0 <= k <= n, else 0.
            r_inv = [[zero for _ in range(m)] for _ in range(m)]
            for n in range(m):
                for k in range(n + 1):
                    r_inv[n][k] = one / (h[n + 1] - h[k])

            # Upper-triangular Newton-to-power conversion matrix C (m, m):
            # Phi_k(u) = u * prod_{j=1..k}(u - h[j]) = sum_{i=0..k} C[i][k] * u^{i+1}.
            c_mat = [[zero for _ in range(m)] for _ in range(m)]
            c_mat[0][0] = one
            for k in range(1, m):
                hk = h[k]
                for i in range(k + 1):
                    prev_up = c_mat[i - 1][k - 1] if i > 0 else zero
                    prev_same = c_mat[i][k - 1] if i <= k - 1 else zero
                    c_mat[i][k] = prev_up - hk * prev_same

            # B_UPDATE_MATRIX is C^T so row n gives the update weights for delta_g[n].
            b_update = [[c_mat[i][n] for i in range(m)] for n in range(m)]

            # G_UPDATE_MAT = D = C^{-1} (upper triangular, mapping g = D @ b).
            d_mat = [[zero for _ in range(m)] for _ in range(m)]
            for j in range(m):
                d_mat[j][j] = one
                for i in range(j - 1, -1, -1):
                    s = zero
                    for k in range(i + 1, j + 1):
                        s += c_mat[i][k] * d_mat[k][j]
                    d_mat[i][j] = -s

            # Extrapolation matrix BEZIER_MAT[i, j] = C(j + 1, i + 1) for i <= j.
            bezier = [
                [Decimal(comb(j + 1, i + 1)) if i <= j else zero for j in range(m)]
                for i in range(m)
            ]

            # Precomputed reciprocals avoid per-substep Double64 division in
            # dense Horner evaluation and final step updates.
            inv_pos_denoms = [[one / Decimal((k + 2) * (k + 3))] for k in range(m)]
            inv_vel_denoms = [[one / Decimal(k + 2)] for k in range(m)]

            # Precomputed node evaluation matrices for fixed Gauss-Radau nodes:
            # pos_eval_mat[n, k] = h_{n+1}^{k+3} / ((k+2)(k+3)),
            # vel_eval_mat[n, k] = h_{n+1}^{k+2} / (k+2).
            # Lets predictor-corrector sweeps replace nested Horner scans with a
            # single dot product against the polynomial coefficients b.
            pos_eval_mat = [
                [(h[n + 1] ** (k + 3)) / Decimal((k + 2) * (k + 3)) for k in range(m)]
                for n in range(m)
            ]
            vel_eval_mat = [
                [(h[n + 1] ** (k + 2)) / Decimal(k + 2) for k in range(m)]
                for n in range(m)
            ]

            return {
                "h": h,
                "h_sub": h[1:],
                "r_inv_mat": r_inv,
                "b_update_mat": b_update,
                "g_update_mat": d_mat,
                "bezier_mat": bezier,
                "inv_pos_denoms": inv_pos_denoms,
                "inv_vel_denoms": inv_vel_denoms,
                "pos_eval_mat": pos_eval_mat,
                "vel_eval_mat": vel_eval_mat,
            }

    @classmethod
    def _decimals_to_hi_lo(cls, values: Any) -> tuple[np.ndarray, np.ndarray]:
        """Convert nested ``Decimal`` values into ``(hi, lo)`` ``float64`` NumPy arrays."""
        def _split(obj):
            if isinstance(obj, (Decimal, int, float, str)):
                dec = obj if isinstance(obj, Decimal) else Decimal(str(obj))
                hi = float(dec)
                lo = float(dec - Decimal.from_float(hi))
                return hi, lo
            pairs = [_split(item) for item in obj]
            return [p[0] for p in pairs], [p[1] for p in pairs]

        with localcontext() as ctx:
            ctx.prec = cls._DECIMAL_PREC
            hi_nested, lo_nested = _split(values)
        return np.asarray(hi_nested, dtype=np.float64), np.asarray(lo_nested, dtype=np.float64)

    @classmethod
    @lru_cache(maxsize=None)
    def _cached_numpy_tables(cls, order: int) -> tuple[int, float, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Compute and cache host-side NumPy ``(hi, lo)`` constant tables (tracer-safe)."""
        order = cls.validate_order(order)
        m = (order - 1) // 2
        raw = cls._compute_tables(m)
        np_tables = {name: cls._decimals_to_hi_lo(val) for name, val in raw.items()}
        return m, float(factorial(m)), np_tables

    @classmethod
    def from_order(cls, order: int = 15, precision: PrecisionName = "f64") -> "GaussRadauTable":
        """Return Gauss-Radau constants for ``order`` and ``precision`` (safe inside JAX JIT)."""
        order = cls.validate_order(order)
        ops = PrecisionOps.from_name(precision)
        m, fact_m, np_tables = cls._cached_numpy_tables(order)

        def _materialize(pair: tuple[np.ndarray, np.ndarray]):
            return ops.from_hi_lo(*pair)

        return cls(
            order=order,
            m=m,
            precision=ops.name,
            factorial_m=fact_m,
            h=_materialize(np_tables["h"]),
            h_sub=_materialize(np_tables["h_sub"]),
            r_inv_mat=_materialize(np_tables["r_inv_mat"]),
            b_update_mat=_materialize(np_tables["b_update_mat"]),
            g_update_mat=_materialize(np_tables["g_update_mat"]),
            bezier_mat=_materialize(np_tables["bezier_mat"]),
            inv_pos_denoms=_materialize(np_tables["inv_pos_denoms"]),
            inv_vel_denoms=_materialize(np_tables["inv_vel_denoms"]),
            pos_eval_mat=_materialize(np_tables["pos_eval_mat"]),
            vel_eval_mat=_materialize(np_tables["vel_eval_mat"]),
        )
