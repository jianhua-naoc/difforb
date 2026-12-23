from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import pytest

from difforb.core.constants import AU_KM_D64, C_D64, INV_C2_D64, INV_C_D64
from difforb.core.d64 import (
    Double64,
    d64_abs,
    d64_add,
    d64_div,
    d64_dot,
    d64_floor,
    d64_jacfwd,
    d64_matmul,
    d64_mul,
    d64_rsqrt,
    d64_sqrt,
    d64_sub,
    d64_sum,
)
from difforb.core.precision import (
    D64Ops,
    F64Ops,
    PrecisionOps,
)

jax.config.update("jax_enable_x64", True)


def _d64_to_decimal(x: Double64) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 70
        return Decimal.from_float(float(x.hi)) + Decimal.from_float(float(x.lo))


def _rel_err_decimal(actual: Double64, expected: Decimal) -> float:
    with localcontext() as ctx:
        ctx.prec = 70
        diff = abs(_d64_to_decimal(actual) - expected)
        if expected == 0:
            return float(diff)
        return float(diff / abs(expected))


def test_d64_jit_preserves_error_terms_under_xla():
    @jax.jit
    def cancel_sum(a, b):
        return d64_sub(d64_add(a, b), a)

    a = Double64.from_f64(1.0)
    b = Double64.from_f64(1.0e-25)
    res = cancel_sum(a, b)
    assert _rel_err_decimal(res, Decimal.from_float(1.0e-25)) < 1.0e-30


def test_d64_scalar_arithmetic_matches_60digit_decimal():
    with localcontext() as ctx:
        ctx.prec = 70
        da = Decimal("3.1415926535897932384626433832795028841971")
        db = Decimal("2.7182818284590452353602874713526624977572")

        a = Double64.from_decimal(da)
        b = Double64.from_decimal(db)

        @jax.jit
        def eval_all(x, y):
            return (
                d64_add(x, y),
                d64_sub(x, y),
                d64_mul(x, y),
                d64_div(x, y),
                d64_sqrt(x),
                d64_rsqrt(x),
                d64_abs(-x),
            )

        s, d, p, q, sq, rsq, ab = eval_all(a, b)

        assert _rel_err_decimal(s, da + db) < 5.0e-31
        assert _rel_err_decimal(d, da - db) < 5.0e-31
        assert _rel_err_decimal(p, da * db) < 5.0e-31
        assert _rel_err_decimal(q, da / db) < 5.0e-31
        assert _rel_err_decimal(sq, da.sqrt()) < 5.0e-31
        assert _rel_err_decimal(rsq, Decimal(1) / da.sqrt()) < 5.0e-31
        assert _rel_err_decimal(ab, da) < 5.0e-31


def test_d64_sqrt_zero_is_safe_and_differentiable():
    @jax.jit
    def f(x):
        return d64_sqrt(x)

    zero = Double64.from_f64(0.0)
    val, dval = jax.jvp(f, (zero,), (Double64.from_f64(1.0),))
    assert float(val.hi) == 0.0 and float(val.lo) == 0.0
    assert float(dval.hi) == 0.0 and float(dval.lo) == 0.0


def test_d64_dot_matmul_and_sum():
    with localcontext() as ctx:
        ctx.prec = 70
        a_dec = [Decimal("1.0"), Decimal("1e-22"), Decimal("-1.0"), Decimal("2e-22")]
        a_d64 = Double64.from_decimals(a_dec)
        total = jax.jit(d64_sum)(a_d64)
        # Scale of intermediate sum is 1.0, so absolute error is bounded by ~1e-31.
        assert abs(_d64_to_decimal(total) - Decimal("3e-22")) < Decimal("1e-31")

        mat_dec = [
            [Decimal("1.0"), Decimal("1e-20")],
            [Decimal("-1.0"), Decimal("2.0")],
        ]
        vec_dec = [Decimal("1.0"), Decimal("3.0")]
        mat_d64 = Double64.from_decimals(mat_dec)
        vec_d64 = Double64.from_decimals(vec_dec)
        out = jax.jit(d64_matmul)(mat_d64, vec_d64)
        assert _rel_err_decimal(out[0], Decimal("1.0") + Decimal("3e-20")) < 5.0e-31
        assert _rel_err_decimal(out[1], Decimal("5.0")) < 5.0e-31

        dot_val = jax.jit(d64_dot)(vec_d64, vec_d64)
        assert _rel_err_decimal(dot_val, Decimal("10.0")) < 5.0e-31


def test_d64_custom_jvp_and_dd_jacfwd_exact_to_dd_precision():
    with localcontext() as ctx:
        ctx.prec = 70
        r_dec = [
            Decimal("1.2345678901234567890123456789012"),
            Decimal("-0.5432109876543210987654321098765"),
            Decimal("0.3141592653589793238462643383279"),
        ]
        mu_dec = Decimal("2.9591220828411951e-4")
        r_d64 = Double64.from_decimals(r_dec)
        mu_d64 = Double64.from_decimal(mu_dec)

        @jax.jit
        def central_acc(pos):
            r2 = d64_dot(pos, pos)
            r_inv = d64_rsqrt(r2)
            r3_inv = d64_mul(r_inv, d64_mul(r_inv, r_inv))
            return d64_mul(d64_mul(-mu_d64, r3_inv), pos)

        jac, val = jax.jit(lambda x: d64_jacfwd(lambda p: (central_acc(p), central_acc(p)), x, has_aux=True))(r_d64)
        assert jac.shape == (3, 3)
        assert val.shape == (3,)

        # Exact analytical Jacobian of a(r) = -mu * r / |r|^3:
        # da_i/dr_j = -mu * (delta_ij / r^3 - 3 r_i r_j / r^5)
        r2_dec = sum(c * c for c in r_dec)
        r_dec_norm = r2_dec.sqrt()
        r3_dec = r2_dec * r_dec_norm
        r5_dec = r3_dec * r2_dec
        for i in range(3):
            for j in range(3):
                delta_ij = Decimal(1) if i == j else Decimal(0)
                expected = -mu_dec * (delta_ij / r3_dec - Decimal(3) * r_dec[i] * r_dec[j] / r5_dec)
                assert _rel_err_decimal(jac[i, j], expected) < 1.0e-30


def test_precision_ops_abc_and_kahan_contract():
    assert PrecisionOps.from_name("f64") is F64Ops
    assert PrecisionOps.from_name("d64") is D64Ops
    assert issubclass(F64Ops, PrecisionOps)
    assert issubclass(D64Ops, PrecisionOps)
    assert D64Ops.zero_compensation(Double64.from_f64(0.0)) is None

    for bad in ("float64", "F64", "double-double", "float32"):
        with pytest.raises(ValueError, match="Unknown precision"):
            PrecisionOps.from_name(bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must implement abstract methods"):
        class _IncompleteOps(PrecisionOps):
            pass


def test_d64_floor_and_1d_matmul():
    with localcontext() as ctx:
        ctx.prec = 70
        # Exact floor across negative low-part boundary.
        just_below_two = Double64(2.0, -1.0e-25)
        just_above_two = Double64(2.0, 1.0e-25)
        assert float(d64_floor(just_below_two)) == 1.0
        assert float(d64_floor(just_above_two)) == 2.0

        # 1D @ 2D matmul.
        w_d64 = Double64.from_decimals([Decimal("2.0"), Decimal("-3.0")])
        m_d64 = Double64.from_decimals(
            [
                [Decimal("1.0"), Decimal("1e-22"), Decimal("4.0")],
                [Decimal("-1.0"), Decimal("2.0"), Decimal("5.0")],
            ]
        )
        vm = jax.jit(d64_matmul)(w_d64, m_d64)
        assert _rel_err_decimal(vm[0], Decimal("5.0")) < 1.0e-30
        assert _rel_err_decimal(vm[1], Decimal("2e-22") - Decimal("6.0")) < 1.0e-30
        assert _rel_err_decimal(vm[2], Decimal("-7.0")) < 1.0e-30


def test_d64_iau_constants_and_ops_for_values():
    with localcontext() as ctx:
        ctx.prec = 70
        au_km = Decimal("149597870.7")
        c_au_day = Decimal("299792.458") * Decimal("86400") / au_km
        inv_c = Decimal(1) / c_au_day
        inv_c2 = inv_c * inv_c
        assert _rel_err_decimal(AU_KM_D64, au_km) < 1.0e-31
        assert _rel_err_decimal(C_D64, c_au_day) < 1.0e-31
        assert _rel_err_decimal(INV_C_D64, inv_c) < 1.0e-31
        assert _rel_err_decimal(INV_C2_D64, inv_c2) < 1.0e-31

    assert PrecisionOps.for_values(jnp.asarray(1.0, dtype=jnp.float64)) is F64Ops
    assert PrecisionOps.for_values(jnp.asarray(1.0, dtype=jnp.float64), Double64.from_f64(1.0)) is D64Ops


def test_d64_at_set_and_operators():
    arr = Double64.from_decimals([[Decimal("1.0"), Decimal("2.0")], [Decimal("3.0"), Decimal("4.0")]])
    val = Double64.from_decimal(Decimal("5.0") + Decimal("1e-24"))

    @jax.jit
    def _update(a, v):
        out = a.at[0].set(v)
        out = out.at[1, 0].set(7.5)
        return out

    res = _update(arr, val)
    with localcontext() as ctx:
        ctx.prec = 70
        expected_v = Decimal("5.0") + Decimal("1e-24")
        assert _rel_err_decimal(res[0, 0], expected_v) < 1.0e-31
        assert _rel_err_decimal(res[0, 1], expected_v) < 1.0e-31
        assert _rel_err_decimal(res[1, 0], Decimal("7.5")) < 1.0e-31
        assert _rel_err_decimal(res[1, 1], Decimal("4.0")) < 1.0e-31


def test_d64_from_f64_jvp_at_signed_zero_and_second_order():
    def _f(x):
        y = Double64.from_f64(x)
        return (y * y + y).to_f64()

    for x_val in (-2.0, -0.0, 0.0, 2.0):
        x = jnp.asarray(x_val, dtype=jnp.float64)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        val, dval = jax.jvp(_f, (x,), (one,))
        assert float(val) == pytest.approx(x_val * x_val + x_val, abs=1.0e-15)
        assert float(dval) == pytest.approx(2.0 * x_val + 1.0, abs=1.0e-15)

    # Nested forward-mode AD (e.g. radar Doppler Jacobian through Double64).
    d2 = jax.jit(jax.jacfwd(jax.jacfwd(_f)))(jnp.asarray(-0.0, dtype=jnp.float64))
    assert float(d2) == pytest.approx(2.0, abs=1.0e-15)
