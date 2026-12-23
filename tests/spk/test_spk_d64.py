from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from equinox import EquinoxRuntimeError

from difforb.body.ephbody import EphemerisBody, EphemerisBodyBatch
from difforb.core.constants import DAY_S, J2000
from difforb.core.d64 import Double64
from difforb.spk.spk import (
    Ephemeris,
    MergedSegment,
    compute_chebyshev_polynomial,
    compute_chebyshev_polynomial_with_derivatives,
    compute_position_single,
    compute_pv_single,
    compute_pva_single,
)

jax.config.update("jax_enable_x64", True)

J2000_JD = float(J2000)
DAY_SECONDS = float(DAY_S)
DE441_EXCERPT = Path(__file__).resolve().parents[1] / "data/spk/de441_2017_2025_excerpt.bsp"


def _d64_to_decimal(x: Double64) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 70
        return Decimal.from_float(float(x.hi)) + Decimal.from_float(float(x.lo))


def _chebyshev_decimal(scale: Decimal, coeffs_high_to_low: list[list[float]]) -> tuple[list[Decimal], list[Decimal], list[Decimal]]:
    """Evaluate a Chebyshev polynomial and its first two scale derivatives in 70-digit Decimal."""
    with localcontext() as ctx:
        ctx.prec = 70
        n_comp = len(coeffs_high_to_low[0])
        bk1 = [Decimal(0)] * n_comp
        bk2 = [Decimal(0)] * n_comp
        dbk1 = [Decimal(0)] * n_comp
        dbk2 = [Decimal(0)] * n_comp
        d2bk1 = [Decimal(0)] * n_comp
        d2bk2 = [Decimal(0)] * n_comp
        two_s = Decimal(2) * scale
        for row in coeffs_high_to_low[:-1]:
            new_bk = [Decimal.from_float(float(row[j])) + two_s * bk1[j] - bk2[j] for j in range(n_comp)]
            new_dbk = [Decimal(2) * bk1[j] + two_s * dbk1[j] - dbk2[j] for j in range(n_comp)]
            new_d2bk = [Decimal(4) * dbk1[j] + two_s * d2bk1[j] - d2bk2[j] for j in range(n_comp)]
            bk2, bk1 = bk1, new_bk
            dbk2, dbk1 = dbk1, new_dbk
            d2bk2, d2bk1 = d2bk1, new_d2bk
        last = coeffs_high_to_low[-1]
        val = [Decimal.from_float(float(last[j])) + scale * bk1[j] - bk2[j] for j in range(n_comp)]
        first = [bk1[j] + scale * dbk1[j] - dbk2[j] for j in range(n_comp)]
        second = [Decimal(2) * dbk1[j] + scale * d2bk1[j] - d2bk2[j] for j in range(n_comp)]
        return val, first, second


def test_d64_chebyshev_matches_70digit_decimal():
    coeffs_py = [
        [1.234567890123456e-3, -9.876543210987654e-4, 4.567890123456789e-4],
        [-2.345678901234567e-1, 3.456789012345678e-1, -1.111111111111111e-1],
        [1.5e4, -2.75e4, 8.125e3],
        [-3.25e6, 4.125e6, -1.75e6],
        [1.495978707e8, -7.23456789e7, 3.14159265e7],
    ]
    coeffs = jnp.asarray(coeffs_py, dtype=jnp.float64)
    with localcontext() as ctx:
        ctx.prec = 70
        scale_dec = Decimal("0.31415926535897932384626433832795")
        scale_d64 = Double64.from_decimal(scale_dec)

        val_only = jax.jit(compute_chebyshev_polynomial)(scale_d64, coeffs)
        val, first, second = jax.jit(compute_chebyshev_polynomial_with_derivatives)(scale_d64, coeffs)
        ref_val, ref_first, ref_second = _chebyshev_decimal(scale_dec, coeffs_py)

        for j in range(3):
            assert float(abs(_d64_to_decimal(val_only[j]) - ref_val[j]) / abs(ref_val[j])) < 1.0e-30
            assert float(abs(_d64_to_decimal(val[j]) - ref_val[j]) / abs(ref_val[j])) < 1.0e-30
            assert float(abs(_d64_to_decimal(first[j]) - ref_first[j]) / abs(ref_first[j])) < 1.0e-30
            assert float(abs(_d64_to_decimal(second[j]) - ref_second[j]) / abs(ref_second[j])) < 1.0e-30


@pytest.mark.parametrize(("offset", "scale"), [(0.0, -1.0), (1.0, -1.0), (2.0, 1.0)])
def test_d64_spk_derivatives_at_chunk_boundary(offset, scale):
    cheb = jnp.asarray(
        [
            [3.0, 0.0, 0.0],
            [2.0, 5.0, 0.0],
            [10.0, -4.0, 7.0],
        ],
        dtype=jnp.float64,
    )
    coeffs = jnp.repeat(cheb[jnp.newaxis, ..., jnp.newaxis], 2, axis=-1)
    seg_starts = jnp.asarray([0.0], dtype=jnp.float64)
    chunk_nums = jnp.asarray([2])
    chunk_lengths = jnp.asarray([DAY_SECONDS], dtype=jnp.float64)
    jd1_d64 = Double64.from_f64(J2000_JD)
    jd2_d64 = Double64.from_f64(offset)

    expected_vel = jnp.asarray([(2.0 + 12.0 * scale) * 2.0, 10.0, 0.0])
    expected_acc = jnp.asarray([48.0, 0.0, 0.0])

    pv_pos, pv_vel = compute_pv_single(seg_starts, chunk_nums, chunk_lengths, coeffs, jd1_d64, jd2_d64)
    pva_pos, pva_vel, pva_acc = compute_pva_single(seg_starts, chunk_nums, chunk_lengths, coeffs, jd1_d64, jd2_d64)
    assert isinstance(pva_pos, Double64)
    assert isinstance(pva_vel, Double64)
    assert isinstance(pva_acc, Double64)
    assert float(jnp.max(jnp.abs(pv_pos.to_f64() - pva_pos.to_f64()))) == 0.0
    assert float(jnp.max(jnp.abs(pv_vel.to_f64() - expected_vel))) == 0.0
    assert float(jnp.max(jnp.abs(pva_vel.to_f64() - expected_vel))) == 0.0
    assert float(jnp.max(jnp.abs(pva_acc.to_f64() - expected_acc))) == 0.0

    # Verify nested JVP in DD matches analytic derivatives at the chunk endpoints.
    def pos_fn(t2):
        return compute_position_single(seg_starts, chunk_nums, chunk_lengths, coeffs, jd1_d64, t2)

    one_d64 = Double64.from_f64(1.0)
    val, d1 = jax.jvp(pos_fn, (jd2_d64,), (one_d64,))
    (_, _), (_, d2) = jax.jvp(lambda t2: jax.jvp(pos_fn, (t2,), (one_d64,)), (jd2_d64,), (one_d64,))
    assert float(jnp.max(jnp.abs(val.to_f64() - pva_pos.to_f64()))) == 0.0
    assert float(jnp.max(jnp.abs(d1.to_f64() - expected_vel))) == 0.0
    assert float(jnp.max(jnp.abs(d2.to_f64() - expected_acc))) == 0.0


def test_d64_spk_preserves_fractional_precision_far_from_j2000():
    # 1000 years (365000 days) from J2000 with a tiny fractional-day offset 1e-22.
    cheb = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    coeffs = cheb[jnp.newaxis, ..., jnp.newaxis]
    n_days = 365000
    chunk_lengths = jnp.asarray([DAY_SECONDS], dtype=jnp.float64)
    # Use a single chunk starting at n_days * DAY_SECONDS so chunk_idx == 0 and dt_seg1 == 0,
    # and also test multi-chunk offset where dt_seg1 = n_days * DAY_SECONDS and chunk_idx = n_days.
    coeffs_multi = jnp.repeat(coeffs, 2, axis=-1)
    # Place segment start 1 chunk before the queried day to exercise large dt_seg1 - chunk_offset.
    seg_start = (n_days - 1) * DAY_SECONDS
    jd1_d64 = Double64.from_f64(J2000_JD + n_days)
    eps = Double64.from_f64(1.0e-22)
    pos0 = compute_position_single(
        jnp.asarray([seg_start]), jnp.asarray([2]), chunk_lengths, coeffs_multi, jd1_d64, Double64.from_f64(0.0)
    )
    pos1 = compute_position_single(
        jnp.asarray([seg_start]), jnp.asarray([2]), chunk_lengths, coeffs_multi, jd1_d64, eps
    )
    # For T1(2*dt/DAY_S - 1), delta x = 2 * eps.
    with localcontext() as ctx:
        ctx.prec = 70
        dx = _d64_to_decimal(pos1[0]) - _d64_to_decimal(pos0[0])
        expected_dx = Decimal("2") * Decimal.from_float(1.0e-22)
        assert float(abs(dx - expected_dx) / expected_dx) < 1.0e-8


def test_d64_merged_segment_coverage_check():
    cheb = jnp.asarray([[3.0, 0.0, 0.0], [2.0, 5.0, 0.0], [10.0, -4.0, 7.0]], dtype=jnp.float64)
    segment = MergedSegment(
        types=jnp.asarray([2]),
        center_ids=jnp.asarray([0]),
        target_ids=jnp.asarray([10]),
        seg_starts_sec=jnp.asarray([0.0], dtype=jnp.float64),
        seg_ends_sec=jnp.asarray([DAY_SECONDS], dtype=jnp.float64),
        component_nums=jnp.asarray([3]),
        chunk_nums=jnp.asarray([1]),
        chunk_lengths_sec=jnp.asarray([DAY_SECONDS], dtype=jnp.float64),
        coefficients=cheb[jnp.newaxis, ..., jnp.newaxis],
    )
    pos = segment.pos(Double64.from_f64(J2000_JD), Double64.from_f64(0.25))
    assert isinstance(pos, Double64)
    assert pos.shape == (3,)

    with pytest.raises(EquinoxRuntimeError, match="outside the loaded SPK coverage"):
        segment.pos(Double64.from_f64(J2000_JD), Double64.from_f64(-1.0e-20))


def test_d64_ephemeris_body_and_batch_on_de441():
    if not DE441_EXCERPT.exists():
        pytest.skip("local DE441 SPK excerpt is not installed")

    eph = Ephemeris(str(DE441_EXCERPT))
    bodies = [EphemerisBody(name, eph=eph) for name in ("sun", "earth", "moon", "jupiter barycenter")]
    batch = EphemerisBodyBatch(bodies)

    jd1_f64 = jnp.asarray(2459000.0, dtype=jnp.float64)
    jd2_f64 = jnp.asarray(0.123456789012345, dtype=jnp.float64)
    jd1_d64 = Double64.from_f64(jd1_f64)
    jd2_d64 = Double64.from_decimal("0.1234567890123456789012345678901")

    batch_pos = batch.evaluate(jd1_d64, jd2_d64, derivatives=False)
    batch_pva = batch.evaluate(jd1_d64, jd2_d64, derivatives=True)
    assert isinstance(batch_pos, Double64)
    assert batch_pos.shape == (4, 3)

    for i, body in enumerate(bodies):
        p = body._bcrs_pos_jd(jd1_d64, jd2_d64)
        pv_p, pv_v = body._bcrs_pv_jd(jd1_d64, jd2_d64)
        pva_p, pva_v, pva_a = body._bcrs_pva_jd(jd1_d64, jd2_d64)
        # Single body and batched evaluation must match to DD machine precision.
        for j in range(3):
            assert abs(_d64_to_decimal(batch_pos[i, j]) - _d64_to_decimal(p[j])) < Decimal("1e-31")
            assert abs(_d64_to_decimal(batch_pva[0][i, j]) - _d64_to_decimal(pva_p[j])) < Decimal("1e-31")
            assert abs(_d64_to_decimal(batch_pva[1][i, j]) - _d64_to_decimal(pva_v[j])) < Decimal("1e-31")
            assert abs(_d64_to_decimal(batch_pva[2][i, j]) - _d64_to_decimal(pva_a[j])) < Decimal("1e-31")
            assert abs(_d64_to_decimal(pv_p[j]) - _d64_to_decimal(p[j])) < Decimal("1e-31")
            assert abs(_d64_to_decimal(pv_v[j]) - _d64_to_decimal(pva_v[j])) < Decimal("1e-31")

        # DD evaluation must agree closely with float64 evaluation (within ~1e-15).
        p_f64 = body._bcrs_pos_jd(jd1_f64, jd2_f64)
        assert float(jnp.max(jnp.abs(p.to_f64() - p_f64))) < 1.0e-14
