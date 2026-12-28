import jax.numpy as jnp
import numpy as np
import pytest

from difforb.body import EphemerisBody, Site, SmallBody
from difforb.core import BCRS, HELIO_ICRS, State, Time
from difforb.dynamics import ForceModel, NewtonianGravity
from difforb.ephemeris import EphemerisGenerator
from difforb.ephemeris.compare import EphemerisComparison
from difforb.integrator import GaussRadauIntegrator


def test_ephemeris_comparison_standalone_and_validation(default_ephemeris):
    sun = EphemerisBody("sun", eph=default_ephemeris)
    earth = EphemerisBody("earth", eph=default_ephemeris)
    fm = ForceModel([NewtonianGravity([sun, earth])])
    integrator = GaussRadauIntegrator(order=15)

    t0 = Time.from_tdb_jd(2460100.5, 0.0).tdb()
    t_start = Time.from_tdb_jd(2460095.0, 0.0).tdb()
    t_end = Time.from_tdb_jd(2460120.0, 0.0).tdb()

    s_ref = State.from_array(
        t0, jnp.array([1.25, 0.35, 0.12, -0.0055, 0.0145, 0.0022], dtype=jnp.float64), HELIO_ICRS,
    ).to(BCRS, sun=sun)
    s_alt = State.from_array(
        t0, s_ref.array + jnp.array([1e-6, -1e-6, 5e-7, 0.0, 0.0, 0.0], dtype=jnp.float64), BCRS,
    )

    body_ref = SmallBody.create(s_ref).propagate(t_start, t_end, fm, integrator, grid=False)
    body_alt = SmallBody.create(s_alt).propagate(t_start, t_end, fm, integrator, grid=False)
    gen_ref = EphemerisGenerator(body_ref, sun=sun, earth=earth)
    gen_alt = EphemerisGenerator(body_alt, sun=sun, earth=earth)

    # Constructor validation
    with pytest.raises(ValueError):
        EphemerisComparison({})
    with pytest.raises(TypeError):
        EphemerisComparison({"ref": body_ref})  # type: ignore[dict-item]
    with pytest.raises(KeyError):
        EphemerisComparison({"ref": gen_ref}, reference="missing")

    # Non-scalar target rejected
    batched_state = State.from_array(
        Time.from_tdb_jd(jnp.array([2460100.5, 2460100.5]), jnp.zeros(2)).tdb(),
        jnp.stack([s_ref.array, s_alt.array]),
        BCRS,
    )
    gen_batched = EphemerisGenerator(SmallBody.create(batched_state), sun=sun, earth=earth)
    with pytest.raises(ValueError):
        EphemerisComparison({"batched": gen_batched})

    cmp_eph = EphemerisComparison({"ref": gen_ref, "alt": gen_alt}, reference="ref")
    assert cmp_eph.labels == ("ref", "alt")
    assert cmp_eph.reference is gen_ref
    assert cmp_eph["alt"] is gen_alt
    assert "EphemerisComparison" in repr(cmp_eph)

    # Scalar Time works across all 4 table methods
    t_scalar = Time.from_ut_jd(2460105.5, 0.0)
    site_327 = Site.from_code("327")
    df_opt = cmp_eph.optical_table(t_scalar, site_327)
    df_rad = cmp_eph.radar_table(t_scalar, rx="-14", tx_freq=8560e6)
    df_vec = cmp_eph.vector_table(t_scalar, "327")
    df_el = cmp_eph.elements_table(t_scalar)
    assert len(df_opt) == len(df_rad) == len(df_vec) == len(df_el) == 2
    assert float(df_opt.loc[df_opt["label"] == "ref", "delta_sky_arcsec"].iloc[0]) == 0.0
    assert float(df_opt.loc[df_opt["label"] == "alt", "delta_sky_arcsec"].iloc[0]) > 0.0

    # Empty Time works across all 4 table methods
    t_empty = Time.from_ut_jd(np.array([]), np.array([]))
    assert len(cmp_eph.optical_table(t_empty, "327")) == 0
    assert len(cmp_eph.radar_table(t_empty, rx="-14")) == 0
    assert len(cmp_eph.vector_table(t_empty, "327")) == 0
    assert len(cmp_eph.elements_table(t_empty)) == 0

    # Event methods accept EphemerisBody instances and validate spans / center types
    df_aps = cmp_eph.find_apsides(t_start, t_end, sun)
    assert list(df_aps.columns) == [
        "event_index", "event_type", "label",
        "t_tdb_jd", "t_iso", "delta_t_s", "distance_au", "delta_distance_km",
    ]
    df_ca = cmp_eph.find_close_approaches(t_start, t_end, earth, max_distance=2.0)
    assert list(df_ca.columns) == [
        "event_index", "label",
        "t_tdb_jd", "t_iso", "delta_t_s",
        "distance_au", "delta_distance_km",
        "relative_velocity_km_s", "delta_velocity_mm_s",
    ]
    with pytest.raises(ValueError):
        cmp_eph.find_close_approaches(t_end, t_start, earth)
    with pytest.raises(ValueError):
        cmp_eph.find_close_approaches(t_start, t_start, earth)
    with pytest.raises(TypeError):
        cmp_eph.find_apsides(t_start, t_end, 123)  # type: ignore[arg-type]
