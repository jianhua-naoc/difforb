import numpy as np

from difforb.astrometry.data import ObservationData, OpticalObservationData, RadarObservationData
from difforb.astrometry.debias import (
    AstrometricDebiasMap,
    CompositeDebiasPolicy,
    NoDebiasPolicy,
    ObservatoryDebiasPolicy,
    ObservatoryDebiasTable,
    _dcr_geometry,
)
from difforb.body.site import Site
from difforb.core.time.timescale import Time


def _make_optical_obs(utc_jd, ra, dec, rx_codes, catalogs, bands, note_codes=None):
    n = len(ra)
    t = Time.from_utc_jd(np.asarray(utc_jd, dtype=float), np.zeros(n, dtype=float))
    opt = OpticalObservationData(
        t=t,
        trk_ids=np.array([f"t{i}" for i in range(n)]),
        obs_type_ids=np.zeros(n, dtype=int),
        obs_mode_ids=np.zeros(n, dtype=int),
        values=np.stack([ra, dec], axis=-1),
        uncertainties=np.full((n, 2), 1e-6),
        correlations=np.zeros(n),
        time_uncertainties=np.full(n, np.nan),
        rx_codes=np.asarray(rx_codes),
        program_codes=np.array([""] * n),
        catalog_codes=np.asarray(catalogs),
        note_codes=np.array([""] * n if note_codes is None else note_codes),
        magnitudes=np.full(n, 18.0),
        band_codes=np.asarray(bands),
        sub_frames=np.array([""] * n),
        input_indices=np.arange(n, dtype=int),
    )
    rad = RadarObservationData(
        t=Time.from_utc_jd(np.empty(0), np.empty(0)),
        obs_type_ids=np.empty(0, dtype=int),
        obs_mode_ids=np.empty(0, dtype=int),
        values=np.empty(0),
        uncertainties=np.empty(0),
        rx_codes=np.empty(0, dtype=str),
        tx_codes=np.empty(0, dtype=str),
        tx_freq=np.empty(0),
        input_indices=np.empty(0, dtype=int),
    )
    return ObservationData("test", opt, rad)


def test_debias_map_uses_ring_ordered_healpix_pixels():
    n_side = 4
    bias_data = np.zeros((12 * n_side * n_side, 1, 4), dtype=float)
    expected_pixels = np.array([72, 58, 160, 11])
    for i, pixel_id in enumerate(expected_pixels, start=1):
        bias_data[pixel_id, 0] = (float(i), -float(i), 0.0, 0.0)

    debias_map = AstrometricDebiasMap(
        bias_data=bias_data,
        supported_codes=["UCAC4"],
        used_codes=["UCAC4"],
        n_side=n_side,
    )

    tt_jd = np.full(4, 2451545.0)
    ra = np.array([0.0, 1.0, 3.2, 6.0])
    dec = np.array([0.0, 0.3, -0.7, 1.1])
    query_codes = np.array(["UCAC4"] * 4)

    ra_bias, dec_bias = debias_map._get_bias_from_arrays(tt_jd, ra, dec, query_codes)

    expected_ra_arcsec = np.arange(1.0, 5.0) / np.cos(dec)
    expected_dec_arcsec = -np.arange(1.0, 5.0)
    np.testing.assert_allclose(ra_bias, np.deg2rad(expected_ra_arcsec / 3600.0))
    np.testing.assert_allclose(dec_bias, np.deg2rad(expected_dec_arcsec / 3600.0))


def test_observatory_debias_combines_dcr_and_piecewise_offsets():
    table = ObservatoryDebiasTable(
        dcr={"F51|w": 0.04, "C57|NONE": 0.05},
        offsets={
            "F51|Gaia2": [
                {"end": "2023-01-01", "val": [0.005, 0.01]},
                {"start": "2023-01-01", "val": [0.017, 0.034]},
            ],
            "C57|Gaia2": [{"val": [-0.01, -0.03]}],
        },
    )
    policy = ObservatoryDebiasPolicy.from_table(table)

    utc_jd = np.array([2460432.0, 2460432.0])  # ~2024.3 -> second segment
    ra = np.array([3.0, 3.0])
    dec = np.array([-0.4, 0.2])
    rx_codes = ["F51", "C57 # 0.001, 0.002, 0.003"]
    obs = _make_optical_obs(utc_jd, ra, dec, rx_codes, ["Gaia2", "Gaia2"], ["w", ""])

    bias = policy.bias(obs).optical_bias

    site_f51 = Site.from_code(["F51"])
    g_ra, g_dec = _dcr_geometry(
        utc_jd[:1],
        ra[:1],
        dec[:1],
        np.asarray(site_f51.ground_itrs.geodetic_lat, dtype=float),
        np.asarray(site_f51.ground_itrs.lon, dtype=float),
    )
    exp_ra_cosd = np.array([0.017 + 0.04 * g_ra[0], -0.01])
    exp_dec = np.array([0.034 + 0.04 * g_dec[0], -0.03])
    np.testing.assert_allclose(bias[:, 0], np.deg2rad((exp_ra_cosd / np.cos(dec)) / 3600.0))
    np.testing.assert_allclose(bias[:, 1], np.deg2rad(exp_dec / 3600.0))


def test_composite_debias_policy_adds_component_biases():
    t1 = ObservatoryDebiasTable(offsets={"T05|Gaia2": [{"val": [0.01, 0.03]}]})
    t2 = ObservatoryDebiasTable(offsets={"T05|Gaia2": [{"val": [0.005, -0.01]}]})
    p1 = ObservatoryDebiasPolicy.from_table(t1)
    p2 = ObservatoryDebiasPolicy.from_table(t2)
    combo = p1 + p2 + NoDebiasPolicy()

    assert isinstance(combo, CompositeDebiasPolicy)
    assert len(combo.policies) == 3

    obs = _make_optical_obs([2460432.0], [1.2], [0.3], ["T05"], ["Gaia2"], ["Ao"])
    np.testing.assert_allclose(
        combo.bias(obs).optical_bias,
        p1.bias(obs).optical_bias + p2.bias(obs).optical_bias,
    )


def test_observatory_debias_default_table_loads():
    policy = ObservatoryDebiasPolicy()
    obs = _make_optical_obs([2460432.0, 2460432.0], [2.5, 2.5], [-0.2, -0.2], ["F51", "T05"], ["Gaia2", "Gaia2"], ["w", "Ao"])
    bias = policy.bias(obs).optical_bias
    assert bias.shape == (2, 2)
    assert np.all(np.isfinite(bias))
    assert np.all(np.abs(bias[:, 1]) > 0.0)


def test_observatory_debias_time_bias():
    table = ObservatoryDebiasTable(
        time_bias={
            "I41|Gaia1": [
                {
                    "start": "2018-06-01",
                    "end": "2021-01-01",
                    "val": -15.85,
                }
            ],
        },
        time_bias_max_rate=10.0,
    )
    policy = ObservatoryDebiasPolicy.from_table(table)
    # 0-1: slow tracklet (~0.6"/min) matching I41|Gaia1 rule
    # 2: different catalog (Gaia2) excluded
    # 3: post-cutoff 2021-02 (JD 2459260) excluded
    # 4-5: fast tracklet (~20"/min) exceeding max_rate excluded
    dt_10m = 10.0 / 1440.0
    slow_step = np.deg2rad(6.0 / 3600.0)
    fast_step = np.deg2rad(200.0 / 3600.0)
    obs = _make_optical_obs(
        utc_jd=[2458650.0, 2458650.0 + dt_10m, 2458655.0, 2459260.0, 2458700.0, 2458700.0 + dt_10m],
        ra=[1.0, 1.0 + slow_step, 1.1, 1.2, 2.0, 2.0 + fast_step],
        dec=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        rx_codes=["I41"] * 6,
        catalogs=["Gaia1", "Gaia1", "Gaia2", "Gaia1", "Gaia1", "Gaia1"],
        bands=["r"] * 6,
    )
    expected = np.array([-15.85, -15.85, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(policy.bias(obs).optical_time_bias, expected)

    disabled = ObservatoryDebiasPolicy.from_table(table, enable_time_bias=False)
    assert disabled.bias(obs).optical_time_bias is None

    combo = policy + NoDebiasPolicy() + policy
    np.testing.assert_allclose(combo.bias(obs).optical_time_bias, 2.0 * expected)


def test_observatory_debias_vsh_drift():
    # Pure glide along -y (gy = -0.05"/10y) + z (gz = +0.04"/10y) at 2025.5 (tau = 1.0)
    table = ObservatoryDebiasTable(
        vsh={"T05|Gaia2": {"val": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.04, 0.0, 0.0, 0.0]}},
        vsh_t_ref=2015.5,
    )
    policy = ObservatoryDebiasPolicy.from_table(table)
    jd_2025_5 = 2451545.0 + 25.5 * 365.25
    obs = _make_optical_obs(
        utc_jd=[jd_2025_5, jd_2025_5],
        ra=[0.0, np.pi],
        dec=[0.0, 0.0],
        rx_codes=["T05", "T05"],
        catalogs=["Gaia2", "Gaia2"],
        bands=["Ao", "Ao"],
    )
    bias = policy.bias(obs).optical_bias
    expected = np.deg2rad(np.array([[-0.05, 0.04], [0.05, 0.04]]) / 3600.0)
    np.testing.assert_allclose(bias, expected, atol=1e-12)

    disabled = ObservatoryDebiasPolicy.from_table(table, enable_vsh=False)
    np.testing.assert_allclose(disabled.bias(obs).optical_bias, np.zeros((2, 2)))

    clamped = ObservatoryDebiasTable(
        vsh={
            "T05|Gaia2": {
                "bounds": [2016.0, 2020.5],
                "val": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.04, 0.0, 0.0, 0.0],
            }
        },
        vsh_t_ref=2015.5,
    )
    np.testing.assert_allclose(
        ObservatoryDebiasPolicy.from_table(clamped).bias(obs).optical_bias, 0.5 * expected, atol=1e-12
    )
