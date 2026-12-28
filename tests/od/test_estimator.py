import jax
import jax.numpy as jnp
import numpy as np

from difforb.astrometry.data import ObservationData, ObservationTable, OpticalObservationData
from difforb.astrometry.debias import NoDebiasPolicy
from difforb.astrometry.weight import ADESWeightPolicy, InteractiveWeightPolicy
from difforb.core.state.frame import BCRS, HELIO_ICRS
from difforb.core.state.state import State
from difforb.core.time.timescale import Time
from difforb.dynamics.force_model import EmpiricalYarkovskyEffect, ForceModel
from difforb.od import (
    CarpinoOutlierPolicy,
    GaussianPrior,
    LevenbergMarquardt,
    OrbitComparison,
    OrbitEstimator,
)
from tests.od.test_lm_and_iod import _generate_synthetic_campaign


def test_planetary_radar_end_to_end_workflows(default_ephemeris):
    data, _, true_state, fm, integrator, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=True,
    )

    perturbed_orbit = State.from_array(
        true_state.tdb,
        true_state.array + jnp.array([1e-4, -1e-4, 5e-5, 1e-6, -1e-6, 5e-7]),
        BCRS,
    )

    wp = InteractiveWeightPolicy(ADESWeightPolicy())
    est = OrbitEstimator(
        force_model=fm,
        integrator=integrator,
        weight_policy=wp,
        debias_policy=NoDebiasPolicy(),
        outlier_policy=CarpinoOutlierPolicy(max_iters=5),
        sun=sun,
        earth=earth,
    )

    # 1. Optical-only fit on full bundle via OutlierPolicy.force_outlier: radar still gets O-C & Carpino chi2!
    radar_ids = data.radar.indices
    fit_opt = est.replace(outlier_policy=est.outlier_policy.force_outlier(radar_ids)).fit(data, perturbed_orbit)
    assert fit_opt.converged
    assert isinstance(fit_opt.residuals, ObservationTable)
    radar_res = fit_opt.residuals.select(kind="radar")
    assert len(radar_res) == 2
    assert set(radar_res.statuses) == {"force_outlier"}
    assert set(fit_opt.residuals.force_outliers.indices.tolist()) == set(radar_ids.tolist())
    assert fit_opt.force_outliers == frozenset(radar_ids.tolist())
    assert fit_opt.force_inliers == frozenset()
    assert np.all(np.isfinite(radar_res.to_dataframe()["chi2"].to_numpy()))

    # 2. InteractiveWeightPolicy is immutable: derived overrides never alter wp or fit_opt!
    wp_modified = wp.with_manual_radar(int(radar_ids[0]), unc=999.0)
    assert float(wp_modified.weights(data).radar_uncertainties[0]) == 999.0
    assert float(fit_opt.estimator.weight_policy.weights(data).radar_uncertainties[0]) == 1.0

    # 3. Full optical+radar fit with immutable CarpinoOutlierPolicy protecting radar
    op_clean = est.outlier_policy.force_inlier(radar_ids)
    est_clean = est.replace(
        weight_policy=ADESWeightPolicy(),
        outlier_policy=op_clean,
    )
    fit_all = est_clean.fit(data, fit_opt.orbit)
    assert fit_all.converged
    assert 3 in set(fit_all.residuals.auto_outliers.indices.tolist())  # 30" blunder auto-rejected
    assert set(fit_all.residuals.force_inliers.indices.tolist()) == set(radar_ids.tolist())
    assert len(fit_all.residuals.auto_inliers) == 9
    assert len(fit_all.residuals.force_inliers) == 2
    assert len(fit_all.residuals.inliers) == 11
    assert len(fit_all.residuals.auto_outliers) == 1
    assert len(fit_all.residuals.force_outliers) == 0
    assert len(fit_all.residuals.outliers) == 1
    assert len(fit_all.residuals.invalid) == 0
    assert len(fit_all.residuals.select(chi2_min=10.0)) == 1
    assert len(fit_all.residuals.drop(status="auto_outlier")) == 11
    assert "index" in fit_all.residuals.to_dataframe(sort_by="index").columns
    assert "OrbitFit" in fit_all.report()
    assert str(fit_all) == fit_all.report()

    obs_df = fit_all.residuals.group_by("observatory")
    assert len(obs_df) >= 3
    assert "observatory" in obs_df.columns
    assert "num_observations" in obs_df.columns
    assert "num_force_inliers" in obs_df.columns
    assert "rms_delay_us" in obs_df.columns and "rms_doppler_hz" in obs_df.columns
    w74_tracks = fit_all.residuals.select(observatory="W74").group_by("tracklet")
    assert len(w74_tracks) == 5
    status_df = fit_all.residuals.group_by("status")
    assert set(status_df["status"]) == {"auto_inlier", "force_inlier", "auto_outlier"}

    metrics = fit_all.residuals.summary_metrics()
    assert metrics["num_observations"] == 12
    assert metrics["num_inliers"] == 11
    assert metrics["num_force_inliers"] == 2
    assert metrics["num_auto_outliers"] == 1
    assert metrics["num_force_outliers"] == 0

    # 4. Out-of-sample evaluation of radar subset using fit_opt
    radar_only = data.select(kind="radar")
    eval_table = fit_opt.evaluate(radar_only)
    assert len(eval_table) == 2
    assert np.all(np.isfinite(eval_table.to_dataframe()["chi2"].to_numpy()))

    # 5. Non-grav A2 + GaussianPrior + HELIO_ICRS via est_clean.replace(...)
    fm_a2 = ForceModel([*fm.forces, EmpiricalYarkovskyEffect(sun=sun, A2=0.0)])
    a2_name = fm_a2.get_all_estimated_param_names()[0]
    est_a2 = est_clean.replace(
        force_model=fm_a2,
        orbit_representation=HELIO_ICRS,
        prior=GaussianPrior(parameters={a2_name: (0.0, 5e-14)}),
    )
    fit_a2 = est_a2.fit(data, fit_all.orbit)
    assert fit_a2.converged
    assert fit_a2.orbit.frame == HELIO_ICRS
    assert a2_name in fit_a2.parameters
    assert abs(fit_a2.parameters[a2_name]) < 1e-13

    # 6. OrbitComparison: report, DataFrame, evaluate, residuals, and EphemerisGenerator-aligned comparison tables
    cmp = OrbitComparison({"opt_only": fit_opt, "opt+radar": fit_all, "+A2": fit_a2})
    assert len(cmp) == 3
    assert "OrbitComparison" in cmp.report()
    df_cmp = cmp.to_dataframe()
    assert list(df_cmp["label"]) == ["opt_only", "opt+radar", "+A2"]
    assert "num_observations" in df_cmp.columns
    assert "num_force_inliers" in df_cmp.columns
    assert "num_force_outliers" in df_cmp.columns
    assert "num_auto_outliers" in df_cmp.columns

    # In-sample & out-of-sample residuals and summary evaluate()
    df_res = cmp.residuals()
    assert "index" in df_res.columns
    assert len(df_res) == len(data)
    df_eval = cmp.evaluate(data)
    assert list(df_eval["label"]) == ["opt_only", "opt+radar", "+A2"]
    assert set(["normalized_rms", "optical_rms_arcsec", "delay_rms_us", "doppler_rms_hz", "max_chi2"]).issubset(df_eval.columns)
    assert "num_force_outliers" not in df_eval.columns
    assert np.all(np.isfinite(df_eval["max_chi2"].to_numpy()))
    df_res_ext = cmp.residuals(data)
    assert len(df_res_ext) == len(data)
    assert df_res_ext.loc[df_res_ext["index"] == 0, "status[opt_only]"].iloc[0] == "auto_inlier"

    t_pred = Time.from_ut_jd(np.array([2460105.5, 2460106.5]), np.zeros(2))
    t_ev_start = Time.from_tdb_jd(2460100.5, 0.0).tdb()
    t_ev_end = Time.from_tdb_jd(2460600.5, 0.0).tdb()
    cmp_eph = cmp.ephemeris_generator(
        Time.from_tdb_jd(2460098.0, 0.0).tdb(),
        Time.from_tdb_jd(2460603.0, 0.0).tdb(),
    )
    assert len(cmp_eph) == 3 and cmp_eph.reference_label == cmp.reference_label
    assert cmp_eph["opt_only"].target.shape == ()

    df_opt = cmp_eph.optical_table(t_pred, "327")
    assert len(df_opt) == 6
    assert list(df_opt.columns) == [
        "t_iso", "label",
        "ra_deg", "delta_ra_arcsec", "dec_deg", "delta_dec_arcsec", "delta_sky_arcsec",
        "azimuth_deg", "elevation_deg", "delta_pointing_arcsec",
        "range_au", "delta_range_km",
    ]
    assert np.all(np.isfinite(df_opt[["ra_deg", "dec_deg", "azimuth_deg", "elevation_deg", "delta_pointing_arcsec", "range_au", "delta_range_km"]].to_numpy()))
    ref_opt = df_opt[df_opt["label"] == cmp_eph.reference_label]
    assert np.all(ref_opt[["delta_ra_arcsec", "delta_dec_arcsec", "delta_sky_arcsec", "delta_pointing_arcsec", "delta_range_km"]].to_numpy() == 0.0)
    non_ref_opt = df_opt[df_opt["label"] != cmp_eph.reference_label]
    np.testing.assert_allclose(
        non_ref_opt["delta_sky_arcsec"].to_numpy(),
        np.hypot(non_ref_opt["delta_ra_arcsec"].to_numpy(), non_ref_opt["delta_dec_arcsec"].to_numpy()),
        rtol=1e-4,
        atol=1e-8,
    )
    df_opt_app = cmp_eph.optical_table(t_pred, "327", False, reduction="apparent")
    assert len(df_opt_app) == 6
    assert not np.allclose(df_opt_app["ra_deg"].to_numpy(), df_opt["ra_deg"].to_numpy())
    from difforb.body import Site
    df_opt_geo = cmp_eph.optical_table(t_pred, Site.from_code("500"))
    assert len(df_opt_geo) == 6
    assert not np.allclose(df_opt_geo["ra_deg"].to_numpy(), df_opt["ra_deg"].to_numpy())
    df_opt_empty = cmp_eph.optical_table(Time.from_ut_jd(np.array([]), np.array([])), "500")
    assert len(df_opt_empty) == 0 and list(df_opt_empty.columns) == list(df_opt.columns)

    df_rad = cmp_eph.radar_table(t_pred, rx="253", tx_freq=8560e6)
    assert len(df_rad) == 6
    assert list(df_rad.columns) == [
        "t_iso", "label",
        "delay_us", "delta_delay_us", "doppler_hz", "delta_doppler_hz",
        "tx_azimuth_deg", "tx_elevation_deg", "delta_tx_pointing_arcsec",
        "rx_azimuth_deg", "rx_elevation_deg", "delta_rx_pointing_arcsec",
    ]
    assert np.all(np.isfinite(df_rad[["delay_us", "doppler_hz", "tx_azimuth_deg", "tx_elevation_deg", "rx_azimuth_deg", "rx_elevation_deg"]].to_numpy()))
    ref_rad = df_rad[df_rad["label"] == cmp_eph.reference_label]
    assert np.all(ref_rad[["delta_delay_us", "delta_doppler_hz", "delta_tx_pointing_arcsec", "delta_rx_pointing_arcsec"]].to_numpy() == 0.0)
    df_rad_tx = cmp_eph.radar_table(t_pred, rx="253", tx_freq=8560e6, epoch_at="transmit")
    assert len(df_rad_tx) == 6
    assert not np.allclose(df_rad_tx["delay_us"].to_numpy(), df_rad["delay_us"].to_numpy())
    df_rad_bi = cmp_eph.radar_table(t_pred, rx="253", tx="-14", tx_freq=8560e6)
    assert len(df_rad_bi) == 6
    assert not np.allclose(df_rad_bi["tx_azimuth_deg"].to_numpy(), df_rad_bi["rx_azimuth_deg"].to_numpy())

    df_vec = cmp_eph.vector_table(t_pred, "327")
    assert len(df_vec) == 6
    assert list(df_vec.columns) == [
        "t_iso", "label",
        "x_au", "y_au", "z_au", "vx_au_d", "vy_au_d", "vz_au_d",
        "range_au", "delta_range_km", "delta_r_km", "delta_v_mm_s",
    ]
    assert np.all(df_vec[df_vec["label"] == cmp_eph.reference_label][["delta_range_km", "delta_r_km", "delta_v_mm_s"]].to_numpy() == 0.0)
    df_vec_geo = cmp_eph.vector_table(t_pred, "327", reduction="geometric")
    df_vec_app = cmp_eph.vector_table(t_pred, "327", reduction="apparent")
    assert not np.allclose(df_vec_geo["x_au"].to_numpy(), df_vec["x_au"].to_numpy())
    assert not np.allclose(df_vec_app["x_au"].to_numpy(), df_vec["x_au"].to_numpy())

    df_el = cmp_eph.elements_table(t_pred.tdb())
    assert len(df_el) == 6
    assert list(df_el.columns) == [
        "t_iso", "label",
        "p_au", "delta_p_km", "e", "delta_e",
        "inc_deg", "delta_inc_arcsec",
        "node_deg", "delta_node_arcsec",
        "peri_deg", "delta_peri_arcsec",
        "m_deg", "delta_m_arcsec",
    ]
    assert np.all(df_el[df_el["label"] == cmp_eph.reference_label][["delta_p_km", "delta_e", "delta_inc_arcsec", "delta_node_arcsec", "delta_peri_arcsec", "delta_m_arcsec"]].to_numpy() == 0.0)

    # OrbitFit.state() supports scalar/batched epochs and target frames
    st_scalar = fit_all.state(t_pred[0], frame=HELIO_ICRS)
    assert st_scalar.shape == () and st_scalar.frame == HELIO_ICRS
    st_batch = fit_all.state(t_pred, frame=BCRS)
    assert st_batch.shape == (2,) and st_batch.frame == BCRS

    # Event comparison methods on a 500-day span guaranteeing real periapsis & Earth close-approach rows
    df_aps = cmp_eph.find_apsides(t_ev_start, t_ev_end, "sun", max_events=4)
    assert len(df_aps) >= 3
    assert list(df_aps.columns) == [
        "event_index", "event_type", "label",
        "t_tdb_jd", "t_iso", "delta_t_s", "distance_au", "delta_distance_km",
    ]
    ref_aps = df_aps[df_aps["label"] == cmp_eph.reference_label]
    assert np.all(ref_aps[["delta_t_s", "delta_distance_km"]].to_numpy() == 0.0)
    assert np.all(np.isfinite(df_aps[["delta_t_s", "delta_distance_km"]].to_numpy()))

    df_ca = cmp_eph.find_close_approaches(t_ev_start, t_ev_end, "earth", max_distance=1.5, max_events=4)
    assert len(df_ca) >= 3
    assert list(df_ca.columns) == [
        "event_index", "label",
        "t_tdb_jd", "t_iso", "delta_t_s",
        "distance_au", "delta_distance_km",
        "relative_velocity_km_s", "delta_velocity_mm_s",
    ]
    ref_ca = df_ca[df_ca["label"] == cmp_eph.reference_label]
    assert np.all(ref_ca[["delta_t_s", "delta_distance_km", "delta_velocity_mm_s"]].to_numpy() == 0.0)
    assert np.all(np.isfinite(df_ca[["delta_t_s", "delta_distance_km", "delta_velocity_mm_s"]].to_numpy()))

    # Validation error paths on OrbitComparison and EphemerisComparison
    import pytest as _pytest
    with _pytest.raises(ValueError):
        cmp.ephemeris_generator(t_ev_end, t_ev_start)
    with _pytest.raises(ValueError):
        cmp.ephemeris_generator(t_ev_start, t_ev_start)
    with _pytest.raises(TypeError):
        cmp_eph.optical_table(t_pred.tdb(), "327")
    with _pytest.raises(ValueError):
        cmp_eph.optical_table(t_pred, "327", reduction="invalid")
    with _pytest.raises(ValueError):
        cmp_eph.radar_table(t_pred, rx="253", epoch_at="bounce")
    with _pytest.raises(ValueError):
        cmp_eph.find_apsides(t_ev_end, t_ev_start, "sun")

    # 7. Posterior (whitened=True AND whitened=False) is pure-JAX differentiable and unpacks 3D batches cleanly
    post = fit_a2.posterior(whitened=True)
    logp0 = post.log_prob(post.z0)
    grad0 = jax.grad(post.log_prob)(post.z0)
    assert np.isfinite(float(logp0))
    assert np.all(np.isfinite(np.asarray(grad0)))
    # At MAP, gradient of whitened log-posterior should be near zero
    assert float(jnp.linalg.norm(grad0)) < 1e-2

    post_raw = fit_a2.posterior(whitened=False)
    np.testing.assert_allclose(np.asarray(post_raw.z0), np.asarray(fit_a2.solution.parameters))
    assert np.isfinite(float(post_raw.log_prob(post_raw.z0)))

    # 3D multi-chain (2 chains, 3 samples, P) unpack
    z_chains = jnp.broadcast_to(post.z0, (2, 3, post.z0.shape[0]))
    bodies, fms = post.unpack(z_chains)
    assert bodies.shape == (2, 3)
    unpacked_a2 = jax.vmap(jax.vmap(lambda m: m.get_all_estimated_params()))(fms)
    assert unpacked_a2.shape == (2, 3, 1)

    # 8. fit.prior() builds a valid GaussianPrior over orbital subset & Mapping protocol on OrbitComparison
    orbit_prior = fit_a2.prior(names=("x", "y", "z", "vx", "vy", "vz"))
    assert orbit_prior.mean.shape == (6,)
    assert "opt_only" in cmp and list(cmp.keys()) == ["opt_only", "opt+radar", "+A2"]

    # 9. Review edge-case regressions:
    # - status=[] selects 0 and drops 0
    assert len(fit_all.residuals.select(status=[])) == 0
    assert len(fit_all.residuals.drop(status=[])) == len(fit_all.residuals)
    # - filtered ResidualTable has view-scoped arrays (no split-brain) and aligned indices/statuses
    sub_w74 = fit_all.residuals.select(observatory="W74")
    assert sub_w74.residuals.shape[0] == len(sub_w74) == 5
    assert sub_w74.chi2.shape == (5,)
    assert len(sub_w74.statuses) == len(sub_w74.indices) == 5
    df_all = fit_all.residuals.to_dataframe(sort_by="index")
    assert list(fit_all.residuals.statuses) == list(df_all["status"])
    # - InteractiveWeightPolicy accepts np.int64 scalar & never truncates "MANUAL" source label
    wp2 = InteractiveWeightPolicy(ADESWeightPolicy()).with_manual_radar(data.radar.indices[0], unc=2.5)
    wr2 = wp2.weights(data)
    assert wr2.radar_sources[0] == "MANUAL"
    # - fit.refit() preserves warm start and applies outlier_policy override cleanly
    fit_refit = fit_all.refit(
        outlier_policy=fit_all.estimator.outlier_policy.force_outlier([0]),
        epoch="weighted_mean",
    )
    assert fit_refit.converged
    assert 0 in fit_refit.force_outliers
    assert set(fit_refit.residuals.select(0).statuses) == {"force_outlier"}
    # - invalid observations report NaN sigmas/whitened residuals in ResidualTable.to_dataframe()
    bad_unc = data.optical.uncertainties.copy()
    bad_unc[0] = np.nan
    bad_opt = OpticalObservationData(
        t=data.optical.t,
        trk_ids=data.optical.trk_ids,
        obs_mode_ids=data.optical.obs_mode_ids,
        values=data.optical.values,
        uncertainties=bad_unc,
        correlations=data.optical.correlations,
        time_uncertainties=data.optical.time_uncertainties,
        rx_codes=data.optical.rx_codes,
        program_codes=data.optical.program_codes,
        catalog_codes=data.optical.catalog_codes,
        note_codes=data.optical.note_codes,
        magnitudes=data.optical.magnitudes,
        band_codes=data.optical.band_codes,
        sub_frames=data.optical.sub_frames,
        indices=data.optical.indices,
    )
    bad_data = ObservationData(data.name, bad_opt, data.radar)
    fit_inv = est_clean.replace(outlier_policy=est_clean.outlier_policy.force_inlier([0])).fit(bad_data, fit_all.orbit)
    assert set(fit_inv.residuals.select(0).statuses) == {"invalid"}
    assert len(fit_inv.residuals.invalid) == 1
    inv_row = fit_inv.residuals.invalid.to_dataframe().iloc[0]
    assert np.isnan(inv_row["ra_uncertainty_arcsec"])
    assert np.isnan(inv_row["whitened_1"])
    assert fit_inv.residuals.summary_metrics()["num_invalid"] == 1


def test_automatic_iod_plus_staged_dc(default_ephemeris):
    data, _, true_state, fm, integrator, sun, earth = _generate_synthetic_campaign(
        default_ephemeris, inject_blunder=False,
    )
    est = OrbitEstimator(
        force_model=fm,
        integrator=integrator,
        weight_policy=ADESWeightPolicy(),
        debias_policy=NoDebiasPolicy(),
        outlier_policy=CarpinoOutlierPolicy(max_iters=3),
        sun=sun,
        earth=earth,
    )
    fit = est.fit(
        data,
        stages=(20.0, float("inf")),
        iod_arc_days=20.0,
        iod_max_candidates=8,
        iod_max_iters=30,
        iod_tol=1e-10,
        iod_seed=116,
    )
    assert fit.iod_result is not None
    assert fit.converged
    assert fit.normalized_rms < 1e-2
