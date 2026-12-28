# Observatory and Tracklet Residuals

A global residual RMS can hide systematic biases from a single observatory, timing offsets in one tracklet, or tension
between optical and radar data. In DiffOrb, `fit.residuals` returns an immutable `ResidualTable` that keeps every
observation aligned with its stable `index`, including manually forced and automatically rejected outliers.
Continuing from the **2025 BC10** baseline fit, the examples below filter high-$\chi^2$ outliers, aggregate statistics
into a `pandas.DataFrame` with `group_by(...)`, and evaluate newly arrived optical and radar follow-up observations with
`fit.evaluate(...)`.

!!! note
    The examples below continue directly from the **2025 BC10** observation data (`obs`), configured `OrbitEstimator`
    (`estimator`), and converged baseline `OrbitFit` (`fit`) created in
    [Differential Correction](run-differential-correction-from-an-initial-orbit.md).

## 1. Export per-observation residuals to a DataFrame

Calling `fit.residuals.to_dataframe(sort_by=...)` builds a pandas DataFrame containing the observation metadata, raw
O-C residuals, adopted effective uncertainties, whitened residuals, Carpino $\chi^2$, and status labels. The
`sort_by` argument accepts `"index"` (default), `"time"`, `"chi2"`, or `"group"`.

### Key columns in `to_dataframe()`

| Column | Meaning |
| --- | --- |
| `index` | Stable observation ID from the original `ObservationData`. |
| `observatory` | Observatory display label or MPC/radar code. |
| `status` | One of `"auto_inlier"`, `"force_inlier"`, `"auto_outlier"`, `"force_outlier"`, or `"invalid"`. |
| `inlier` | Boolean flag indicating whether the observation participated in the final fit (`"auto_inlier"` or `"force_inlier"`). |
| `residual_ra_arcsec`, `residual_dec_arcsec` | Optical O-C residuals in arcseconds (`NaN` for radar observations). |
| `ra_uncertainty_arcsec`, `dec_uncertainty_arcsec` | Effective optical $1\sigma$ uncertainties in arcseconds, including timing inflation if present. |
| `residual_radar`, `radar_uncertainty` | Radar O-C residual and $1\sigma$ uncertainty in native units ($\mu\mathrm{s}$ for delay, Hz for Doppler shift). |
| `whitened_1`, `whitened_2` | Dimensionless whitened residuals. |
| `chi2` | Carpino $\chi^2$ statistic, computed even for automatic and manual outliers. |

```python
df = fit.residuals.to_dataframe(sort_by="index")

cols = ["index", "observatory", "status", "residual_ra_arcsec", "residual_dec_arcsec", "chi2"]
print(df[cols].head(5).to_string(index=False))
```

```text title="Output"
 index observatory      status  residual_ra_arcsec  residual_dec_arcsec     chi2
     0         F51 auto_inlier           -0.009091            -0.234773 1.409504
     1         F51 auto_inlier            0.029851            -0.144656 0.556086
     2         F51 auto_inlier            0.432698            -0.026973 4.777890
     3         F51 auto_inlier            0.141777            -0.017861 0.519935
     4         F51 auto_inlier           -0.003631             0.055190 0.078187
```

## 2. Filter views and inspect the largest residuals

`ResidualTable` shares the exact same `select(...)`, `drop(...)`, `group_by(...)`, and `indices` interface as
`ObservationData` (see [Loading and Filtering Observations](load-observations.md#select-and-drop-parameters) for all
shared parameters, positional `indices`, and AND/OR combination rules) and adds status shortcut views and
residual-specific filters:

- `fit.residuals.inliers` / `fit.residuals.outliers`: active observations (`auto_inlier` and `force_inlier`) versus
  rejected observations (`auto_outlier` and `force_outlier`).
- `fit.residuals.auto_inliers`, `fit.residuals.force_inliers`, `fit.residuals.auto_outliers`,
  `fit.residuals.force_outliers`, `fit.residuals.invalid`: inspect each individual status category.

### Additional `ResidualTable.select(...)` and `drop(...)` parameters

In addition to `indices` (positional or keyword) and the shared observation metadata keywords (`kind`, `observatory`,
`tx_observatory`, `date`, `before`, `after`, `catalog`, `mode`), `ResidualTable` accepts 4 residual-specific
keyword-only filters:

| Parameter | Accepted input | Role |
| --- | --- | --- |
| `status` *(keyword-only)* | `str` or iterable of `str` | Status label(s) from `"auto_inlier"`, `"force_inlier"`, `"auto_outlier"`, `"force_outlier"`, `"invalid"`. Passing a list matches any listed status (OR). |
| `inlier` *(keyword-only)* | `bool` | `True` keeps active inliers (`"auto_inlier"` and `"force_inlier"`). `False` keeps non-inliers. |
| `chi2_min` *(keyword-only)* | `float` | Inclusive lower Carpino $\chi^2$ bound (excludes non-finite values). |
| `chi2_max` *(keyword-only)* | `float` | Inclusive upper Carpino $\chi^2$ bound (excludes non-finite values). |

Sorting by `"chi2"` places the automatically rejected outliers and the largest remaining inliers at the top of the
table, and `.auto_outliers` isolates the rejected observations directly:

```python
print("Top 5 observations by Carpino chi2:")
print(fit.residuals.to_dataframe(sort_by="chi2")[cols].head(5).to_string(index=False))

print("\nAuto outliers:")
print(fit.residuals.auto_outliers.to_dataframe()[cols].to_string(index=False))
```

```text title="Output"
Top 5 observations by Carpino chi2:
 index observatory       status  residual_ra_arcsec  residual_dec_arcsec      chi2
   614         O46 auto_outlier           -3.904513             2.029094 16.412580
    78         246 auto_outlier            1.952207             2.240097  8.818518
   620         O46  auto_inlier            2.476044            -1.325441  6.635608
    76         246  auto_inlier           -0.319705             2.325282  5.515194
     2         F51  auto_inlier            0.432698            -0.026973  4.777890

Auto outliers:
 index observatory       status  residual_ra_arcsec  residual_dec_arcsec      chi2
    78         246 auto_outlier            1.952207             2.240097  8.818518
   614         O46 auto_outlier           -3.904513             2.029094 16.412580
```

Here observations 614 (`O46`, $\chi^2 = 16.41$) and 78 (`246`, $\chi^2 = 8.82$) are the 2 observations above the default
$\chi^2 = 8.0$ optical cutoff, while the next largest observations (620 and 76) remain active inliers.

To combine multiple criteria, pass a list to a multi-valued parameter (OR) alongside additional keyword filters (AND):

```python
high_pair = fit.residuals.select(observatory=["246", "O46"], chi2_min=5.0)
print("Observatory 246 or O46 with chi2 >= 5.0:")
print(high_pair.to_dataframe(sort_by="chi2")[cols].to_string(index=False))

kept = fit.residuals.drop(status=["auto_outlier", "force_outlier"])
print(f"\nRemaining after dropping outliers: {len(kept)} observations")
```

```text title="Output"
Observatory 246 or O46 with chi2 >= 5.0:
 index observatory       status  residual_ra_arcsec  residual_dec_arcsec      chi2
   614         O46 auto_outlier           -3.904513             2.029094 16.412580
    78         246 auto_outlier            1.952207             2.240097  8.818518
   620         O46  auto_inlier            2.476044            -1.325441  6.635608
    76         246  auto_inlier           -0.319705             2.325282  5.515194

Remaining after dropping outliers: 805 observations
```

## 3. Aggregate residuals by observatory

`fit.residuals.group_by("observatory")` returns a `pandas.DataFrame` grouping observations by `(observatory, obs_type)`
with counts, mean biases, raw RMS, and normalized RMS. Sorting by `num_observations` lets us inspect the highest-volume
optical observatories first:

```python
obs_df = fit.residuals.group_by("observatory")
obs_cols = [
    "observatory", "obs_type", "num_observations", "num_inliers", "num_auto_outliers",
    "mean_ra_arcsec", "rms_ra_arcsec", "rms_dec_arcsec", "normalized_rms",
]
print(obs_df.sort_values("num_observations", ascending=False)[obs_cols].head(8).to_string(index=False))
```

```text title="Output"
observatory obs_type  num_observations  num_inliers  num_auto_outliers  mean_ra_arcsec  rms_ra_arcsec  rms_dec_arcsec  normalized_rms
        126  optical                60           60                  0        0.544044       0.673215        0.262118        0.147776
        C23  optical                59           59                  0       -0.207131       0.419186        0.289472        0.265407
        C40  optical                44           44                  0       -0.362435       0.571617        0.196487        0.165016
        168  optical                39           39                  0       -0.050464       0.168178        0.134785        0.110772
        T08  optical                32           32                  0        0.106022       0.228014        0.117226        0.190791
        Z80  optical                30           30                  0       -0.017908       0.268175        0.317327        0.277545
        L65  optical                24           24                  0       -0.010670       0.147301        0.136851        0.141695
        D04  optical                24           24                  0       -0.400832       0.720189        0.540320        0.390699
```

Radar delay ($\mu\mathrm{s}$) and radar Doppler shift (Hz) are reported in separate columns to keep the 2 measurement
types distinct:

```python
rad_cols = [
    "observatory", "num_observations", "num_inliers",
    "rms_delay_us", "mean_delay_us", "rms_doppler_hz", "mean_doppler_hz", "normalized_rms",
]
print(fit.residuals.select(kind="radar").group_by("observatory")[rad_cols].to_string(index=False))
```

```text title="Output"
observatory  num_observations  num_inliers  rms_delay_us  mean_delay_us  rms_doppler_hz  mean_doppler_hz  normalized_rms
        -14                 8            8      0.473079       0.184297        0.326732         0.090694        0.237928
```

In the optical table, the mean RA residual for observatory `126` is +0.544 arcsec over 60 observations. However, its
`normalized_rms` is only 0.148 due to conservative VFCC17 weights with $\sqrt{N/4}$ same-night deweighting. In contrast, for
observatories `168` and `L65`, the mean RA offsets are -0.050 and -0.011 arcsec, with RMS scatter between 0.13 and
0.17 arcsec. Always check `num_inliers` before adjusting weights for an observatory or tracklet with only 2 or 3
observations.

## 4. Aggregate optical residuals by tracklet

A single bad night or clock offset often affects one tracklet rather than an entire observatory.
`fit.residuals.group_by("tracklet")` returns a `pandas.DataFrame` aggregating optical counts, raw RMS, and normalized
RMS by `(observatory, trk_id)`. Combine it with `select(observatory=...)` to focus on one observatory:

```python
trk_cols = [
    "observatory", "trk_id", "num_observations", "num_inliers",
    "rms_ra_arcsec", "rms_dec_arcsec", "normalized_rms",
]

print("First 6 tracklets:")
print(fit.residuals.group_by("tracklet")[trk_cols].head(6).to_string(index=False))

print("\nTracklets from observatory 168:")
print(fit.residuals.select(observatory="168").group_by("tracklet")[trk_cols].head(5).to_string(index=False))
```

```text title="Output"
First 6 tracklets:
observatory     trk_id  num_observations  num_inliers  rms_ra_arcsec  rms_dec_arcsec  normalized_rms
        F51 00000IbrDy                 3            3       0.250467        0.159970        1.050019
        F51 00000Icu3D                 4            4       0.081135        0.052619        0.341732
        G96 00000Id0SO                 4            4       0.363961        0.578562        0.966606
        I52 00000IdHP0                 4            4       0.122646        0.335164        0.252365
        291 00000IdNAO                 3            3       0.202853        0.030965        0.290174
        V06 00000IdN9t                 4            4       0.180892        0.107950        0.148952

Tracklets from observatory 168:
observatory     trk_id  num_observations  num_inliers  rms_ra_arcsec  rms_dec_arcsec  normalized_rms
        168 00000Ijm52                 8            8       0.216379        0.160837        0.134778
        168 00000Ijm53                 7            7       0.122954        0.166454        0.110600
        168 00000IkCA2                11           11       0.131628        0.076510        0.064897
        168 00000IkzNj                 6            6       0.138676        0.123238        0.106963
        168 00000IkzNk                 7            7       0.212711        0.147405        0.137645
```

All 5 tracklets from observatory `168` have RMS scatter between 0.08 and 0.22 arcsec. For Pan-STARRS1 (`F51`), the 2
tracklets have `normalized_rms` values of 1.05 and 0.34, which indicates well-calibrated uncertainties. You can also
pass `"catalog"`, `"mode"`, `"date"`, `"status"`, or any list of column names to `group_by(...)`.

## 5. Evaluate newly arrived observations with `fit.evaluate(...)`

To check whether newly arrived follow-up observations are consistent with an existing orbit before combining them into a
new fit, call `fit.evaluate(new_obs)`. This returns a `ResidualTable` containing O-C residuals and out-of-sample
Carpino $\chi^2$ values computed from the fitted orbit, fitted covariance, and estimator error model without refitting.

To demonstrate this operational workflow on **2025 BC10**, we split the dataset chronologically at 2025 April 5 UTC:
an existing orbit (`fit_prior`) fitted to the 783 observations available through 2025 April 4 (779 optical and 4
Goldstone radar), followed by a newly arrived batch of 24 observations on 2025 April 5 and 6 (20 optical observations
from 5 observatories and 4 Goldstone radar measurements). Calling `fit_prior.evaluate(obs_new)` computes residuals and
Carpino $\chi^2$ values for both optical and radar follow-up in one step:

```python
obs_prior = obs.select(before="2025-04-05")
obs_new = obs.select(after="2025-04-05")

fit_prior = estimator.fit(obs_prior, epoch="arc_midpoint")
eval_new = fit_prior.evaluate(obs_new)

print(f"Prior fit: {len(obs_prior)} observations ({obs_prior.num_optical} optical, {obs_prior.num_radar} radar)")
print(f"New batch: {len(obs_new)} observations ({obs_new.num_optical} optical, {obs_new.num_radar} radar)")

print("\nOptical follow-up (first 6):")
opt_cols = ["index", "t_iso", "observatory", "residual_ra_arcsec", "residual_dec_arcsec", "chi2"]
print(eval_new.select(kind="optical").to_dataframe(sort_by="time")[opt_cols].head(6).to_string(index=False))

print("\nRadar follow-up:")
rad_cols = ["index", "t_iso", "observatory", "radar_unit", "residual_radar", "radar_uncertainty", "chi2"]
print(eval_new.select(kind="radar").to_dataframe(sort_by="time")[rad_cols].to_string(index=False))

print("\nGrouped summary of newly arrived observations:")
grp_cols = [
    "observatory", "obs_type", "num_observations",
    "rms_ra_arcsec", "rms_dec_arcsec", "rms_delay_us", "rms_doppler_hz", "normalized_rms",
]
print(eval_new.group_by("observatory")[grp_cols].to_string(index=False))
```

```text title="Output"
Prior fit: 783 observations (779 optical, 4 radar)
New batch: 24 observations (20 optical, 4 radar)

Optical follow-up (first 6):
 index                   t_iso observatory  residual_ra_arcsec  residual_dec_arcsec     chi2
   779 2025-04-05 04:15:27.359         718           -0.997735             0.123192 0.347478
   780 2025-04-05 04:19:46.560         718           -2.250342             0.293832 1.771418
   781 2025-04-05 04:23:42.432         718           -1.618215             0.304334 0.941013
   782 2025-04-05 04:27:37.439         718           -1.121467             0.223614 0.455123
   783 2025-04-05 04:33:08.352         718           -1.202547             0.617822 0.741159
   784 2025-04-05 19:27:19.000         213           -0.721276             0.299793 0.324512

Radar follow-up:
 index                   t_iso observatory radar_unit  residual_radar  radar_uncertainty     chi2
   802 2025-04-05 04:00:00.000         -14         Hz        3.198834               2.00 1.883815
   801 2025-04-05 05:00:00.000         -14         us      -18.449445               0.25 4.980533
   800 2025-04-05 19:30:00.000         -14         Hz        3.293190               1.00 3.152076
   799 2025-04-05 19:50:00.000         -14         us      -36.897008               1.00 5.139047

Grouped summary of newly arrived observations:
observatory obs_type  num_observations  rms_ra_arcsec  rms_dec_arcsec  rms_delay_us  rms_doppler_hz  normalized_rms
        -14    radar                 4            NaN             NaN     29.169943        3.246354       41.294384
        213  optical                 3       0.471830        0.224815           NaN             NaN        0.269984
        718  optical                 5       1.508770        0.353791           NaN             NaN        0.657086
        C23  optical                 6       0.477092        0.442927           NaN             NaN        0.313186
        T08  optical                 3       0.778727        0.293329           NaN             NaN        0.450409
        Z80  optical                 3       0.106155        0.098252           NaN             NaN        0.089431
```

All 20 new optical observations are consistent with the prior orbit, with observatory RMS values between 0.10 and
1.51 arcsec and normalized RMS values below 0.66. For the 4 new Goldstone radar measurements (`-14`), the `radar_unit`
column identifies each observation as Doppler shift (`Hz`) or delay (`us`). Although the raw delay residuals (-18.45 and
-36.90 $\mu\mathrm{s}$) are much larger than their 0.25 and 1.00 $\mu\mathrm{s}$ measurement uncertainties (producing a
`normalized_rms` of 41.29 relative to measurement noise alone), the out-of-sample Carpino $\chi^2$ values stay between
1.88 and 5.14 (below the 1D threshold of 6.0) after including the propagated orbit covariance. This confirms that all
24 newly arrived observations are statistically consistent with the prior orbit and ready to be incorporated into a
full refit.

## See Also

- [Differential Correction](../concepts/differential-correction.md) and
  [Outlier Rejection](../concepts/outlier-rejection.md): residual and chi-square formulations.
- [Observation Weighting](choose-and-override-observation-weights.md): adjusting weights for biased observatories.
- [Outlier Rejection](configure-outlier-rejection-for-orbit-determination.md): marking specific observations as
  `force_outlier` or `force_inlier` by `indices`.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): comparing residuals among multiple fitted
  solutions.
- [Orbit Determination API](../api/od.md): full signatures of `ResidualTable`.
