# Refitting and Solution Comparison

Orbit determination often requires comparing alternative dynamical models, observation subsets, or debiasing policies
from one baseline solution. Continuing from the **2006 WB** Yarkovsky fit (`fit_yark`), the examples below use
`OrbitFit.refit(...)` to compute alternative fits and `OrbitComparison` to compare epoch states, future ephemerides,
orbital events, and out-of-sample residuals.

!!! note
    The examples below reuse the **2006 WB** observation data (`obs_wb`, 321 optical and 14 radar observations spanning
    the 2006, 2014, and 2024 apparitions), non-gravitational force model (`force_model_yark`), configured
    `OrbitEstimator` (`est_wb`), and converged 7-parameter `OrbitFit` (`fit_yark`) from
    [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md). For filtering
    `ObservationData` without modifying `obs_wb`, see
    [Loading and Filtering Observations](load-observations.md#4-filter-observations-with-select-and-drop).

## 1. Refit alternative models with `fit.refit(...)`

`OrbitFit.refit(...)` starts a new fit from `fit.orbit`, `fit.force_model`, and `fit.photocenter`, leaving the baseline
`fit` and its `estimator` unchanged. Pass any `OrbitEstimator` keyword argument (such as `force_model`,
`debias_policy`, `weight_policy`, `prior`, or `photocenter`) to change that setting for the new fit.

### Key `OrbitFit.refit(...)` parameters

All parameters of `fit.refit(...)` are keyword-only:

| Parameter | Default | Role |
| --- | --- | --- |
| `observations` | `None` (`fit.observations`) | Replacement `ObservationData` subset or updated dataset. |
| `initial_orbit` | `None` (`fit.orbit`) | Optional replacement initial `State` or `KepElement`. |
| `force_outliers`, `force_inliers` | `None` | Single-fit `indices` overrides combined with `outlier_policy`. |
| `method` | `None` | Optional `LevenbergMarquardt` solver override. |
| `epoch` | `"keep"` | Target reference epoch (`"keep"`, `"arc_midpoint"`, `"weighted_mean"`, or explicit `Time` / `TDBView`). |
| `verbose`, `device` | `False`, `None` | Logging control and optional JAX device placement. |
| `**estimator_changes` | *(none)* | Any `OrbitEstimator` field override (for example, `force_model`, `integrator`, `weight_policy`, `debias_policy`, `outlier_policy`, `photocenter`, `orbit_representation`, `prior`). |

Below we compute 3 alternative solutions from `fit_yark`: removing the Yarkovsky effect (`fit_grav`), removing all
14 radar observations (`fit_opt`), and disabling observatory-level debiasing to keep catalog-level debiasing only
(`fit_no_obs_debias`):

```python
from difforb.astrometry import EgglDebiasPolicy
from difforb.dynamics import DynamicSystem

fm_grav = DynamicSystem.from_extended_system().build_force_model()

fit_grav = fit_yark.refit(force_model=fm_grav)
fit_opt = fit_yark.refit(observations=obs_wb.select(kind="optical"))
fit_no_obs_debias = fit_yark.refit(debias_policy=EgglDebiasPolicy())

for label, candidate in [
    ("Yarkovsky (full)", fit_yark),
    ("Gravity only", fit_grav),
    ("Optical only", fit_opt),
    ("Catalog debias only", fit_no_obs_debias),
]:
    m = candidate.residuals.summary_metrics()
    print(f"{label:20s}  inliers={m['num_inliers']:3d}/{m['num_observations']:3d}  nRMS={candidate.normalized_rms:.4f}")
```

```text title="Output"
Yarkovsky (full)      inliers=330/335  nRMS=0.4625
Gravity only          inliers=326/335  nRMS=0.7743
Optical only          inliers=317/321  nRMS=0.4543
Catalog debias only   inliers=330/335  nRMS=0.4727
```

Omitting `EmpiricalYarkovskyEffect` increases the normalized RMS from 0.4625 to 0.7743, and 4 additional observations
are rejected as automatic outliers. Disabling observatory-level debiasing keeps the same 330 inliers and increases the
normalized RMS from 0.4625 to 0.4727.

## 2. Compare full-arc solutions with `OrbitComparison`

`OrbitComparison` compares multiple fitted orbits relative to a chosen reference solution. It computes fit summaries,
state differences at one common epoch, out-of-sample residual statistics, and ephemeris differences.

### `OrbitComparison(...)` parameters

| Parameter | Accepted input | Default | Role |
| --- | --- | --- | --- |
| `fits` | `Mapping[str, OrbitFit]` | *(required)* | Non-empty mapping from solution labels to `OrbitFit` objects. |
| `reference` *(keyword-only)* | `str` or `None` | `None` | Label of the reference solution used as the zero baseline for state shifts and ephemeris differences. If `None`, the first entry in `fits` is used. |
| `epoch` *(keyword-only)* | `Time`, `TDBView`, or `None` | `None` | Common TDB comparison epoch for state shifts (`delta_r_km`, `delta_v_mm_s`). Defaults to the reference fit's epoch. |

### Key `OrbitComparison` methods

| Method | Key parameters | Role |
| --- | --- | --- |
| `report()` / `to_dataframe()` | *(none)* | Summary table of fit quality, state shifts ($\Delta r$ in km, $\Delta v$ in $\mathrm{mm}\,\mathrm{s}^{-1}$) relative to `reference` at `epoch`, and fitted extra parameters with $1\sigma$ uncertainties. |
| `evaluate(...)` | `observations`, `*, force_outliers=None` | Evaluate every solution on an external `ObservationData` dataset (1 summary entry for each label with counts, RMS metrics, and `max_chi2`). |
| `residuals(...)` | `observations=None`, `*, force_outliers=None` | Per-observation residuals and `chi2` aligned by `index` for in-sample fits (default) or an external `observations` dataset. |
| `ephemeris_generator(...)` | `t_start`, `t_end`, `*, integrator=None` | Propagate every solution once over `[t_start, t_end]` for comparing ephemerides and orbital events without re-integrating between queries. |

Below we compare all 4 full-arc solutions at the 2026 June 9 epoch with `"yarkovsky"` as the reference:

```python
from difforb.od import OrbitComparison

comparison = OrbitComparison(
    {
        "yarkovsky": fit_yark,
        "gravity_only": fit_grav,
        "optical_only": fit_opt,
        "no_obs_debias": fit_no_obs_debias,
    },
    reference="yarkovsky",
)

print(comparison.report())
```

```text title="Output"
OrbitComparison (reference='yarkovsky', epoch_tdb_jd=2461200.500000)
        label  converged  num_observations  num_inliers  num_force_inliers  num_force_outliers  num_auto_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  delta_r_km  delta_v_mm_s  Yarkovsky_A2  Yarkovsky_A2_sigma
    yarkovsky       True               335          330                  0                   0                  5            0        0.462533            0.544667      1.717216        0.098504    0.000000      0.000000 -7.409514e-14        4.319033e-15
 gravity_only       True               335          326                  0                   0                  9            0        0.774271            0.815865      1.430885        0.105436   80.180372     34.622192           NaN                 NaN
 optical_only       True               321          317                  0                   0                  4            0        0.454309            0.540967           NaN             NaN   80.187898     16.590599 -7.182110e-14        1.114626e-14
no_obs_debias       True               335          330                  0                   0                  5            0        0.472685            0.540300      1.773569        0.093595    5.004220      1.536323 -7.593374e-14        4.319034e-15
```

This comparison shows 3 clear differences at the 2026 June 9 epoch:

- **Gravity-only model (`gravity_only`):** Omitting `Yarkovsky_A2` increases the normalized RMS from 0.4625 to 0.7743
  and the optical RMS from 0.545 arcsec to 0.816 arcsec. It also shifts the 2026 epoch state by **80.18 km** and
  **34.62 $\mathrm{mm}\,\mathrm{s}^{-1}$**.
- **Optical-only dataset (`optical_only`):** Removing the 14 radar observations increases the formal `Yarkovsky_A2`
  uncertainty by a factor of 2.6 (from $4.32 \times 10^{-15}$ to $1.11 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$).
  The 2026 epoch state shifts by **80.19 km** and **16.59 $\mathrm{mm}\,\mathrm{s}^{-1}$**.
- **Catalog-only debiasing (`no_obs_debias`):** Disabling observatory-level debiasing increases the normalized RMS from
  0.4625 to 0.4727 and shifts the epoch state by **5.00 km** and **1.54 $\mathrm{mm}\,\mathrm{s}^{-1}$**. The fitted
  `Yarkovsky_A2` changes from $-7.41 \times 10^{-14}$ to $-7.59 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$
  ($0.4\sigma$).

## 3. Compare future ephemerides and orbital events

To compare future ephemerides and orbital events without re-integrating between queries, call
`comparison.ephemeris_generator(t_start, t_end)`. The returned generator provides the same 6 methods as
`EphemerisGenerator` and accepts either `Site` / `EphemerisBody` objects or observatory codes / body names. Each method
returns a `pandas.DataFrame` containing each solution's predictions and differences relative to `reference`:

| Ephemeris method | Key parameters | Role |
| --- | --- | --- |
| `optical_table(...)` | `t_obs`, `observer`, `apply_refraction=False`, `weather=WeatherParams()`, `*, reduction="astrometric"` | Optical RA/Dec (`ra_deg`, `dec_deg`), topocentric pointing (`azimuth_deg`, `elevation_deg`), observer distance (`range_au`), and shifts relative to `reference`. |
| `radar_table(...)` | `t`, `rx`, `tx=None`, `tx_freq=0.0`, `epoch_at="receive"` | Radar delay (`delay_us`), Doppler shift (`doppler_hz`), transmit and receive pointing (`tx_*`, `rx_*`), and shifts relative to `reference`. |
| `vector_table(...)` | `t_obs`, `observer`, `*, reduction="astrometric"` | Observer-relative ICRS state vectors (`x_au` to `vz_au_d`), `range_au`, and shifts (`delta_range_km`, `delta_r_km`, `delta_v_mm_s`) relative to `reference`. |
| `elements_table(...)` | `tdb` | Osculating heliocentric ecliptic-of-J2000.0 elements (`p_au`, `e`, angles in deg) and shifts relative to `reference`. |
| `find_apsides(...)` | `t_start`, `t_end`, `center`, `max_events=5` | Periapsis and apoapsis passages with timing (`delta_t_s`) and distance (`delta_distance_km`) shifts relative to `reference`. |
| `find_close_approaches(...)` | `t_start`, `t_end`, `center`, `max_distance=0.5`, `max_events=5` | Planetary close approaches with timing (`delta_t_s`), distance (`delta_distance_km`), and speed (`delta_velocity_mm_s`) shifts relative to `reference`. |

During its 2039 November 4 Earth close approach (at declination $-53^\circ$), **2006 WB** reaches high elevation from
Southern-hemisphere observatories. Calling `cmp_eph.optical_table(t_opt, "W84")` computes astrometric RA and Dec,
topocentric azimuth and elevation, and observer distance from Cerro Tololo (`W84`). It reports `delta_ra_arcsec`
($(\alpha - \alpha_{\mathrm{ref}})\cos\delta_{\mathrm{ref}}$), `delta_dec_arcsec`, plane-of-sky separation
`delta_sky_arcsec`, `delta_pointing_arcsec`, and `delta_range_km` relative to `"yarkovsky"`. Pass `reduction="apparent"`
(with optional `apply_refraction=True`) for apparent coordinates of date, or pass a `Site` instance (such as
`Site.from_code("500")` for the geocenter) directly as `observer`:

```python
from difforb.core import Time

cmp_eph = comparison.ephemeris_generator(
    Time.from_tdb_date(2025, 1, 1).tdb(),
    Time.from_tdb_date(2040, 1, 1).tdb(),
)

t_opt = Time.from_utc_date(2039, 11, 4, 3, 0, 0)
opt_pred = cmp_eph.optical_table(t_opt, "W84")
print(opt_pred.to_string(index=False))
```

```text title="Output"
                  t_iso         label    ra_deg  delta_ra_arcsec    dec_deg  delta_dec_arcsec  delta_sky_arcsec  azimuth_deg  elevation_deg  delta_pointing_arcsec  range_au  delta_range_km
2039-11-04 03:00:00.000     yarkovsky 27.585292         0.000000 -53.022406          0.000000          0.000000   164.184994      66.063639               0.000000  0.042014        0.000000
2039-11-04 03:00:00.000  gravity_only 27.583933        -2.942555 -53.023131         -2.610211          3.933406   164.187548      66.063293               3.933564  0.042015       43.137911
2039-11-04 03:00:00.000  optical_only 27.587221         4.175512 -53.022211          0.701782          4.234085   164.182176      66.063363               4.234255  0.042014      -51.693937
2039-11-04 03:00:00.000 no_obs_debias 27.585374         0.176984 -53.022376          0.105112          0.205844   164.184854      66.063646               0.205852  0.042014       -2.702096
```

At 66.1 deg elevation from `W84`, `gravity_only` shifts the predicted 2039 sky position by **3.93 arcsec** and the
observer distance by **+43.14 km**. Under `optical_only`, the sky position shifts by **4.23 arcsec** and the distance
shifts by **-51.69 km**. Under `no_obs_debias`, the sky position shifts by **0.206 arcsec** and the distance shifts by
**-2.70 km**.

Nine hours later during the same close approach, `cmp_eph.radar_table(...)` computes predicted bistatic radar delay,
Doppler shift, and transmit and receive pointing from Canberra DSS-43 (`-43`, 7159.45 MHz) to ATCA (`-47`), the same
Southern-hemisphere bistatic pair that observed **2006 WB** in 2024. The method defaults to `epoch_at="receive"`, and
you can pass `epoch_at="transmit"` for transmit-epoch predictions. All `delta_*` columns report each solution's
difference relative to `"yarkovsky"` rather than O-C residuals from measured radar data:

```python
t_rad = Time.from_utc_date(2039, 11, 4, 12, 0, 0)
rad_pred = cmp_eph.radar_table(t_rad, rx="-47", tx="-43", tx_freq=7159.45e6)
print(rad_pred.to_string(index=False))
```

```text title="Output"
                  t_iso         label     delay_us  delta_delay_us   doppler_hz  delta_doppler_hz  tx_azimuth_deg  tx_elevation_deg  delta_tx_pointing_arcsec  rx_azimuth_deg  rx_elevation_deg  delta_rx_pointing_arcsec
2039-11-04 12:00:00.000     yarkovsky 4.193959e+07        0.000000 -1627.928777          0.000000      153.680798         70.534352                  0.000000      159.812560         66.099280                  0.000000
2039-11-04 12:00:00.000  gravity_only 4.193988e+07      291.848650 -1629.145850         -1.217073      153.684030         70.534272                  3.887431      159.815176         66.099070                  3.888970
2039-11-04 12:00:00.000  optical_only 4.193922e+07     -360.236612 -1624.139545          3.789233      153.677714         70.533806                  4.190121      159.809876         66.098863                  4.192922
2039-11-04 12:00:00.000 no_obs_debias 4.193957e+07      -18.436973 -1627.820033          0.108744      153.680630         70.534345                  0.203437      159.812421         66.099280                  0.203559
```

With DSS-43 transmitting at 70.5 deg elevation and ATCA receiving at 66.1 deg elevation, `gravity_only` shifts the
predicted radar delay by **+291.85 $\mu\mathrm{s}$**, the Doppler shift by **-1.22 Hz**, and the antenna pointing by
3.89 arcsec. Under `optical_only`, the predicted delay shifts by **-360.24 $\mu\mathrm{s}$** and the Doppler shift
changes by **+3.79 Hz**. Under `no_obs_debias`, the predicted delay shifts by **-18.44 $\mu\mathrm{s}$**, which is
still more than 10 times a typical 1 $\mu\mathrm{s}$ radar delay uncertainty.

To compare orbital events over the same propagated span, call `cmp_eph.find_close_approaches(...)` and
`cmp_eph.find_apsides(...)`:

```python
ca_cmp = cmp_eph.find_close_approaches(
    Time.from_tdb_date(2025, 1, 1).tdb(),
    Time.from_tdb_date(2040, 1, 1).tdb(),
    "earth",
    max_distance=0.2,
)
print("November 2039 Earth close approach:")
print(ca_cmp.to_string(index=False))

aps_cmp = cmp_eph.find_apsides(
    Time.from_tdb_date(2026, 1, 1).tdb(),
    Time.from_tdb_date(2026, 5, 1).tdb(),
    "sun",
)
print("\nJanuary 2026 perihelion:")
print(aps_cmp.to_string(index=False))
```

```text title="Output"
November 2039 Earth close approach:
 event_index         label     t_tdb_jd                   t_iso  delta_t_s  distance_au  delta_distance_km  relative_velocity_km_s  delta_velocity_mm_s
           0     yarkovsky 2.466097e+06 2039-11-04 01:45:19.337   0.000000     0.042051           0.000000                4.068395             0.000000
           0  gravity_only 2.466097e+06 2039-11-04 01:45:11.374  -7.962781     0.042052          43.023241                4.068402             7.185276
           0  optical_only 2.466097e+06 2039-11-04 01:45:48.467  29.129755     0.042051         -51.367163                4.068392            -2.957176
           0 no_obs_debias 2.466097e+06 2039-11-04 01:45:20.126   0.788811     0.042051          -2.692320                4.068394            -0.267735

January 2026 perihelion:
 event_index event_type         label     t_tdb_jd                   t_iso  delta_t_s  distance_au  delta_distance_km
           0  periapsis     yarkovsky 2.461051e+06 2026-01-10 13:34:17.773   0.000000     0.703328           0.000000
           0  periapsis  gravity_only 2.461051e+06 2026-01-10 13:34:34.659  16.886008     0.703329          39.428834
           0  periapsis  optical_only 2.461051e+06 2026-01-10 13:34:16.581  -1.192430     0.703328          -8.469522
           0  periapsis no_obs_debias 2.461051e+06 2026-01-10 13:34:17.250  -0.523433     0.703328          -1.531386
```

At the 2039 November 4 Earth close approach (0.04205 au), `gravity_only` shifts the closest-approach time by **-7.96 s**
and the distance by **+43.02 km**. Under `optical_only`, the time shifts by **+29.13 s** and the distance shifts by
**-51.37 km**. At the 2026 January 10 perihelion, omitting the Yarkovsky effect shifts the passage time by **+16.89 s**
and the perihelion distance by **+39.43 km**.

## 4. Evaluate solutions on a held-out apparition

To test how well competing orbits predict unseen observations, pass a held-out `ObservationData` dataset to
`comparison.evaluate(new_obs)` and `comparison.residuals(new_obs)`. Below we split **2006 WB** at 2024 January 1 into
a historical dataset `obs_pre` (80 observations from 2006 and 2014: 76 optical and 4 Arecibo radar) and a held-out
2024 apparition `obs_2024` (255 observations: 245 optical and 10 radar). We fit 3 models to `obs_pre` alone
(`pre_grav`, `pre_yark_free`, and `pre_opt_only`) and evaluate all 3 on `obs_2024`:

```python
obs_pre = obs_wb.select(before="2024-01-01")
obs_2024 = obs_wb.select(after="2024-01-01")
init_pre = fit_yark.state(Time.from_tdb_date(2010, 12, 1).tdb())

fit_pre_grav = est_wb.replace(force_model=fm_grav).fit(obs_pre, initial_orbit=init_pre)
fit_pre_yark_free = fit_pre_grav.refit(force_model=force_model_yark)
fit_pre_opt = fit_pre_grav.refit(observations=obs_pre.select(kind="optical"))

pre_comparison = OrbitComparison(
    {
        "pre_grav": fit_pre_grav,
        "pre_yark_free": fit_pre_yark_free,
        "pre_opt_only": fit_pre_opt,
    },
    reference="pre_grav",
)

print("Out-of-sample summary on the 2024 apparition (255 observations):")
print(pre_comparison.evaluate(obs_2024).to_string(index=False))

res_2024 = pre_comparison.residuals(obs_2024)
rad_cols = [
    "index",
    "observatory",
    "radar_unit",
    "residual_radar[pre_grav]",
    "chi2[pre_grav]",
    "residual_radar[pre_yark_free]",
    "chi2[pre_yark_free]",
    "residual_radar[pre_opt_only]",
    "chi2[pre_opt_only]",
]
print("\nPer-observation 2024 radar residuals (first 4):")
print(res_2024[res_2024["obs_type"] == "radar"][rad_cols].head(4).to_string(index=False))
```

```text title="Output"
Out-of-sample summary on the 2024 apparition (255 observations):
        label  num_observations  num_inliers  num_force_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  max_chi2
     pre_grav               255          255                   0            0      179.533002           18.841942    693.443517       36.484637 20.937396
pre_yark_free               255          255                   0            0      632.651716           69.210740   2484.919935      130.546734  1.039744
 pre_opt_only               255          255                   0            0      554.067701           57.334436   2089.105990      106.985512 11.720897

Per-observation 2024 radar residuals (first 4):
 index observatory radar_unit  residual_radar[pre_grav]  chi2[pre_grav]  residual_radar[pre_yark_free]  chi2[pre_yark_free]  residual_radar[pre_opt_only]  chi2[pre_opt_only]
   321         -14         us              -1160.939923        7.159661                    4071.154821             0.023258                  -3596.364336            8.790502
   322         -47         Hz                 25.451421       10.464924                     -96.618625             0.024015                     77.030517            9.345582
   323         -14         Hz                 52.115848        7.963658                    -187.828902             0.023514                    153.733166            9.180570
   324         -14         us               -744.957181        2.434520                    2346.349797             0.022159                  -2166.658157            7.003722
```

Comparing the 3 historical fits on the 2024 observations shows 3 distinct failure modes:

- Under `pre_grav`, omitting Yarkovsky uncertainty gives an overly small covariance over the 10-year gap. The 2024
  optical RMS is 18.84 arcsec and the delay RMS is 693.44 $\mu\mathrm{s}$, while `max_chi2` is **20.94** and 3 of
  the 4 radar observations shown exceed the 1D Carpino threshold of 6.0.
- Under `pre_yark_free`, fitting an unconstrained `Yarkovsky_A2` on the 8-year arc overfits the data. The 2024 optical
  RMS increases to **69.21 arcsec** and the delay RMS increases to **2,484.92 $\mu\mathrm{s}$**, while the large formal
  uncertainty reduces the individual radar `chi2` values to about 0.02.
- Under `pre_opt_only`, omitting the 4 Arecibo radar measurements from 2006 increases the 2024 optical RMS by a factor
  of 3 (from 18.84 to **57.33 arcsec**) and increases the delay RMS to **2,089.11 $\mu\mathrm{s}$** (`max_chi2` =
  11.72).

To regularize weakly constrained parameters such as `Yarkovsky_A2` on historical arcs while keeping realistic
prediction uncertainties, see [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md).

## See Also

- [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md): configuring
  `EmpiricalYarkovskyEffect` and fitting **2006 WB**.
- [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md): regularizing `Yarkovsky_A2`
  with `GaussianPrior`, sequential updates with `fit.prior(...)`, and exporting `OrbitPosterior`.
- [Orbit Determination Workflow](../workflows/orbit-determination-workflow.md): end-to-end validation of **2025 BC10**
  with JPL Horizons.
- [Orbit Determination API](../api/od.md): full signatures of `OrbitFit.refit` and `OrbitComparison`.
