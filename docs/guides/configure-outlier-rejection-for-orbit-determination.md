# Outlier Rejection

Real observation datasets often contain timing errors, misidentifications, or bad plate reductions that can bias a
least-squares orbit fit if left unchecked. DiffOrb handles both automatic statistical rejection and explicit analyst
overrides through `CarpinoOutlierPolicy`, an immutable policy implementing the Carpino et al. (2003) chi-square
rejection and recovery scheme.

!!! note
    The examples below reuse the **2025 BC10** observation data (`obs`), configured `OrbitEstimator` (`estimator`),
    and converged baseline `OrbitFit` (`fit`) from
    [Differential Correction](run-differential-correction-from-an-initial-orbit.md). Carpino chi-square values depend
    directly on the adopted uncertainties (see [Observation Weighting](choose-and-override-observation-weights.md)).

## 1. Configure `CarpinoOutlierPolicy` thresholds

By default, `OrbitEstimator` enables `CarpinoOutlierPolicy()` with standard chi-square thresholds for 2D optical
observations and 1D radar observations. You can decrease or increase these thresholds by constructing an explicit policy.

### `CarpinoOutlierPolicy` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `chi2_reject_2d` | `8.0` | Rejection threshold on $\chi^2$ for 2D optical observations (for example, `3.5**2 = 12.25` for a $3.5\sigma$ cutoff). |
| `chi2_recover_2d` | `7.0` | Recovery threshold on $\chi^2$ for previously rejected 2D optical observations. |
| `chi2_reject_1d` | `6.0` | Rejection threshold on $\chi^2$ for 1D radar delay or Doppler shift observations. |
| `chi2_recover_1d` | `5.0` | Recovery threshold on $\chi^2$ for previously rejected 1D radar observations. |
| `progressive_alpha` | `0.25` | Progressive threshold scaling factor that prevents excessive rejection during early passes. |
| `max_iters` *(keyword-only)* | `10` | Maximum number of outer outlier-rejection passes. |
| `enable_auto` *(keyword-only)* | `True` | `True` runs automatic rejection and recovery. `False` keeps only manual overrides active. |
| `force_outliers` *(keyword-only)* | `()` | Initial `indices` forced out of the fit (`force_outlier`). |
| `force_inliers` *(keyword-only)* | `()` | Initial `indices` forced to remain in the fit (`force_inlier`). |

Keeping `chi2_recover` slightly below `chi2_reject` introduces hysteresis, which prevents borderline observations from
oscillating between active and rejected states on successive passes:

```python
from difforb.od import CarpinoOutlierPolicy

base_policy = CarpinoOutlierPolicy(
    chi2_reject_2d=3.5**2,
    chi2_recover_2d=2.5**2,
    chi2_reject_1d=6.0,
    chi2_recover_1d=5.0,
    max_iters=5,
)

print(base_policy)
```

```text title="Output"
<CarpinoOutlierPolicy chi2_reject_2d=12.25 chi2_recover_2d=6.25 chi2_reject_1d=6.00 chi2_recover_1d=5.00 enable_auto=True>
```

## 2. Build manual `force_outliers` and `force_inliers` safely

Manual overrides always reference stable `indices` from the original `ObservationData` rather than positional numbers
in a sorted table. Every helper method returns a new policy instance and leaves the original unchanged:

- `policy.force_outlier(indices)`: force one or more `indices` out of the fit (`force_outlier`).
- `policy.force_inlier(indices)`: protect one or more `indices` in the fit (`force_inlier`).
- `policy.restore(indices)`: return the specified `indices` to automatic handling.
- `policy.clear()`: remove all manual overrides.

```python
custom_policy = (
    base_policy
    .force_outlier([350, 351])
    .force_inlier(380)
    .restore(351)
)

print("force_outliers (custom):", sorted(custom_policy.force_outliers))
print("force_inliers (custom): ", sorted(custom_policy.force_inliers))
print("force_outliers (base):  ", sorted(base_policy.force_outliers))
```

```text title="Output"
force_outliers (custom): [350]
force_inliers (custom):  [380]
force_outliers (base):   []
```

In this chain, `custom_policy` marks observation 350 as `force_outlier`, protects observation 380 as `force_inlier`,
and restores observation 351 to automatic handling. Meanwhile, `base_policy` retains its empty manual sets. Since
`CarpinoOutlierPolicy` is immutable, always assign the return value of `.force_outlier(...)` or `.force_inlier(...)`.
Calling `.force_outlier(i)` also removes `i` from `force_inliers` (and vice versa).

## 3. Apply manual overrides with `estimator.replace(...)`

To test holding out one observatory or protecting radar measurements without modifying the baseline `estimator`,
derive an updated `CarpinoOutlierPolicy` and pass it to `estimator.replace(outlier_policy=...)`.

Starting from the **2025 BC10** baseline orbit (`fit.orbit`, 805/807 inliers, nRMS = 0.2916), we mark the 8 Goldstone
DSS-14 radar observations (`observatory="-14"`) as `force_outliers` in one fit and `force_inliers` in another:

```python
radar_ids = obs.select(observatory="-14").indices

fit_excl_radar = estimator.replace(
    outlier_policy=estimator.outlier_policy.force_outlier(radar_ids)
).fit(obs, initial_orbit=fit.orbit)
fit_protect_radar = estimator.replace(
    outlier_policy=estimator.outlier_policy.force_inlier(radar_ids)
).fit(obs, initial_orbit=fit.orbit)

m_excl = fit_excl_radar.residuals.summary_metrics()
m_prot = fit_protect_radar.residuals.summary_metrics()
print(f"Force-outlier -14 (8 observations): inliers={m_excl['num_inliers']}/{len(obs)}, force_outliers={m_excl['num_force_outliers']}, nRMS={fit_excl_radar.normalized_rms:.4f}")
print(f"Force-inlier -14 (8 observations):  inliers={m_prot['num_inliers']}/{len(obs)}, force_inliers={m_prot['num_force_inliers']}, nRMS={fit_protect_radar.normalized_rms:.4f}")
```

```text title="Output"
Force-outlier -14 (8 observations): inliers=797/807, force_outliers=8, nRMS=0.2814
Force-inlier -14 (8 observations):  inliers=805/807, force_inliers=8, nRMS=0.2916
```

A key advantage of `force_outlier(...)` over removing observations with `obs.drop(...)` is that forced-out observations
remain in `fit.residuals.force_outliers` with finite O-C residuals and Carpino $\chi^2$ values computed from the
fitted orbit:

```python
cols = ["index", "observatory", "status", "residual_radar", "chi2"]
print(fit_excl_radar.residuals.force_outliers.to_dataframe()[cols].head(3).to_string(index=False))
```

```text title="Output"
 index observatory        status  residual_radar     chi2
   799         -14 force_outlier     -133.731121 0.490173
   800         -14 force_outlier        5.693453 3.697776
   801         -14 force_outlier     -106.862790 0.322350
```

Observations 799 and 801 are Goldstone delay measurements (in $\mu\mathrm{s}$), and observation 800 is a Doppler shift
measurement (in Hz). Even though the optical-only orbit misses the held-out radar delays by roughly 107 to 134
$\mu\mathrm{s}$ and the Doppler shift by +5.69 Hz, the Carpino $\chi^2$ values remain modest (0.32 to 0.49 for delay
and 3.70 for Doppler shift), since the formal radar prediction uncertainty of the optical-only orbit is also large. This
lets you see immediately how well an optical-only orbit predicts the held-out radar measurements without running a
separate evaluation step.

## 4. Disable automatic rejection for controlled comparisons

If you are comparing 2 weighting schemes or testing a new non-gravitational force model, automatic rejection can
change the active observation mask between runs. Two options keep the observation set fixed:

- **Keep manual overrides only (`enable_auto=False`):** Manual `force_outliers` and `force_inliers` sets remain active,
  while automatic chi-square rejection is skipped.
- **Disable outlier handling completely (`outlier_policy=None`):** All valid observations participate unconditionally.

```python
est_manual_only = estimator.replace(
    outlier_policy=CarpinoOutlierPolicy(enable_auto=False).force_outlier(radar_ids[:3])
)
fit_manual_only = est_manual_only.fit(obs, initial_orbit=fit.orbit)

m_man = fit_manual_only.residuals.summary_metrics()
print(
    f"Manual-only (enable_auto=False, 3 force_outliers): "
    f"inliers={m_man['num_inliers']}/{len(obs)}, "
    f"force_outliers={m_man['num_force_outliers']}, auto_outliers={m_man['num_auto_outliers']}"
)
```

```text title="Output"
Manual-only (enable_auto=False, 3 force_outliers): inliers=804/807, force_outliers=3, auto_outliers=0
```

With `enable_auto=False`, exactly the 3 manual `force_outlier` observations are held out, and `auto_outliers=0`
confirms that no observations were removed automatically.

## See Also

- [Outlier Rejection](../concepts/outlier-rejection.md): statistical rejection and recovery criteria.
- [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md): inspecting
  `fit.residuals.auto_outliers` and `fit.residuals.force_outliers`.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): computing alternative fits with different
  outlier selections and comparing solutions side by side.
- [Outlier Rejection API](../api/outlier-rejection.md): full signatures of `CarpinoOutlierPolicy`.
