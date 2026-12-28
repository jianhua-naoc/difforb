# Inspecting Fit Results

After `OrbitEstimator.fit(...)` converges, all orbit states, parameter covariances, convergence diagnostics, and
downstream propagation helpers are available on the returned immutable `OrbitFit`. Continuing from the **2025 BC10** baseline
fit (`fit`, 799 optical and 8 Goldstone radar observations under DE441 + SB441-N16), the examples below inspect
convergence history and covariance conditioning, extract formal and posterior uncertainties, and propagate the fitted
orbit to future ephemeris predictions.

!!! note
    The examples below reuse the converged `OrbitFit` (`fit`) from
    [Differential Correction](run-differential-correction-from-an-initial-orbit.md). Calling `fit.report()` (or
    `str(fit)`) prints the full formatted summary shown in Section 2 of that guide.

## 1. Check solver history, residual metrics, and covariance health

Before trusting formal uncertainties or downstream predictions, inspect `fit.history` alongside `fit.normalized_rms`
and `fit.residuals.summary_metrics()`.

### Key `OrbitFit` and `fit.history` diagnostic fields

| Field | Meaning |
| --- | --- |
| `fit.converged` | `True` if the solve stopped with `correction_converged` or `rms_stagnated`. |
| `fit.history.termination_reason` | Stopping reason (`correction_converged`, `rms_stagnated`, `max_iters_reached`, `damping_failed`, `nonfinite_model`, `linear_solve_failed`, or `insufficient_observations`). |
| `fit.history.steps` | Total accepted Levenberg-Marquardt steps accumulated over all outlier passes. |
| `fit.history.outlier_iterations` | Number of outer outlier-rejection passes evaluated. |
| `fit.history.covariance_valid` | `True` if the column-scaled weighted Jacobian has full column rank. |
| `fit.history.covariance_rank` | Numerical rank of the column-scaled weighted Jacobian. |
| `fit.history.covariance_condition` | Condition number of the column-scaled weighted Jacobian. |

```python
hist = fit.history
metrics = fit.residuals.summary_metrics()

print(f"Converged:        {fit.converged} ({hist.termination_reason})")
print(f"LM steps/passes:  {int(hist.steps)} / {int(hist.outlier_iterations)}")
print(f"Normalized RMS:   {fit.normalized_rms:.4f}")
print(
    f"Covariance valid: {bool(hist.covariance_valid)} "
    f"(rank={int(hist.covariance_rank)}, cond={float(hist.covariance_condition):.3e})"
)
print(
    f"Active inliers:   {metrics['num_inliers']} / {metrics['num_observations']} "
    f"(auto_outliers={metrics['num_auto_outliers']})"
)
print(
    f"Residual RMS:     optical={metrics['optical_rms_arcsec']:.3f} arcsec, "
    f"delay={metrics['delay_rms_us']:.3f} us, Doppler={metrics['doppler_rms_hz']:.3f} Hz"
)
```

```text title="Output"
Converged:        True (correction_converged)
LM steps/passes:  7 / 2
Normalized RMS:   0.2916
Covariance valid: True (rank=6, cond=7.293e+02)
Active inliers:   805 / 807 (auto_outliers=2)
Residual RMS:     optical=0.422 arcsec, delay=0.473 us, Doppler=0.327 Hz
```

Here the scaled Jacobian has full rank 6 and a modest condition number of $7.29 \times 10^2$. All 6 orbital coordinates
are therefore well constrained by the optical and radar arc. If `fit.history.covariance_valid` is `False`, do not treat
`fit.uncertainties` or `fit.covariance` as physical error bars.

## 2. Read fitted parameters and formal vs. posterior covariance

`OrbitFit` exposes both typed physical objects (`fit.orbit`, `fit.bcrs_state`, `fit.force_model`, `fit.photocenter`)
and named dictionaries (`fit.parameters`, `fit.uncertainties`) aligned with `fit.parameter_names`:

- `fit.covariance` is the formal (prior-weight) covariance matrix computed from the adopted observation weights.
- `fit.covariance_posterior` scales `fit.covariance` by $\max(\chi^2 / \nu, 1.0)$. It increases $1\sigma$ uncertainties
  by $\sqrt{\max(\chi^2 / \nu, 1.0)}$ if the reduced chi-square exceeds 1 without artificially reducing them if
  $\chi^2 / \nu < 1$.
- `fit.uncertainties` returns the formal $1\sigma$ standard deviations $\sqrt{\mathrm{diag}(\text{covariance})}$.

```python
import numpy as np

print(f"Representation:      {fit.orbit.frame.name}")
print(f"Parameter names:     {fit.parameter_names}")
print(f"Formal cov shape:    {tuple(fit.covariance.shape)}")
print(f"Posterior cov shape: {tuple(fit.covariance_posterior.shape)}")
print(
    "Formal vs posterior x sigma (au):",
    f"{fit.uncertainties['x']:.4e}",
    "vs",
    f"{float(np.sqrt(fit.covariance_posterior[0, 0])):.4e}",
)
```

```text title="Output"
Representation:      BCRS
Parameter names:     ('x', 'y', 'z', 'vx', 'vy', 'vz')
Formal cov shape:    (6, 6)
Posterior cov shape: (6, 6)
Formal vs posterior x sigma (au): 7.2740e-08 vs 7.2740e-08
```

Since `normalized_rms` is 0.2916 (giving a reduced chi-square $\chi^2 / \nu \approx 0.085 < 1.0$), the posterior scale
factor clamps at 1.0. Therefore, the formal and posterior uncertainties are identical. To fit parameters and formal
covariance directly in Keplerian elements or another reference frame, configure `orbit_representation` on
`OrbitEstimator` (see
[Differential Correction](run-differential-correction-from-an-initial-orbit.md#4-choose-the-reference-epoch-and-orbit-representation)).

## 3. Propagate states and generate ephemerides from the fit

`OrbitFit` provides direct helper methods for downstream orbit propagation and ephemeris generation. `fit.small_body()`
wraps `fit.bcrs_state` in an unpropagated `SmallBody` for custom propagation setups, while `fit.propagate(...)`,
`fit.state(...)`, and `fit.ephemeris_generator(...)` propagate the center-of-mass trajectory using the fitted orbit
and fitted `force_model`:

```python
from difforb.body import Site
from difforb.core import Time

# 1. Propagate to a new epoch
t_check = Time.from_utc_date(2025, 4, 15)
state_check = fit.state(t_check)
print("BCRS state at 2025-04-15 UTC:")
print("  pos (au):  ", [round(float(x), 7) for x in state_check.pos.tolist()])
print("  vel (au/d):", [round(float(x), 7) for x in state_check.vel.tolist()])

# 2. Generate optical ephemerides from the fitted orbit
gen = fit.ephemeris_generator(Time.from_utc_date(2025, 3, 25), Time.from_utc_date(2025, 5, 1))
opt_tbl = gen.optical_table(t_check, Site.from_code("327"))
print("Xinglong (327) optical prediction at 2025-04-15 UTC:")
print(f"  Astrometric RA  (deg): {float(opt_tbl.astrometric_ra):.6f}")
print(f"  Astrometric Dec (deg): {float(opt_tbl.astrometric_dec):.6f}")
print(f"  Range delta (au):      {float(opt_tbl.delta):.6f}")
```

```text title="Output"
BCRS state at 2025-04-15 UTC:
  pos (au):   [-0.7995088, -0.333575, -0.1547741]
  vel (au/d): [0.0199673, -0.0101481, -0.0060292]
Xinglong (327) optical prediction at 2025-04-15 UTC:
  Astrometric RA  (deg): 27.241120
  Astrometric Dec (deg): 6.735440
  Range delta (au):      0.130378
```

The returned `EphemerisGenerator` supports the full optical, radar, vector, osculating-element, apsides, and
close-approach table methods covered in the Ephemeris Products guides. For per-observation residuals and outlier views
in `fit.residuals`, see [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md). For computing alternative fits with `fit.refit(...)` and comparing solutions, see
[Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md). For exporting `fit.prior(...)` or
`fit.posterior(...)`, see [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md).

## See Also

- [Differential Correction](../concepts/differential-correction.md): formal versus posterior covariance and convergence
  criteria.
- [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md): filtering and grouping
  `fit.residuals` and evaluating new observations.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): computing alternative fits with
  `fit.refit(...)` and comparing solutions with `OrbitComparison`.
- [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md): applying `GaussianPrior`,
  running sequential updates, and exporting `OrbitPosterior`.
- [Orbit Determination API](../api/od.md): complete signatures of `OrbitFit`.
