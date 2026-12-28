# Outlier Rejection

Weighted least squares is sensitive to outliers (grossly erroneous observations). Even a small number of
strongly biased measurements can significantly bias an estimated orbit away from the true trajectory. DiffOrb therefore
adopts the iterative chi-square outlier-rejection algorithm of Carpino et al. (2003).[^carpino]

Outlier rejection is applied iteratively around differential correction. After each converged weighted least-squares
fit, every observation is tested with the rejection and recovery criteria. If the set of accepted observations
changes, differential correction is repeated on the updated dataset. This iterative procedure terminates once the
accepted observation set remains unchanged between consecutive iterations or a specified maximum number of iterations
is reached.

## Statistical Criterion

The rejection test combines each observation residual, its adopted measurement covariance, and the propagated orbit
covariance at the observation epoch. A large raw residual alone is not sufficient for rejection. Instead, the residual
is evaluated relative to its expected post-fit or out-of-sample residual covariance.

For an observation included in the fit, the expected post-fit residual covariance is reduced by the projected orbit
covariance. This reduction reflects the leverage of the included observation on the estimated orbit, which absorbs part
of its residual variance. For an excluded or previously rejected observation, the expected residual covariance is the
sum of the measurement covariance and the projected orbit covariance. Consequently, excluded and rejected observations
retain well-defined O−C residuals and chi-square statistics for diagnostic evaluation and potential recovery.

Optical astrometry is tested jointly as a two-component vector in right ascension and declination. Radar delay and
radar Doppler shift measurements are each tested as scalar (one-dimensional) observables.

## Rejection and Recovery Thresholds

Separate thresholds govern rejection and recovery. The recovery threshold is set lower than the rejection threshold.
This hysteresis prevents observations near the boundary from oscillating between accepted and rejected status on
consecutive iterations.

Two-dimensional optical observations and one-dimensional radar observations have different degrees of freedom.
Therefore, each observation type uses its own rejection and recovery chi-square thresholds.

## Distinction from Observation Weighting

Outlier rejection is distinct from observation weighting. Observation weighting assigns inverse-variance weights to
retained measurements in the quadratic least-squares objective. In contrast, outlier rejection determines which
observations are included in the estimation.

## See Also

- [Differential Correction](differential-correction.md): weighted nonlinear least-squares estimation.
- [Weighting and Debiasing Models](weighting-and-debiasing-models.md): adopted measurement uncertainties.
- [Outlier Rejection (Guide)](../guides/configure-outlier-rejection-for-orbit-determination.md) and
  [Observatory and Tracklet Residuals](../guides/analyze-residuals-by-observatory-and-tracklet.md): practical outlier
  configuration and residual inspection.

## References

[^carpino]: Carpino, M., Milani, A., & Chesley, S. R. (2003). *Error statistics of asteroid optical astrometric
observations*. Icarus, 166(2), 248-270.
