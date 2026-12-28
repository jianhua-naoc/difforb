# Differential Correction

DiffOrb targets precise orbit determination in the overdetermined regime where the number of observations greatly
exceeds the number of estimated parameters. Local nonlinear optimization requires an initial orbit within the
neighborhood of the true trajectory. Orbit determination is therefore organized into 2 stages: initial orbit
determination constructs an initial orbit from a short optical arc under two-body dynamics, and differential correction
(DC) refines that initial orbit by fitting the full dynamical and observation models to optical and radar observations.
For long observational arcs or weakly constrained initial orbits, differential correction can proceed sequentially by
progressively extending the arc.

## Weighted Nonlinear Least Squares

For each trial parameter vector, the target trajectory is propagated over the observation arc and used to compute
predicted observables at each observation epoch. The differences between observed and computed values form the
observed-minus-computed (O−C) residuals.

The fitted orbital parameters are commonly the 6 Cartesian position and velocity components in the Barycentric
Celestial Reference System (BCRS) at a chosen reference epoch. Other reference frames or Keplerian element
parameterizations can also be used. In addition, non-gravitational force parameters or an optical photocenter offset
can be estimated jointly with the orbital state.

Optical angular coordinates, radar delay, and radar Doppler shift have different physical units and error covariance
structures. Therefore, differential correction solves a weighted nonlinear least-squares problem rather than treating
all residual components equally. Optical right ascension and declination residuals at a given epoch are treated as a
correlated two-component vector whose \(2 \times 2\) covariance block incorporates timing uncertainty through the
sky-plane angular rate. Catalog-level and observatory-level optical debiasing are applied before the optical O−C
residuals are formed. See [Weighting and Debiasing Models](weighting-and-debiasing-models.md) for the error and
debiasing models.

## Prior Information

An optional multivariate Gaussian prior can be added to any subset of the fitted parameters. Including a Gaussian prior
transforms the weighted least-squares objective into a maximum a posteriori (MAP) estimation problem.

In practice, Gaussian priors serve 2 main roles. They regularize weakly constrained parameters, such as transverse
non-gravitational accelerations over short arcs. In addition, they allow sequential orbit updates in which a previous
orbit solution and its covariance provide prior information for newly acquired observations.

## Optimization and Sensitivity

Differential correction uses damped Levenberg-Marquardt nonlinear least squares. Near the minimum, the method behaves
like Gauss-Newton optimization with rapid local convergence. Farther from the minimum, the damping parameter limits
step sizes where the local linear approximation is less accurate.

Each Gauss-Newton or Levenberg-Marquardt iteration requires the design matrix (sensitivity matrix), which contains the
partial derivatives of the computed observables with respect to the estimated parameters. These partial derivatives
relate small perturbations in the reference-epoch state and model parameters to variations in the computed optical and
radar observables.

Optional outlier rejection operates iteratively around the weighted least-squares fit. If the set of accepted
observations changes after an outlier-rejection pass, the orbit is re-estimated. Thus, the final orbital parameters
and covariance matrix correspond solely to the retained observations. See [Outlier Rejection](outlier-rejection.md) for
the statistical rejection criterion.

## Convergence, Covariance, and Solution Comparison

The optimization terminates once the normalized parameter correction falls below the convergence tolerance, or once
further steps produce negligible reduction in the weighted root-mean-square (RMS) residual. These are numerical
stopping criteria. They do not by themselves guarantee that every fitted parameter is physically well constrained.

The formal parameter covariance matrix is obtained by inverting the normal matrix formed from the weighted design
matrix. If the post-fit reduced chi-square exceeds unity, the formal covariance matrix is scaled by that factor to
obtain posterior uncertainties. The numerical rank and condition number of the linearized normal matrix should be
inspected prior to interpreting formal uncertainties. Beyond the linearized Gaussian approximation, the same weighted
likelihood and optional prior define the full nonlinear posterior probability density for nonlinear uncertainty
quantification.

In orbit determination, alternative solutions obtained under different observation subsets, weighting schemes,
outlier-rejection criteria, or non-gravitational force models are routinely compared to quantify how each modeling
choice affects the fitted state and ephemeris predictions.

## See Also

- [Initial Orbit Determination](initial-orbit-determination.md): short-arc two-body initialization.
- [Weighting and Debiasing Models](weighting-and-debiasing-models.md): observation covariance and optical debiasing.
- [Outlier Rejection](outlier-rejection.md): iterative chi-square rejection and recovery.
- [Differential Correction (Guide)](../guides/run-differential-correction-from-an-initial-orbit.md) and
  [Inspecting Fit Results](../guides/inspect-differential-correction-results.md): worked fitting and covariance examples.
