# Weighting and Debiasing Models

Observation weighting and optical debiasing are distinct procedures in orbit determination. Debiasing
corrects systematic positional and timing biases in optical astrometry. Weighting assigns statistical uncertainties that
determine the relative contribution of each residual to the weighted least-squares objective.

## Debiasing Versus Weighting

Debiasing removes known systematic biases from optical astrometry by applying catalog-level and observatory-level
corrections to the reported coordinates and timestamps prior to residual evaluation.

Weighting characterizes the random measurement uncertainty without altering the observed coordinates. It defines the
inverse-variance weight matrix used in weighted least-squares estimation.

## Weighting Model

For a scalar residual with adopted \(1\sigma\) uncertainty \(\sigma\), the statistical weight is:

\[
w = \frac{1}{\sigma^2}.
\]

Observations with smaller adopted uncertainties therefore receive larger statistical weights in the fit.

Planetary radar observations normally include observer-reported uncertainties, which are adopted directly. Optical
observations are more heterogeneous. The Astrometry Data Exchange Standard (ADES) format supports explicit
astrometric uncertainties. However, those entries are optional, and the legacy MPC 80-column (MPC1992) format does not
include formal uncertainties.

Optical observation weights are assigned from 3 sources:

- The statistical astrometric error model of Vereš et al. (2017), commonly denoted VFCC17.[^veres]
- Formal astrometric uncertainties reported with the observations.
- Explicitly specified observation weights.

## Debiasing Model

Debiasing applies only to optical astrometry. DiffOrb separates optical debiasing into 2 additive layers:
catalog-level debiasing and observatory-level debiasing.

### Catalog-Level Debiasing

Catalog-level debiasing corrects systematic positional and proper-motion biases associated with the reference star
catalog used in the astrometric reduction. DiffOrb adopts the catalog-level debiasing model of Eggl et al.
(2020).[^eggl] The correction depends on observation epoch, reference star catalog, and sky position, and is applied
equally to all observatories reduced with a given catalog prior to computing the optical O−C residuals.

### Observatory-Level Debiasing

Catalog-level debiasing cannot remove observatory-specific biases that arise from unpropagated stellar proper motions,
uncorrected atmospheric dispersion, clock or timestamp reporting offsets, or instrumental offsets. DiffOrb therefore
also provides an observatory-level debiasing model calibrated directly from asteroid astrometric residuals. The
observatory-level bias vector \(\Delta\boldsymbol{\theta} = (\Delta\alpha^*, \Delta\delta)\), with
\(\Delta\alpha^* = \Delta\alpha\cos\delta\), is expressed as the sum of 4 terms:

\[
\Delta\boldsymbol{\theta}
= \Delta\boldsymbol{\theta}_{\mathrm{sky}}
+ \Delta\boldsymbol{\theta}_{\mathrm{DCR}}
+ \Delta\boldsymbol{\theta}_{\mathrm{time}}
+ \Delta\boldsymbol{\theta}_{\mathrm{offset}}.
\]

- **First-order vector spherical harmonic (VSH) terms with linear time variation (\(\Delta\boldsymbol{\theta}_{\mathrm{sky}}\)):**
  represent large-scale sky-position variations and linear drifts over time for each observatory-catalog group using
  degree-1 glide and rotation vectors.
- **Atmospheric differential chromatic refraction (\(\Delta\boldsymbol{\theta}_{\mathrm{DCR}}\)):** models the
  zenith-directed shift \(k_{\mathrm{DCR}}\tan z\,(\sin q, \cos q)\) for each observatory-filter group, where \(z\)
  is the zenith angle and \(q\) is the parallactic angle.
- **Timing offsets (\(\Delta\boldsymbol{\theta}_{\mathrm{time}}\)):** represent an offset
  \(\Delta t = t_{\mathrm{rep}} - t_{\mathrm{true}}\) between the reported timestamp and the true exposure midpoint,
  producing an along-track positional shift \(-\Delta t\,\mathbf{v}\) proportional to the plane-of-sky velocity
  \(\mathbf{v}\). To avoid over-correcting fast-moving targets with shorter exposures, timing offsets are applied only
  within calibrated sky-motion rate and induced angular-shift bounds.
- **Piecewise-constant offsets (\(\Delta\boldsymbol{\theta}_{\mathrm{offset}}\)):** model constant mean biases and
  step changes over time within each observatory-catalog group.

The catalog-level and observatory-level debiasing models can be applied individually or summed additively prior to
evaluating optical O−C residuals.

## Role in Differential Correction and Outlier Rejection

Debiased optical observations and adopted uncertainties are combined in differential correction. The O−C residuals are
evaluated from the debiased coordinates and epochs, and the weighted least-squares objective incorporates the adopted
measurement covariance.

Outlier rejection also depends on the adopted weights, since each residual is tested relative to its adopted error
covariance and the propagated orbit uncertainty.

## See Also

- [Differential Correction](differential-correction.md): weighted least-squares objective.
- [Outlier Rejection](outlier-rejection.md): role of observation weights in chi-square outlier rejection.
- [Observation Weighting](../guides/choose-and-override-observation-weights.md) and
  [Optical Debiasing](../guides/inspect-optical-debias-corrections.md): practical weighting and debiasing examples.

## References

[^veres]: Vereš, P., Farnocchia, D., Chesley, S. R., & Chamberlin, A. B. (2017). *Statistical analysis of astrometric
errors for the most productive asteroid surveys*. Icarus, 296, 139-149.
[^eggl]: Eggl, S., Farnocchia, D., Chamberlin, A. B., & Chesley, S. R. (2020). *Star catalog position and proper motion
corrections in asteroid astrometry II: The Gaia era*. Icarus, 339, 113596.
