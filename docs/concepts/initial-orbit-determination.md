# Initial Orbit Determination

Initial orbit determination (IOD) provides an initial two-body orbit over a short observational arc for full-force
differential correction. It serves as a starting approximation rather than determining final orbital covariance,
final observation weights, radar incorporation, or outlier classification.

## Two-Body Boundary-Value Formulation

DiffOrb performs IOD from optical astrometry. The method selects a short optical arc and samples ordered triplets of
observations. Each triplet defines one candidate two-body orbit.

The candidate with the smallest root-mean-square (RMS) angular residuals is selected as the initial orbit for
differential correction.

## Double-r Iteration

The IOD stage uses the Double-\(r\) iteration method.[^escobal][^vallado]

A triplet consists of 3 ordered epochs, denoted \(t_1\), \(t_2\), and \(t_3\). The observed right ascension and
declination values define 3 unit line-of-sight directions from the observer. However, they do not directly provide
the topocentric distance along each direction.

The iteration adjusts 2 unknown topocentric distances, namely the distance \(\rho_1\) at \(t_1\) and the distance
\(\rho_3\) at \(t_3\). Together with the observer positions, these 2 distances fix the heliocentric positions of the
target at the 2 endpoints. The 2 endpoint positions and the elapsed time define a two-body Lambert boundary-value
problem. Its solution predicts the target position and line-of-sight direction at the middle epoch \(t_2\). The angular
discrepancy at \(t_2\) provides the residual condition used to update the trial distances iteratively until the computed
and observed directions converge.

## Candidate Selection

A single triplet can be sensitive to measurement noise or unfavorable viewing geometry. Therefore, multiple candidate
triplets are sampled over the selected short arc, and a candidate two-body orbit is computed for each triplet. The
resulting angular residuals are compared, and the best-fitting candidate is retained.

## See Also

- [Differential Correction](differential-correction.md): full-force refinement of the initial orbit.
- [Light-Time Model](light-time-model.md): one-way optical light-time reduction.
- [Initial Orbit Determination (Guide)](../guides/solve-initial-orbit-from-optical-observations.md): worked Double-r
  example.

## References

[^escobal]: Escobal, P. R. (1965). *Methods of Orbit Determination*. New York: John Wiley & Sons.
[^vallado]: Vallado, D. A. (2022). *Fundamentals of Astrodynamics and Applications* (5th ed.). Microcosm Press.
