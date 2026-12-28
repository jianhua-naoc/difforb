# Photocenter Correction

Optical comet astrometry can measure a photocenter (center of light) displaced from the center of mass of the
nucleus.[^farnocchia-2021] In DiffOrb, the propagated state represents the center of mass. A photocenter correction
modifies only the modeled optical emission position prior to the evaluation of right ascension and declination.

DiffOrb adopts the global single-parameter radial offset model \(S_0\) widely used in comet orbit
determination:[^yeomans-1994][^farnocchia-2021]

\[
\Delta \mathbf{r}_{\mathrm{pc}} = -S_0 \left(\frac{1\,\mathrm{au}}{r}\right)^2 \hat{\mathbf{r}}.
\]

Here \(S_0\) is the photocenter offset at \(1\,\mathrm{au}\) in \(\mathrm{km}\), \(r\) is the heliocentric distance in
\(\mathrm{au}\), and \(\hat{\mathbf{r}}\) is the antisolar heliocentric unit vector pointing from the Sun to the
comet. A positive \(S_0\) displaces the modeled photocenter toward the Sun (sunward) along the comet-Sun line, matching
the sign convention of \(S_0\) reported in the JPL Small-Body Database (SBDB) comet orbit solutions.[^jpl-sbdb-s0]

The correction applies solely to optical right ascension and declination. It does not alter the propagated trajectory,
force model, or radar delay and radar Doppler shift predictions. Therefore, \(S_0\) is an optical observation-model
parameter rather than a dynamical acceleration parameter.

## See Also

- [Light-Time Model](light-time-model.md): one-way optical light-time reduction.
- [Differential Correction](differential-correction.md): joint estimation of orbital and observation-model parameters.
- [Comet Photocenter Offset](../guides/estimate-comet-photocenter-offset.md): worked example of estimating \(S_0\).

## References

[^farnocchia-2021]: Farnocchia, D., Bellerose, J., Bhaskaran, S., Micheli, M., & Weryk, R. (2021). *High-fidelity
comet 67P ephemeris and predictions based on Rosetta data*. Icarus, 358, 114276.
<https://doi.org/10.1016/j.icarus.2020.114276>
[^yeomans-1994]: Yeomans, D. K. (1994). *A review of comets and nongravitational forces*. In A. Milani, M. di
Martino, & A. Cellino (eds.), *Asteroids, Comets, Meteors 1993*, IAU Symposium, Vol. 160, 241-254.
<https://doi.org/10.1017/S007418090004657X>
[^jpl-sbdb-s0]: NASA/JPL Solar System Dynamics. *Small-Body Database (SBDB) Documentation*, listing the photocenter
offset parameter \(S_0\) and its formal uncertainty \(\sigma_{S_0}\) among small-body orbit model parameters.
<https://ssd-api.jpl.nasa.gov/doc/sbdb.html> and <https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html>
