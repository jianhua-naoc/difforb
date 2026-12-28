# Numerical Integrators and Dense Trajectories

DiffOrb propagates a small-body orbit by integrating the second-order equations of motion

\[
\ddot{\boldsymbol{r}} = \boldsymbol{a}(\boldsymbol{r}, \dot{\boldsymbol{r}}, t)
\]

in Barycentric Celestial Reference System (BCRS) Cartesian coordinates as a function of Barycentric Dynamical Time
(TDB). Integration proceeds forward and backward from the reference epoch using accelerations supplied by the dynamical
model.

## Adaptive Gauss-Radau Integrator

DiffOrb uses an adaptive, arbitrary-odd-order, dual-precision Gauss-Radau collocation integrator (denoted GR-\(N\),
where \(N = 2m + 1 \ge 7\) is the collocation order), based on Everhart's formulation and the IAS15
scheme.[^everhart][^rein-spiegel] Over each integration step, the acceleration is approximated by an interpolating
polynomial sampled at Gauss-Radau collocation nodes. This formulation integrates the second-order orbital equations
directly without reducing them to a first-order system. Higher odd collocation orders reduce local truncation error and
permit longer step sizes along smooth orbital arcs.

Adaptive step-size control estimates the local truncation error from the highest-order term of the collocation
polynomial.[^rein-spiegel][^pham-2024] The integrator shortens steps near perihelion passages and close planetary
encounters and lengthens them in regions of weak gravitational perturbation.

## Double Precision and Double-Double Arithmetic

High-order collocation and adaptive step-size control limit truncation error. In contrast, finite floating-point
precision introduces roundoff error. DiffOrb supports both standard IEEE 754 double precision and extended
double-double arithmetic to control roundoff accumulation.

Standard IEEE 754 double precision (binary64) provides a 53-bit significand, corresponding to roughly 15 to 17 decimal
digits and a machine epsilon of \(\epsilon \approx 2.2 \times 10^{-16}\). Following the IAS15 formulation, state
updates and collocation coefficient accumulations in binary64 use Kahan compensated summation to prevent systematic
roundoff drift.[^rein-spiegel] At 15th order in binary64 (GR15), the integrator reproduces the standard IAS15 scheme
and is sufficient for most routine small-body orbit propagations and orbit determinations.

Over multi-decade integrations, chaotic orbits, or repeated close planetary encounters, binary64 roundoff error can
still exceed truncation error. Under these conditions, increasing the collocation order beyond GR15 cannot lower the
total error below the binary64 roundoff floor.

To suppress roundoff error further without relying on hardware quadruple precision, DiffOrb supports double-double
arithmetic based on error-free transformations.[^dekker] Each real scalar \(x\) is represented as an unevaluated sum of
2 binary64 numbers:

\[
x = x_{\mathrm{hi}} + x_{\mathrm{lo}}, \qquad |x_{\mathrm{lo}}| \le \tfrac{1}{2}\,\mathrm{ulp}(x_{\mathrm{hi}}).
\]

This representation provides an effective 106-bit significand, corresponding to roughly 31 to 32 decimal digits and an
effective machine epsilon of \(\epsilon \approx 5 \times 10^{-32}\). In double-double arithmetic, state propagation,
force-model evaluation, planetary ephemeris evaluation, and variational derivatives all operate at 106-bit significand
precision. Higher odd collocation orders (such as GR19, GR23, or GR27) and tighter step tolerances can then reduce both
truncation error and roundoff error far below the binary64 floor, at higher computational cost per step.

## Dense Trajectories

Each accepted integration step retains its internal collocation polynomial, producing a continuous dense trajectory over
the solved time span. Evaluating the polynomial for the enclosing step provides barycentric position and velocity at any
intermediate epoch with accuracy consistent with the integration order.

Astrometric reduction and ephemeris generation require target states at epochs that do not coincide with integration
step boundaries. Light-time iteration repeatedly queries trial optical emission epochs and radar bounce epochs, while
ephemeris tables sample arbitrary observer epochs. Evaluating the dense trajectory supplies these intermediate states
from a single propagation pass without re-integrating the equations of motion.

## See Also

- [Dynamical Models](dynamical-models.md): gravitational and non-gravitational accelerations integrated during
  propagation.
- [Light-Time Model](light-time-model.md): optical emission and radar bounce epochs evaluated on the dense trajectory.
- [Adaptive Gauss-Radau Integrator](../guides/configure-gauss-radau-integrator.md) and
  [Orbit Propagation and Dense Trajectories](../guides/propagate-a-smallbody-and-evaluate-dense-trajectories.md):
  practical integrator and propagation examples.

## References

[^everhart]: Everhart, E. (1985). *An efficient integrator that uses Gauss-Radau spacings*. In A. Carusi & G. B.
Valsecchi (eds.), *Dynamics of Comets: Their Origin and Evolution*, IAU Colloquium 83, 185-202.
[^rein-spiegel]: Rein, H., & Spiegel, D. S. (2015). *IAS15: A fast, adaptive, high-order integrator for gravitational
dynamics, accurate to machine precision over a billion orbits*. Monthly Notices of the Royal Astronomical Society,
446(2), 1424-1437. <https://doi.org/10.1093/mnras/stu2164>
[^pham-2024]: Pham, D., Rein, H., & Spiegel, D. S. (2024). *A new step-size control criterion for the IAS15
integrator*. Monthly Notices of the Royal Astronomical Society, 528(2), 2055-2065.
<https://doi.org/10.1093/mnras/stae168>
[^dekker]: Dekker, T. J. (1971). *A floating-point technique for extending the available precision*. Numerische
Mathematik, 18(3), 224-242. <https://doi.org/10.1007/BF01397083>
