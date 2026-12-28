# Dynamical Models

DiffOrb propagates a target small body in the Barycentric Celestial Reference System (BCRS) as a function of
Barycentric Dynamical Time (TDB). The dynamical model specifies the total barycentric acceleration vector evaluated
during numerical propagation.

## Equations of Motion

DiffOrb integrates only the equations of motion of the target small body. The Sun, major planets, Moon, Pluto, and
massive perturbing asteroids are not integrated simultaneously. Instead, their states are evaluated from precomputed
planetary and asteroid ephemerides in SPK format.

## Perturbing-Body Ephemerides

Perturbing-body states may be supplied by one or more SPK ephemeris kernels whose segments are referenced to different
coordinate origins. Relative state vectors along connected ephemeris segments are combined to evaluate each perturbing
body with respect to the Solar System Barycenter (SSB).

Many JPL Development Ephemeris (DE) and asteroid SPK kernels store Chebyshev polynomial coefficients for position.
Position is evaluated at the requested TDB epoch, and velocity and acceleration are obtained from the same polynomial
representation. This procedure ensures mathematical consistency among the interpolated position, velocity, and
acceleration vectors.

## Gravitational Terms

DiffOrb supports additive gravitational acceleration terms.[^urban]

- Newtonian point-mass gravitation represents the inverse-square gravitational acceleration produced by selected
  perturbing bodies.
- Parameterized post-Newtonian (PPN) point-mass gravitation incorporates the first-order general relativistic
  correction for Solar System dynamics.
- The second zonal harmonic (\(J_2\)) models the leading oblateness perturbation of the Sun or Earth.

Newtonian and PPN gravitational formulations can be assigned independently to individual perturbing bodies. Standard
high-precision dynamical models apply the PPN formulation to the Sun and major planets and Newtonian point-mass
gravitation to selected massive asteroids.

## Non-Gravitational Terms

For small bodies, DiffOrb adopts empirical non-gravitational acceleration models for cometary outgassing, the Yarkovsky
effect, and direct solar radiation pressure.[^marsden][^yarkovsky][^radiation] These models share a single heliocentric
radial-transverse-normal (RTN) formulation:

\[
\mathbf{a}_{\mathrm{ng}} =
g(r)\left(A_1 \hat{\mathbf{r}} + A_2 \hat{\mathbf{t}} + A_3 \hat{\mathbf{n}}\right).
\]

Here \(r\) is the heliocentric distance. The unit vectors \(\hat{\mathbf{r}}\), \(\hat{\mathbf{t}}\), and
\(\hat{\mathbf{n}}\) denote the orbital radial, transverse, and normal directions. The parameters \(A_i\)
(\(i = 1, 2, 3\)) are acceleration scale parameters in \(\mathrm{au}\,\mathrm{day}^{-2}\), where \(A_1\) is radial,
\(A_2\) is transverse, and \(A_3\) is normal. The function \(g(r)\) is a heliocentric-distance law normalized to
\(g(1\,\mathrm{au}) = 1\).

For cometary outgassing, DiffOrb uses the Marsden cometary outgassing model.[^marsden] In this model, \(g(r)\)
represents the sublimation rate as a function of heliocentric distance. The standard law corresponds to water-ice
sublimation, and its shape parameters can be modified to represent sublimation of other volatile or refractory species,
such as sodium or forsterite.[^sekanina-2015][^sekanina-2014]

An optional time lag \(\mathrm{DT}\), expressed in TDB days, introduces perihelion asymmetry into the outgassing law:

\[
\mathbf{a}_{\mathrm{ng}}(t) =
g\!\left(\widetilde r(t-\mathrm{DT})\right)
\left(A_1\hat{\mathbf r}(t)+A_2\hat{\mathbf t}(t)+A_3\hat{\mathbf n}(t)\right).
\]

Here \(\widetilde r\) is evaluated by propagating the current heliocentric state along its osculating two-body orbit
under solar point-mass gravitation. The RTN basis vectors are evaluated at the current epoch \(t\). A positive value of
\(\mathrm{DT}\) delays the peak outgassing activity until after perihelion. Setting \(\mathrm{DT} = 0\) recovers the
symmetric model.[^sitarski-1994] The lag \(\mathrm{DT}\) can be held fixed or estimated jointly with the
non-gravitational acceleration parameters and the orbital state. See
[Non-Gravitational Parameters](../guides/estimate-nongravitational-parameters-in-differential-correction.md#5-fix-or-estimate-the-outgassing-lag-dt).

By adopting the inverse-square distance law

\[
g(r) = \left(\frac{1\,\mathrm{au}}{r}\right)^2,
\]

the same RTN form represents the Yarkovsky effect as the purely transverse acceleration \(A_2 g(r)\) and direct solar
radiation pressure as the purely radial acceleration \(A_1 g(r)\).[^farnocchia-2013]

These formulations are empirical acceleration models for orbit determination. They are not complete thermophysical or
gas-dynamic models of outgassing, thermal emission, or surface scattering.

## Separation from Observables and Numerical Integrators

The dynamical model defines only the equations of motion and does not specify observable quantities. Optical and radar
observable models combine the propagated target trajectory with observer states and relativistic light-time
corrections separately. Likewise, the choice of numerical integration scheme is independent of the force model.

## See Also

- [Numerical Integrators and Dense Trajectories](numerical-integrators-and-dense-trajectories.md): adaptive integration
  of the equations of motion.
- [Light-Time Model](light-time-model.md): optical and radar signal-propagation delays.
- [Force Models and Dynamic Systems](../guides/configure-force-models-and-dynamic-systems.md): practical force-model
  configuration.

## References

[^urban]: Urban, S. E., & Seidelmann, P. K. (eds.). *Explanatory Supplement to the Astronomical Almanac*, especially
the sections on Solar System equations of motion.
[^marsden]: Marsden, B. G., Sekanina, Z., & Yeomans, D. K. (1973). *Comets and nongravitational forces. V*. The
Astronomical Journal, 78, 211-225. <https://doi.org/10.1086/111402>
[^sitarski-1994]: Sitarski, G. (1994). *On the Perihelion Asymmetry for Investigations of the Nongravitational
Motion of Comets*. Acta Astronomica, 44, 91-98. <https://acta.astrouw.edu.pl/Vol44/n1/pap_44_1_8.pdf>
[^yarkovsky]: Vokrouhlicky, D., Bottke, W. F., Chesley, S. R., Scheeres, D. J., & Statler, T. S. (2015). *The
Yarkovsky and YORP Effects*. In P. Michel, F. DeMeo, & W. Bottke (eds.), *Asteroids IV*, 509-531.
<https://doi.org/10.2458/azu_uapress_9780816532131-ch027>
[^radiation]: Vokrouhlicky, D., & Milani, A. (2000). *Direct solar radiation pressure on the orbits of small
near-Earth asteroids: observable effects?* Astronomy and Astrophysics, 362, 746-755.
[^sekanina-2015]: Sekanina, Z., & Kracht, R. (2015). *Strong Erosion-Driven Nongravitational Effects in Orbital
Motions of the Kreutz Sungrazing System's Dwarf Comets*. The Astrophysical Journal, 801, 135.
<https://doi.org/10.1088/0004-637X/801/2/135>
[^sekanina-2014]: Sekanina, Z., & Kracht, R. (2014). *Disintegration of Comet C/2012 S1 (ISON) Shortly Before
Perihelion: Evidence from Independent Data Sets*. arXiv. <https://doi.org/10.48550/arXiv.1404.5968>
[^farnocchia-2013]: Farnocchia, D., Chesley, S. R., Vokrouhlicky, D., Milani, A., Spoto, F., & Bottke, W. F. (2013).
*Near Earth Asteroids with measurable Yarkovsky effect*. Icarus, 224(1), 1-13.
<https://doi.org/10.1016/j.icarus.2013.02.004>
