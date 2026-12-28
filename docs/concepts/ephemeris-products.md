# Ephemeris Products

DiffOrb computes ephemeris tables either from a fitted orbit solution or from a specified initial state. All ephemeris
types follow a unified procedure in which the target trajectory is numerically propagated once and all requested
observables or geometric quantities are evaluated from that single dense trajectory.

## Ephemeris Types

DiffOrb provides 6 categories of ephemeris output:

- Optical ephemerides provide right ascension, declination, topocentric horizon coordinates, heliocentric and
  topocentric distances, phase angle, solar elongation, and modeled apparent magnitude.
- Radar ephemerides provide two-way radar delay, radar Doppler shift, range, range rate, and transmitter
  and receiver pointing angles.
- State-vector tables provide relative target-observer Cartesian position and velocity vectors.
- Osculating-element tables provide osculating orbital elements at the requested epochs.
- Apsides tables list the epochs and distances of periapsis and apoapsis passages.
- Close-approach tables list epochs of minimum separation, minimum distances, and relative velocities.

## Correction Levels

Relative state vectors are defined at 3 correction levels:

- For a geometric vector, target and observer states are evaluated simultaneously at the receive epoch with no
  light-time correction.
- For an astrometric vector, the one-way light-time equation is solved. The observer state is evaluated at the
  receive epoch, and the target state is evaluated at the retarded emission epoch. Relativistic Shapiro delay can be
  included in the light-time solution.[^shapiro]
- An apparent vector is obtained from the astrometric vector by applying stellar aberration.[^urban]

Optical ephemerides provide astrometric and apparent sky positions. Geometric sky positions without light-time
correction are omitted, since they do not correspond to physically realizable optical observables.

Apparent optical places include additional corrections beyond apparent state vectors. They incorporate gravitational
light deflection by the Sun, stellar aberration, transformation to the true equator and equinox of date, and optional
atmospheric refraction for ground-based observers.[^urban]

## Relation to JPL Horizons

One reference-frame convention is important for direct comparisons with JPL Horizons. Earth-based apparent right
ascension and declination in DiffOrb use the modern true-equator-of-date transformation described in
[Earth Rotation and Orientation Parameters](earth-rotation-and-orientation-parameters.md). In contrast, JPL Horizons uses
the legacy IAU 1976/1980 true-of-date system by default for Earth-based apparent coordinates. The origin of right
ascension in that legacy system is offset by approximately \(53\,\mathrm{mas}\) from the modern IAU 2006/2000A true
equinox of date.[^horizons]

## See Also

- [Numerical Integrators and Dense Trajectories](numerical-integrators-and-dense-trajectories.md): dense trajectory
  interpolation shared by all ephemeris types.
- [Light-Time Model](light-time-model.md): one-way optical and two-way radar light-time formulations.
- [Photocenter Correction](photocenter-correction.md): comet center-of-light offsets in optical observations.
- [Ephemeris Products Workflow](../workflows/ephemeris-products-workflow.md): end-to-end ephemeris pipeline.

## References

[^shapiro]: Shapiro, I. I. (1964). *Fourth Test of General Relativity*. Physical Review Letters, 13(26), 789-791.
<https://doi.org/10.1103/PhysRevLett.13.789>
[^urban]: Urban, S. E., & Seidelmann, P. K. (eds.). *Explanatory Supplement to the Astronomical Almanac*, especially
the chapters on astrometric and apparent place, relativity, and tropospheric delay.
[^horizons]: JPL Solar System Dynamics. *Horizons System Manual*, especially the sections on Earth true equator and
equinox of date, apparent right ascension and declination, and the documented \(-53\,\mathrm{mas}\) offset between
the legacy IAU 1976/1980 and modern IAU 2006/2000A true-equinox-of-date right-ascension origins.
<https://ssd.jpl.nasa.gov/horizons/manual.html>
