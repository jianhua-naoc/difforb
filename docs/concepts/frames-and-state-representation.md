# Frames and State Representation

A Cartesian state vector specifies the position and velocity of a body at a given Barycentric Dynamical Time (TDB)
epoch within a defined celestial reference frame. The reference frame defines both the coordinate origin and the
orientation of the orthogonal axes.

This representation applies to planetary ephemeris states, propagated small-body trajectories, and observer states once
transformed into the Geocentric Celestial Reference System (GCRS) or another celestial reference frame. It does not
represent apparent place, astrometric place, or spherical coordinates such as right ascension and declination. Those
observable quantities are computed during astrometric reduction.

## Cartesian State Vectors

A complete Cartesian state specification consists of an epoch, a three-dimensional position vector, a three-dimensional
velocity vector, and a celestial reference frame. A reference frame is uniquely defined by its coordinate origin and
axis orientation.

Changing the origin (for example, between the Solar System Barycenter, the Sun, and the Earth) shifts the position and
velocity vectors. Changing the axis orientation (for example, between equatorial International Celestial Reference
System axes and ecliptic-of-J2000.0 axes) rotates them. A reference-frame transformation alters only the coordinate
representation and leaves the physical state and epoch unchanged.

## Supported Celestial Reference Frames

DiffOrb supports the following celestial reference frames:

| Reference frame | Origin | Axis orientation |
| --- | --- | --- |
| Barycentric Celestial Reference System (BCRS) | Solar System Barycenter | International Celestial Reference System (ICRS) axes |
| Geocentric Celestial Reference System (GCRS) | Earth center | ICRS axes |
| Heliocentric ICRS | Sun center | ICRS axes |
| Heliocentric J2000.0 mean-equator frame | Sun center | J2000.0 mean-equator axes |
| Heliocentric ecliptic-of-J2000.0 frame | Sun center | ICRS axes rotated about the \(x\)-axis by the fixed mean obliquity \(\varepsilon_0 = 84\,381.448''\), consistent with the JPL Horizons ecliptic-of-J2000.0 frame.[^horizons-frames][^horizons-api-eclip] |

## Units and State-Vector Convention

A dynamical state at a TDB epoch is expressed by the six-component Cartesian vector
\(\mathbf{y} = [\mathbf{r}, \mathbf{v}]^{\mathsf{T}} = [x, y, z, v_x, v_y, v_z]^{\mathsf{T}}\) together with its
associated reference frame. Position components are given in astronomical units (\(\mathrm{au}\)), and velocity
components are given in astronomical units per day (\(\mathrm{au}\,\mathrm{day}^{-1}\)).

## Distinction Between Geometric States and Observables

A Cartesian state vector is not an observed sky position. Apparent place, astrometric place, topocentric place, and
spherical coordinates (\(\alpha, \delta\)) incorporate additional physical and observational effects, including
observer topocentricity, light-time retardation, stellar aberration, gravitational light deflection, Earth rotation,
and atmospheric refraction.

DiffOrb maintains an explicit distinction between geometric states and observables. Geometric states represent
instantaneous coordinate positions and velocities at a TDB epoch. Optical and radar observation models then combine
target and observer states with physical corrections to compute predicted observables.

## Reference-Frame Transformations

A transformation between 2 celestial reference frames consists of at most 2 kinematic operations:

- An axis rotation transforms both position and velocity via an orthogonal rotation matrix.
- An origin translation shifts both position and velocity by the state vector of the new origin at the same epoch.

Origin translations require planetary ephemeris states. For example, transforming to a heliocentric frame requires the
barycentric state of the Sun, and transforming to a geocentric frame requires the barycentric state of the Earth.

Reference-frame transformations are purely kinematic transformations at a fixed TDB epoch. They neither alter the time
scale nor propagate the trajectory in time.

## Relation to Earth Rotation

The International Terrestrial Reference System (ITRS) is a body-fixed rotating terrestrial frame rather than a
quasi-inertial celestial reference frame.

The ITRS-to-GCRS transformation for terrestrial site coordinates depends on Terrestrial Time (TT), Universal Time 1
(UT1), Earth Orientation Parameters (EOP), polar motion, and Earth rotation. That formulation is described in
[Earth Rotation and Orientation Parameters](earth-rotation-and-orientation-parameters.md).

Once a terrestrial observing site has been transformed into GCRS, the resulting observer state follows the same
state-vector and reference-frame convention described here.

## Role in Astrodynamical Modeling

This state-vector convention is shared by planetary ephemerides, small-body orbit propagation, and observer-state
modeling. Once terrestrial or space-based observer coordinates are transformed into a celestial reference frame such as
GCRS or BCRS, they are used directly in light-time and astrometric reduction models.

## See Also

- [Time Scales and Epoch Storage](time-scales-and-epoch-storage.md): TDB epoch conventions.
- [Keplerian Elements](keplerian-elements.md): osculating elements in the heliocentric ecliptic-of-J2000.0 frame.
- [Earth Rotation and Orientation Parameters](earth-rotation-and-orientation-parameters.md): ITRS-to-GCRS terrestrial
  transformations.
- [States and Frame Transformations](../guides/build-and-transform-states.md) and
  [Ground and Space Sites](../guides/create-ground-and-space-sites.md): practical state and observer examples.

## References

[^horizons-frames]: NASA/JPL Solar System Dynamics. *Horizons System Manual*, "Reference Frames" and "Ecliptic of Standard Epoch (J2000 or B1950)." <https://ssd.jpl.nasa.gov/horizons/manual.html>
[^horizons-api-eclip]: NASA/JPL Solar System Dynamics. *Horizons API Documentation*, user-specified heliocentric ecliptic osculating elements and the ECLIP frame definition. <https://ssd-api.jpl.nasa.gov/doc/horizons.html>
