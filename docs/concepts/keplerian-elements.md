# Keplerian Elements

Osculating Keplerian elements provide an alternative parameterization of an orbital state at a single Barycentric
Dynamical Time (TDB) epoch. They define the instantaneous two-body conic section tangent to the perturbed trajectory at
that epoch rather than a propagated trajectory or a substitute for Cartesian state vectors.

Osculating elements are standard for orbital catalogs, ephemeris queries such as JPL Horizons, initial orbit tables,
and post-fit orbital summaries. In contrast, numerical orbit integration, observer geometry, and celestial
reference-frame transformations are formulated in Cartesian coordinates.

## Element Parameterization

An osculating element set at a TDB epoch \(t\) is parameterized by 6 orbital elements:

| Symbol | Quantity | Unit |
| --- | --- | --- |
| \(t\) | Osculating epoch | TDB |
| \(p\) | Semi-latus rectum | \(\mathrm{au}\) |
| \(e\) | Eccentricity | dimensionless |
| \(i\) | Inclination | \(\mathrm{rad}\) |
| \(\Omega\) | Longitude of the ascending node | \(\mathrm{rad}\) |
| \(\omega\) | Argument of perihelion | \(\mathrm{rad}\) |
| \(M\) | Mean anomaly | \(\mathrm{rad}\) |

DiffOrb parameterizes orbital size by the semi-latus rectum \(p\) rather than the semi-major axis \(a\). For
non-parabolic orbits, the 2 quantities are related by \(p = a(1 - e^2)\). Unlike \(a\), which diverges at \(e = 1\),
the semi-latus rectum remains finite for elliptic (\(e < 1\)), parabolic (\(e = 1\)), and hyperbolic (\(e > 1\))
trajectories. All angular elements (\(i, \Omega, \omega, M\)) are represented internally in radians.

## Reference Frame and Transformation Conventions

Osculating Keplerian elements in DiffOrb are defined at a TDB epoch in the heliocentric ecliptic-of-J2000.0 reference
frame using the solar gravitational parameter \(\mu_\odot\). Cartesian positions are expressed in \(\mathrm{au}\) and
velocities in \(\mathrm{au}\,\mathrm{day}^{-1}\).

Transforming between osculating elements and a Cartesian state in another celestial reference frame (such as BCRS or
GCRS) requires an intermediate frame transformation to or from the heliocentric ecliptic-of-J2000.0 frame using
planetary ephemeris states of the Sun or Earth at the osculating epoch.

## Osculating Elements and Perturbed Trajectories

Osculating elements represent an instantaneous heliocentric two-body orbit at a single epoch. Under planetary and
non-gravitational perturbations, the osculating elements vary continuously with time. Therefore, an element set does not
by itself represent a propagated trajectory.

Full \(N\)-body propagation in DiffOrb is carried out in BCRS Cartesian coordinates. Initializing a perturbed
integration from osculating elements therefore involves 2 transformations: the conversion from osculating elements to
a heliocentric ecliptic-of-J2000.0 Cartesian state, followed by the transformation from heliocentric ecliptic-of-J2000.0
to BCRS using the barycentric state of the Sun at the osculating epoch.

## Derived Two-Body Quantities

From an osculating element set and the solar gravitational parameter \(\mu_\odot\), standard two-body quantities can be
derived:

- The semi-major axis \(a = p / (1 - e^2)\) for non-parabolic orbits (diverging as \(e \to 1\)).
- The true anomaly \(\nu\), obtained by solving the elliptic, parabolic, or hyperbolic form of Kepler's equation.
- The two-body orbital period \(P = 2\pi\sqrt{a^3 / \mu_\odot}\) for elliptic orbits (\(e < 1\)).
- The epoch of perihelion passage \(T_p\) for elliptic orbits.

## Coordinate Singularities

Classical Keplerian angles are singular or poorly conditioned for certain orbital geometries. Near zero inclination
(\(i \to 0\)), the longitude of the ascending node \(\Omega\) is ill-defined. Near zero eccentricity (\(e \to 0\)), the
argument of perihelion \(\omega\) and the anomaly are not individually well-defined. Under such near-singular
geometries, round-trip transformations preserve the physical Cartesian state, while individual angular elements can be
numerically sensitive or convention-dependent.

Classical Keplerian elements are appropriate for orbital catalogs and two-body characterization. For near-circular,
near-equatorial, or near-parabolic trajectories, as well as dynamical propagation and astrometric geometry, Cartesian
state vectors avoid coordinate singularities.

## See Also

- [Frames and State Representation](frames-and-state-representation.md): Cartesian state-vector conventions.
- [Keplerian Elements (Guide)](../guides/create-and-convert-keplerian-elements.md) and
  [SmallBody Initialization](../guides/create-a-smallbody-from-state-or-elements.md): practical element conversions.
