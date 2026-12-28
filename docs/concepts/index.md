# Concepts

The Concepts section presents the physical, mathematical, and statistical models implemented in DiffOrb, independent of
specific API syntax. These pages explain how DiffOrb represents epochs, celestial reference frames, Earth rotation,
light-time geometry, dynamical models, numerical integration, ephemeris products, optical error models, and orbit
determination.

## Time and Reference Systems

- [Time Scales and Epoch Storage](time-scales-and-epoch-storage.md): definitions and transformations among TT, UT1,
  UTC, TAI, and TDB.
- [Frames and State Representation](frames-and-state-representation.md): Cartesian state vectors and celestial
  reference frames.
- [Keplerian Elements](keplerian-elements.md): osculating orbital elements, units, epoch conventions, and Cartesian
  transformations.
- [Earth Rotation and Orientation Parameters](earth-rotation-and-orientation-parameters.md): the ITRS-to-GCRS
  Earth-rotation formulation, precession-nutation models, and observed IERS Earth Orientation Parameters.

## Dynamics and Ephemerides

- [Dynamical Models](dynamical-models.md): planetary-ephemeris perturbing bodies and gravitational and
  non-gravitational force models.
- [Numerical Integrators and Dense Trajectories](numerical-integrators-and-dense-trajectories.md): adaptive
  Gauss-Radau collocation integrators, double-double precision, and dense trajectories.
- [Light-Time Model](light-time-model.md): one-way optical light time, two-way radar light time, and radar Doppler
  shift.
- [Ephemeris Products](ephemeris-products.md): optical, radar, state-vector, osculating-element, apsides, and
  close-approach ephemerides.

## Observations and Orbit Determination

- [Weighting and Debiasing Models](weighting-and-debiasing-models.md): inverse-variance weighting and catalog-level
  and observatory-level optical debiasing.
- [Photocenter Correction](photocenter-correction.md): comet center-of-light offsets in optical astrometry.
- [Initial Orbit Determination](initial-orbit-determination.md): initial orbit determination from short-arc optical
  astrometry using the Double-r iteration method.
- [Differential Correction](differential-correction.md): two-stage orbit determination, O−C residuals, Gaussian priors,
  damped nonlinear least squares, and covariance analysis.
- [Outlier Rejection](outlier-rejection.md): iterative chi-square outlier rejection and recovery during differential
  correction.

## Where to Go Next

- [Guides](../guides/index.md): runnable task-oriented tutorials with real outputs.
- [Workflows](../workflows/index.md): end-to-end ephemeris generation and orbit-determination validations.
- [API](../api/index.md): complete class signatures, arguments, and return fields.
