# Guides

Guides walk through DiffOrb tasks one focused step at a time, with runnable Python examples and real outputs covering
time systems, reference frames, force models, numerical propagation, ephemerides, observation data, and orbit
determination.

Read [Concepts](../concepts/index.md) for the physical and mathematical models behind these tasks, and
[Workflows](../workflows/index.md) for full end-to-end pipelines.

## Time and Earth Orientation

- [Earth Orientation Data (EOP)](configure-earth-orientation-data.md): check local EOP coverage, refresh the IERS file,
  and verify interpolated EOP values at one modern epoch.
- [Time Objects and Scales](work-with-time-objects-and-scales.md): construct `Time` objects, convert among `UTC`,
  `TAI`, `TT`, `UT1`, and geocentric or topocentric `TDB`, format strings, batch epochs, and shift by SI intervals.
- [Earth Rotation Matrices](get-earth-rotation-quantities-and-matrices.md): read polar-motion coordinates, celestial
  pole offsets, `ERA`, and CIO-based and equinox-based rotation matrices from `Time`.

## States, Elements, and Sites

- [States and Frame Transformations](build-and-transform-states.md): construct scalar and batched `State` objects and
  convert among `BCRS`, `HELIO_ECLIP_J2000`, `HELIO_ICRS`, and `GCRS`.
- [Keplerian Elements](create-and-convert-keplerian-elements.md): construct `KepElement` from classical parameters,
  convert to `HELIO_ECLIP_J2000`, and recover osculating elements.
- [Ground and Space Sites](create-ground-and-space-sites.md): construct fixed ground, roving ground, and space-based
  `Site` objects and evaluate them in `GCRS`.

## Dynamics and Propagation

- [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md): register SPK kernels, query major-body
  states in `BCRS` and `HELIO_ICRS`, and restrict memory with `load_window`.
- [SmallBody Initialization](create-a-smallbody-from-state-or-elements.md): initialize `SmallBody` from a Cartesian
  `State` or `KepElement` and verify canonical `BCRS` storage.
- [Force Models and Dynamic Systems](configure-force-models-and-dynamic-systems.md): build the standard or extended
  dynamical system or compose a custom `ForceModel` with gravitational and non-gravitational terms.
- [Adaptive Gauss-Radau Integrator](configure-gauss-radau-integrator.md): choose collocation order, double precision
  (`"f64"`) or double-double precision (`"d64"`), step-size control mode, and buffer capacity.
- [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md): propagate a
  `SmallBody`, verify trajectory coverage, and sample interpolated `BCRS` states.

## Ephemeris Products

- [Optical and Vector Ephemerides](get-optical-outputs-in-observer-and-vector-modes.md): compute optical astrometric
  and apparent sky coordinates with optional atmospheric refraction alongside state vector tables.
- [Planetary Radar Ephemerides](get-radar-outputs-in-monostatic-and-bistatic-geometry.md): compute monostatic and
  bistatic radar delay, Doppler shift, and transmit-epoch pointing for **2025 BC10**.
- [Elements, Apsides, and Close Approaches](elements-apsides-and-close-approaches.md): extract osculating-element
  tables and locate perihelion passages and planetary close approaches from a dense trajectory.

## Observation Data

- [Loading and Filtering Observations](load-observations.md): download optical and radar observation data from MPC
  and JPL, save and reload local ADES `.psv` files, inspect `indices`, and filter, group, combine, or replace observations.
- [Observation Weighting](choose-and-override-observation-weights.md): compare `VFCC17`, `ADES`, and comet weighting
  policies and apply per-observation overrides with `InteractiveWeightPolicy`.
- [Optical Debiasing](inspect-optical-debias-corrections.md): evaluate catalog-level (`EgglDebiasPolicy`) and
  observatory-level (`ObservatoryDebiasPolicy`) debiasing and isolate individual components.

## Orbit Determination

- [Initial Orbit Determination](solve-initial-orbit-from-optical-observations.md): compute a Double-r initial orbit
  with `OrbitEstimator.iod(...)` and inspect `IODResult`.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): configure `OrbitEstimator`, run
  explicit or automatic staged `fit(...)` with `LevenbergMarquardt`, choose `epoch` and `orbit_representation`, and
  compile the solver loop with `solver_jit=True`.
- [Inspecting Fit Results](inspect-differential-correction-results.md): check `fit.history` and covariance health, read
  formal and posterior uncertainties, and propagate fitted orbits to ephemerides.
- [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md): filter `fit.residuals`, aggregate
  observatory and tracklet statistics, and evaluate newly arrived observations.
- [Outlier Rejection](configure-outlier-rejection-for-orbit-determination.md): configure immutable
  `CarpinoOutlierPolicy` thresholds, manual `force_outliers` and `force_inliers` overrides, and single-fit overrides.
- [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md): estimate Marsden or
  Yarkovsky non-gravitational parameters jointly with the orbit.
- [Comet Photocenter Offset](estimate-comet-photocenter-offset.md): estimate a global optical `S0` photocenter offset
  with `OrbitEstimator`.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): compute alternative fits with
  `fit.refit(...)`, compare states and future ephemerides with `OrbitComparison`, and evaluate solutions on held-out
  observations.
- [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md): regularize parameters with
  `GaussianPrior`, run sequential updates with `fit.prior(...)`, and export `OrbitPosterior` for gradient-based
  sampling.

## Vectorization

- [Batch Inputs and Grid Evaluation](use-batch-inputs-across-difforb-apis.md): understand DiffOrb PyTree shapes and
  `batch_shared` metadata, build batched objects, slice rows, and choose point-wise or grid evaluation.

## Where to Go Next

- [Concepts](../concepts/index.md): physical and mathematical models behind each task.
- [Workflows](../workflows/index.md): end-to-end ephemeris and orbit-determination pipelines.
- [API](../api/index.md): exact class signatures and return fields.
