# Differential Correction

Differential correction refines an initial orbit by minimizing weighted optical and radar residuals through weighted
nonlinear least squares. In DiffOrb, the fitting interface centers on 2 immutable objects: `OrbitEstimator` (holding the
dynamical model, integrator, weighting policy, optical debiasing policy, outlier policy, orbit representation, and
optional prior) and `OrbitFit` (holding the converged state, covariance, residuals, and solver history returned by
`estimator.fit(...)`).

The walkthrough below fits the near-Earth asteroid **2025 BC10** (799 MPC optical observations and 8 Goldstone radar
measurements) under the extended dynamical system (DE441 + SB441-N16), demonstrates both explicit-orbit and automatic
staged fitting, controls the reference epoch and orbit representation, and verifies whole-solver JIT compilation.

!!! note
    Install the default data files (`python -m difforb.data install all`), keep `de441.bsp` and `sb441-n16.bsp`
    available locally (covering all observation epochs plus light-time and integration margins), and save the
    **2025 BC10** observation data locally (see [Loading and Filtering Observations](load-observations.md)) or fetch
    it directly with `load_online_observations("2025 BC10")`.

## 1. Load observations and configure `OrbitEstimator`

Before fitting an orbit, we register the SPK kernels (see
[SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)), load the observation data (see
[Loading and Filtering Observations](load-observations.md)), and assemble the extended dynamical system (see
[Force Models and Dynamic Systems](configure-force-models-and-dynamic-systems.md)).

We then pass the force model, integrator ([Adaptive Gauss-Radau Integrator](configure-gauss-radau-integrator.md)),
weighting policy ([Observation Weighting](choose-and-override-observation-weights.md)), debiasing
policy ([Optical Debiasing](inspect-optical-debias-corrections.md)), and outlier policy
([Outlier Rejection](configure-outlier-rejection-for-orbit-determination.md)) to `OrbitEstimator`. Since
`OrbitEstimator` is immutable, the same estimator can be reused safely for multiple datasets or modified with
`estimator.replace(...)` without side effects.

### `OrbitEstimator` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `force_model` | *(required)* | `ForceModel` specifying gravitational and non-gravitational accelerations. |
| `integrator` | `GaussRadauIntegrator()` | Numerical integrator used to propagate trajectories and variational derivatives. |
| `weight_policy` | `VFCC17WeightPolicy()` | Observation weighting rule converting metadata and reported errors into covariances. |
| `debias_policy` | `EgglDebiasPolicy()` | Optical debiasing policy, additive composition, or `None`. |
| `outlier_policy` | `CarpinoOutlierPolicy()` | Automatic and manual outlier-handling policy, or `None`. |
| `photocenter` | `None` | Optional `PhotocenterCorrection` for comet optical astrometry. |
| `orbit_representation` | `BCRS` | `Frame` or `KepElement` subclass defining the 6 fitted orbital parameters. |
| `prior` | `None` | Optional `GaussianPrior` for regularization or sequential orbit updates. |
| `sun`, `earth` | `None` | Optional `EphemerisBody` instances. If omitted, they are resolved from the default ephemeris. |

Here we combine catalog-level debiasing (`EgglDebiasPolicy`) with observatory-level debiasing
(`ObservatoryDebiasPolicy`) using `+`, and keep the default `GaussRadauIntegrator()`, `VFCC17WeightPolicy()`, and
`CarpinoOutlierPolicy()` settings:

```python
from difforb.astrometry import (
    EgglDebiasPolicy,
    ObservatoryDebiasPolicy,
    load_local_observations,
)
from difforb.dynamics import DynamicSystem
from difforb.od import OrbitEstimator
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

obs = load_local_observations("/path/to/2025_BC10.psv")
force_model = DynamicSystem.from_extended_system().build_force_model()

estimator = OrbitEstimator(
    force_model=force_model,
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
)

print(obs)
print(estimator)
```

```text title="Output"
<ObservationData name='2025 BC10' num_observations=807 num_optical=799 num_radar=8 ut_start_jd=2460704.063582176 ut_end_jd=2460771.777673148 optical_shape=(799,) radar_shape=(8,)>
<OrbitEstimator orbit_representation=BCRS weight_policy=VFCC17 debias_policy=Eggl + Observatory outlier_policy=CarpinoOutlierPolicy has_prior=False>
```

The dataset spans 67.7 days (from 2025 January 28 to 2025 April 6) and contains 799 optical observations together with
8 radar observations. Notice that `sun` and `earth` are omitted from `OrbitEstimator`. DiffOrb resolves both
automatically from the default ephemeris.

## 2. Fit from an explicit initial orbit

Differential correction requires an initial orbit inside the convergence basin of the nonlinear least-squares solver.
That initial orbit can come from an external ephemeris (as a `State` or `KepElement`) or from optical initial orbit
determination (see [Initial Orbit Determination](solve-initial-orbit-from-optical-observations.md)).

### `estimator.fit(...)` and `LevenbergMarquardt` parameters

| `estimator.fit(...)` parameter | Default | Role |
| --- | --- | --- |
| `observations` | *(required)* | `ObservationData` containing the optical and radar observation data used in the fit. |
| `initial_orbit` | `None` | Initial `State` or `KepElement`. If omitted, `fit(...)` runs IOD and staged expansion automatically. |
| `method` *(keyword-only)* | `None` (`LevenbergMarquardt()`) | Solver settings for Levenberg-Marquardt differential correction. |
| `stages` *(keyword-only)* | `None` | Optional sequence of arc spans in days for staged arc expansion. |
| `epoch` *(keyword-only)* | `"keep"` | Target reference epoch: `"keep"`, `"arc_midpoint"`, `"weighted_mean"`, or an explicit `Time` / `TDBView`. |
| `verbose` *(keyword-only)* | `False` | `False` for silent execution, `True` for iteration progress, or a callback `(event, payload) -> None`. |
| `device` *(keyword-only)* | `None` | Optional JAX device for array placement. |

| `LevenbergMarquardt` parameter | Default | Role |
| --- | --- | --- |
| `max_iters` | `20` | Maximum Levenberg-Marquardt iterations per outlier pass. |
| `tol` *(keyword-only)* | `1e-3` | Convergence threshold on the dimensionless covariance-normalized correction norm. |
| `damping` *(keyword-only)* | `1e-6` | Initial Levenberg-Marquardt damping parameter $\lambda$. |
| `max_damping_iters` *(keyword-only)* | `10` | Maximum rejected trial steps allowed while increasing $\lambda$ in one iteration. |
| `solver_jit` *(keyword-only)* | `False` | `False` runs the outer loop on host, and `True` compiles the entire solver loop with JAX. |

Below we obtain a two-body initial orbit from a 1-day optical window via `estimator.iod(...)` and refine it on all 807
observations with `verbose=True`. Since the IOD epoch is near the end of the arc (JD 2460762.5), passing
`epoch="arc_midpoint"` recenters the fitted state to JD 2460738.0 to reduce position-velocity correlation:

```python
iod_result = estimator.iod(obs)
initial_orbit = iod_result.orbit

fit = estimator.fit(
    obs,
    initial_orbit=initial_orbit,
    epoch="arc_midpoint",
    verbose=True,
)

print()
print(fit.report())
```

```text title="Output"
[Outlier pass 1]
  [LM step  1] nRMS=1937525.5093  |dx|=3.170e+07  lambda=1.00e-06  accepted
  [LM step  2] nRMS=334820.1829  |dx|=5.478e+06  lambda=1.00e-07  accepted
  [LM step  3] nRMS=45906.6351  |dx|=7.511e+05  lambda=1.00e-08  accepted
  [LM step  4] nRMS=216.9412  |dx|=3.549e+03  lambda=1.00e-09  accepted
  [LM step  5] nRMS=0.3193  |dx|=6.207e-01  lambda=1.00e-10  accepted
  [LM step  6] nRMS=0.3170  |dx|=5.530e-06  lambda=1.00e-11  accepted
  [LM step  6] nRMS=0.3170  |dx|=5.530e-06  lambda=1.00e-10  rejected (trial 1)
  [Outlier check] inliers=805/807  nRMS=0.3170  changed=True
[Outlier pass 2]
  [LM step  1] nRMS=0.2916  |dx|=5.860e-06  lambda=1.00e-10  accepted
  [LM step  1] nRMS=0.2916  |dx|=5.860e-06  lambda=1.00e-09  rejected (trial 1)
  [Outlier check] inliers=805/807  nRMS=0.2916  changed=False

OrbitFit (2025 BC10)
  Status:         CONVERGED (correction_converged, 7 LM steps, 2 outlier iters)
  Epoch (TDB JD): 2460738.000000  |  Representation: BCRS
  Observations:   805/807 inliers (0 force_inliers, 0 force_outliers, 2 auto_outliers)
  Normalized RMS: 0.2916
  Optical RMS:    0.422" (RA*cosd=0.512", Dec=0.306")
  Radar RMS:      delay=0.473 us, Doppler=0.327 Hz
  Parameters (value +/- 1-sigma):
    x                = -1.408369144970e+00 +/- 7.2740e-08
    y                = +1.488039490025e-01 +/- 7.1056e-08
    z                = +1.217730957900e-01 +/- 7.6020e-08
    vx               = +1.013941998001e-02 +/- 2.5181e-09
    vy               = -1.153013303351e-02 +/- 2.0995e-09
    vz               = -6.479992247690e-03 +/- 2.3490e-09
```

Over steps 1 through 5, the rough two-body initial orbit converges onto the full 68-day optical and radar arc, and the
normalized residual RMS decreases by more than 6 orders of magnitude, from $1.94 \times 10^6$ to 0.319. In outlier pass 1,
Carpino rejection removes 2 optical outliers (leaving 805 of 807 observations active), and 1 additional
Levenberg-Marquardt step reduces the normalized RMS to 0.2916. Pass 2 confirms that no further observations cross the
rejection or recovery thresholds (`changed=False`).

## 3. Run automatic IOD and staged arc expansion

If `initial_orbit` is omitted (`None`), `estimator.fit(obs, ...)` runs Double-r optical IOD automatically (requiring at
least 3 optical observations) and expands the observing arc using the default stage widths `(60.0, 180.0, float("inf"))`
days. For multi-year arcs, strongly perturbed trajectories, or short discovery arcs with large extrapolation errors,
passing finer intermediate spans through `stages` keeps each differential-correction step inside the linear regime.

### Automatic IOD and staging parameters on `estimator.fit(...)`

| Parameter | Default | Role |
| --- | --- | --- |
| `iod_arc_days` *(keyword-only)* | `1.0` | Width of the short optical sampling window in days for automatic Double-r IOD. |
| `iod_max_candidates` *(keyword-only)* | `10` | Number of candidate triplets evaluated during automatic IOD. |
| `iod_initial_rho` *(keyword-only)* | `(1.0, 1.0)` | Initial topocentric distance guesses $(\rho_1, \rho_3)$ in au for automatic IOD. |
| `iod_max_iters` *(keyword-only)* | `30` | Maximum Double-r iteration count per triplet during automatic IOD. |
| `iod_tol` *(keyword-only)* | `1e-10` | Double-r convergence tolerance during automatic IOD. |
| `iod_seed` *(keyword-only)* | `116` | Random seed for reproducible triplet sampling during automatic IOD. |
| `stages` *(keyword-only)* | `None` (`(60.0, 180.0, inf)` in automatic mode) | Sequence of positive arc spans in days used to expand from the initial orbit epoch to the full dataset. |

Each stage selects observations within $\pm\text{span}/2$ of the current orbit epoch, fits that subset, and warm-starts
the next wider stage from the converged state. If the final listed span does not cover all observations, `fit(...)`
automatically appends a final full-arc stage. You can also pass `stages=(...)` together with an explicit
`initial_orbit` to expand a rough catalog orbit gradually over a multi-apparition arc:

```python
import numpy as np

fit_auto = estimator.fit(obs, epoch="arc_midpoint")
print(
    f"Auto converged: {fit_auto.converged}, nRMS={fit_auto.normalized_rms:.4f}, "
    f"LM steps={int(fit_auto.history.steps)}"
)
print(f"IOD present:    {fit_auto.iod_result is not None}")
print(f"IOD window RMS: {np.rad2deg(float(fit_auto.iod_result.score)) * 3600.0:.3f} arcsec")

fit_staged = estimator.fit(
    obs,
    stages=(10.0, 40.0, float("inf")),
    epoch="arc_midpoint",
)
print(
    f"Staged converged: {fit_staged.converged}, "
    f"nRMS={fit_staged.normalized_rms:.4f}, "
    f"final-stage LM steps={int(fit_staged.history.steps)}"
)
```

```text title="Output"
Auto converged: True, nRMS=0.2916, LM steps=5
IOD present:    True
IOD window RMS: 16.039 arcsec
Staged converged: True, nRMS=0.2916, final-stage LM steps=4
```

In automatic mode, `fit_auto.iod_result` preserves the `IODResult` from the initial-orbit stage (if an explicit
`initial_orbit` is passed, `fit.iod_result` is `None`). Since the intermediate stages already constrain the trajectory
closely, the final full-arc stage converges in 4 to 5 Levenberg-Marquardt steps to the same solution (nRMS = 0.2916)
obtained from the explicit two-step run.

## 4. Choose the reference epoch and orbit representation

Two estimator-level and fit-level options control how the fitted state and formal covariance are parameterized without
changing the physical trajectory:

- **Reference epoch (`epoch` on `estimator.fit`):**
  - `"keep"` (default): retain the epoch of the initial orbit.
  - `"arc_midpoint"`: round the midpoint of the observing arc to the nearest 0.5 JD.
  - `"weighted_mean"`: round the inverse-variance weighted mean epoch of the active optical observations (or active radar
    observations for radar-only datasets) to the nearest 0.5 JD.
  - Explicit `Time` or `TDBView`: propagate the initial orbit to that exact epoch before fitting.
- **Orbit representation (`orbit_representation` on `OrbitEstimator`):** Defaults to `BCRS` Cartesian coordinates.
  Replacing it with `KepElement` (or another `Frame` such as `HELIO_ICRS` or `HELIO_ECLIP_J2000`) via
  `estimator.replace(orbit_representation=...)` fits parameters and formal uncertainties directly in that representation.

```python
from difforb.core import KepElement, Time

fit_wmean = estimator.fit(obs, initial_orbit=fit.orbit, epoch="weighted_mean")
fit_custom = estimator.fit(obs, initial_orbit=fit.orbit, epoch=Time.from_tdb_date(2025, 3, 15))

print(f"epoch='arc_midpoint':  TDB JD {float(fit.orbit.tdb.jd):.6f}")
print(f"epoch='weighted_mean': TDB JD {float(fit_wmean.orbit.tdb.jd):.6f}")
print(f"explicit 2025-03-15:   TDB JD {float(fit_custom.orbit.tdb.jd):.6f}")

est_kep = estimator.replace(orbit_representation=KepElement)
fit_kep = est_kep.fit(obs, initial_orbit=fit.orbit)
print()
print(fit_kep.report())
```

```text title="Output"
epoch='arc_midpoint':  TDB JD 2460738.000000
epoch='weighted_mean': TDB JD 2460746.000000
explicit 2025-03-15:   TDB JD 2460749.500000

OrbitFit (2025 BC10)
  Status:         CONVERGED (correction_converged, 7 LM steps, 2 outlier iters)
  Epoch (TDB JD): 2460738.000000  |  Representation: KepElement
  Observations:   805/807 inliers (0 force_inliers, 0 force_outliers, 2 auto_outliers)
  Normalized RMS: 0.2916
  Optical RMS:    0.422" (RA*cosd=0.512", Dec=0.306")
  Radar RMS:      delay=0.473 us, Doppler=0.327 Hz
  Parameters (value +/- 1-sigma):
    p                = +9.303434799561e-01 +/- 2.3799e-07
    e                = +7.478449496805e-01 +/- 1.4587e-07
    inc              = +8.699667719949e-02 +/- 1.6420e-07
    node             = +3.032240131803e-01 +/- 2.3883e-07
    peri             = +4.750106726422e+00 +/- 4.1901e-07
    m                = +5.839292010312e+00 +/- 4.8747e-07
```

On **2025 BC10**, `"weighted_mean"` shifts 8 days later than `"arc_midpoint"` toward the denser, higher-weight
late-March optical coverage. Under `KepElement`, the residual RMS and inlier count stay identical while the parameter
vector and formal uncertainties are expressed directly in semi-latus rectum `p` (au), eccentricity `e`, and orbital
angles (`inc`, `node`, `peri`, `m` in radians).

## 5. Accelerate repeated fits with `solver_jit=True`

By default, `LevenbergMarquardt(solver_jit=False)` JIT-compiles orbit propagation, forward-mode Jacobians, and linear
solves while keeping the outer iteration loop on the Python host. This keeps first-call compilation fast for interactive
work.

If you plan to run many fits with the same observation shape (for example, Monte Carlo tests or systematic parameter
sweeps), set `solver_jit=True` to compile the entire outer and inner solver loop into a single XLA program:

```python
import time
from difforb.od import LevenbergMarquardt

fast_method = LevenbergMarquardt(solver_jit=True)

t0 = time.perf_counter()
fit_jit = estimator.fit(obs, initial_orbit=initial_orbit, method=fast_method, epoch="arc_midpoint")
t1 = time.perf_counter()
fit_jit_warm = estimator.fit(obs, initial_orbit=initial_orbit, method=fast_method, epoch="arc_midpoint")
t2 = time.perf_counter()

pos_diff_m = float(np.linalg.norm(np.asarray(fit.orbit.pos) - np.asarray(fit_jit.orbit.pos))) * 149597870700.0
print(f"Compiled nRMS:   {fit_jit.normalized_rms:.4f}")
print(f"Position diff:   {pos_diff_m:.3e} m")
print(f"Cold / warm:     {t1 - t0:.2f} s / {t2 - t1:.2f} s")
```

```text title="Output"
Compiled nRMS:   0.2916
Position diff:   0.000e+00 m
Cold / warm:     3.85 s / 0.21 s
```

Both modes execute the same mathematical algorithm and agree to 0 m on the fitted BCRS position. The one-time
compilation overhead (3.85 s here) is amortized over subsequent runs, which complete the full 807-observation, 27-body
relativistic fit in 0.21 s on this hardware.

## See Also

- [Differential Correction](../concepts/differential-correction.md): weighted nonlinear least-squares formulation and
  covariance scaling.
- [Inspecting Fit Results](inspect-differential-correction-results.md): solver diagnostics, formal and posterior
  covariances, and ephemeris helpers on `OrbitFit`.
- [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md): per-observation residuals,
  grouping, and out-of-sample evaluation.
- [Outlier Rejection](configure-outlier-rejection-for-orbit-determination.md): Carpino thresholds and manual
  `force_outliers` / `force_inliers` overrides.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): computing alternative fits with
  `fit.refit(...)` and comparing solutions with `OrbitComparison`.
- [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md): regularizing parameters with
  `GaussianPrior`, running sequential updates, and exporting `OrbitPosterior`.
- [Orbit Determination API](../api/od.md): complete reference for `OrbitEstimator`, `LevenbergMarquardt`, and
  `OrbitFit`.
