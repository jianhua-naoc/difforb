# Initial Orbit Determination

Differential correction requires an initial orbit already close enough to the true trajectory for nonlinear least
squares to converge. In DiffOrb, `OrbitEstimator.iod(...)` computes that initial orbit directly from short-arc optical
astrometry using the Double-r iteration method, demonstrated below on **2025 BC10**.

!!! note
    The examples below require `de441.bsp`, `sb441-n16.bsp`, and a local ADES `.psv` file containing at least 3 optical
    observations (see [Loading and Filtering Observations](load-observations.md)). Radar observations may be present in the
    file, though initial orbit determination uses only optical observations.

## 1. Load observation data and build `OrbitEstimator`

Register the planetary SPK kernel, load the observation data, and create an `OrbitEstimator`. Even though Double-r IOD
itself uses a two-body dynamical approximation, calling `estimator.iod(...)` reuses the same estimator object that will
later run full-force differential correction:

```python
from difforb.astrometry import load_local_observations
from difforb.dynamics import DynamicSystem
from difforb.od import OrbitEstimator
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

obs = load_local_observations("/path/to/2025_BC10.psv")
force_model = DynamicSystem.from_extended_system().build_force_model()
estimator = OrbitEstimator(force_model=force_model)

print(obs)
print(estimator)
```

```text title="Output"
<ObservationData name='2025 BC10' num_observations=807 num_optical=799 num_radar=8 ut_start_jd=2460704.063582176 ut_end_jd=2460771.777673148 optical_shape=(799,) radar_shape=(8,)>
<OrbitEstimator orbit_representation=BCRS weight_policy=VFCC17 debias_policy=Eggl outlier_policy=CarpinoOutlierPolicy has_prior=False>
```

Here `sun` and `earth` are omitted from `OrbitEstimator`. DiffOrb resolves both automatically from the default
ephemeris.

## 2. Run `estimator.iod(...)`

`estimator.iod(...)` selects a short optical window centered near the middle of the sorted optical observations, draws
candidate triplets, solves the Double-r boundary-value problem for each triplet in parallel, and evaluates every
candidate over all optical observations inside the window.

### `OrbitEstimator.iod(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `observations` | *(required)* | `ObservationData` containing at least 3 optical observations. |
| `arc_days` *(keyword-only)* | `1.0` | Width of the optical sampling window in days. If fewer than 3 observations fall inside, the full optical arc is used. |
| `max_candidates` *(keyword-only)* | `10` | Number of candidate triplets sampled and evaluated in parallel. |
| `initial_rho` *(keyword-only)* | `(1.0, 1.0)` | Initial topocentric distance guesses $(\rho_1, \rho_3)$ in au for the first and third triplet epochs. |
| `max_iters` *(keyword-only)* | `30` | Maximum Double-r iterations allowed for each candidate triplet. |
| `tol` *(keyword-only)* | `1e-10` | Convergence tolerance for the Double-r residual norm in radians. |
| `seed` *(keyword-only)* | `116` | Random seed controlling candidate triplet sampling inside the optical window. |

Since Double-r IOD assumes unperturbed two-body motion over optical observations only, `arc_days` should stay short
(typically 1 to 5 days for near-Earth asteroids). If fewer than 3 optical observations fall inside `arc_days`, DiffOrb falls
back to the full optical arc, where the two-body approximation becomes inaccurate over multi-month spans. Always refine `iod_result.orbit`
with full-force differential correction before generating ephemerides or uncertainties:

```python
import numpy as np

iod_result = estimator.iod(obs, arc_days=1.0, max_candidates=10)
initial_orbit = iod_result.orbit

print(iod_result.report())
print()
print(f"Window RMS (rad):  {float(iod_result.score):.6e}")
print(f"Window RMS (asec): {np.rad2deg(float(iod_result.score)) * 3600.0:.3f}")
print(f"Iterations:        {int(iod_result.iterations)}")
print(f"Triplet indices:   {iod_result.triplet_indices.tolist()}")
```

```text title="Output"
Initial Orbit Determination (Double-r)
  Epoch (TDB JD):  2460762.500000
  Frame:           BCRS
  Window RMS:      16.039 arcsec (7.776e-05 rad)
  Triplet indices: [379, 385, 388]
  Position (au):   [-1.10516994 -0.13507467 -0.03985844]
  Velocity (au/d): [ 0.0109058  -0.01209867 -0.00624642]

Window RMS (rad):  7.776028e-05
Window RMS (asec): 16.039
Iterations:        30
Triplet indices:   [379, 385, 388]
```

## 3. Inspect the winning triplet in the original observation data

`IODResult` is immutable and exposes 4 core attributes together with a `report()` method:

- `orbit`: initial `State` in BCRS, ready to pass directly as `initial_orbit=` to `estimator.fit(...)`.
- `score`: optical angular RMS residual in radians over the sampling window for the winning candidate.
- `iterations`: number of batched Double-r iterations executed. Since Double-r iterates all candidate triplets as one
  batch, `iterations` reaches `max_iters` (30) if any poor candidate fails to reach `tol`, even if the winning triplet
  has already converged.
- `triplet_indices`: stable `indices` of the 3 observations that produced `orbit`.
- `report()`: formatted text summary (also returned by `str(iod_result)`).

Using `obs.select(iod_result.triplet_indices)`, we can check the exact observation epochs and observatories that formed
the winning triplet:

```python
triplet_obs = obs.select(iod_result.triplet_indices)
for i in range(triplet_obs.num_optical):
    print(
        f"  id={int(triplet_obs.optical.indices[i]):3d}  "
        f"utc={triplet_obs.optical.t[i].ut.iso_string}  "
        f"obs={triplet_obs.optical.rx_codes[i]}"
    )
```

```text title="Output"
  id=379  utc=2025-03-27 21:48:36.863  obs=168
  id=385  utc=2025-03-27 22:09:17.000  obs=K87
  id=388  utc=2025-03-27 22:26:45.000  obs=D69
```

Here 3 observations from observatories `168`, `K87`, and `D69` spanning 38 minutes produce a 16.0 arcsec two-body fit
inside the 1-day window. That accuracy is too coarse for final astrometry or radar pointing. However, it is sufficient
to start full-arc differential correction reliably.

## See Also

- [Initial Orbit Determination](../concepts/initial-orbit-determination.md) and
  [Light-Time Model](../concepts/light-time-model.md): Double-r formulation and one-way optical light time.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): refining `iod_result.orbit` with
  optical and radar observations, or running automatic IOD and staged fitting in a single `estimator.fit(...)` call.
- [Orbit Determination API](../api/od.md): exact signatures of `OrbitEstimator.iod(...)` and `IODResult`.
