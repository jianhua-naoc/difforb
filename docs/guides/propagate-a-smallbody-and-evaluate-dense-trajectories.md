# Orbit Propagation and Dense Trajectories

In DiffOrb, propagating a `SmallBody` produces a continuous dense trajectory over the solved interval rather than
saving states only at fixed output epochs. That dense trajectory supports state evaluation at any intermediate epoch
and provides states for optical reduction, radar reduction, and ephemeris tables without re-integrating the orbit.

!!! note
    The examples below require a registered planetary SPK kernel (`de441.bsp`) covering the propagation span (see
    [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. Propagate a `SmallBody` over a chosen interval

`SmallBody.propagate(...)` returns a new `SmallBody` whose `.trajectory` stores the dense collocation polynomials from
`t_start` to `t_end` (propagating forward and backward from the body's initial epoch as needed).

### `SmallBody.propagate(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `t_start`, `t_end` | *(required)* | Scalar or batched `TDBView` bounds defining the solved interval. |
| `force_model` | *(required)* | `ForceModel` supplying barycentric accelerations. |
| `integrator` | *(required)* | `NumericalIntegrator` (such as `GaussRadauIntegrator`) controlling collocation order, precision (`"f64"` or `"d64"`), and step tolerance. |
| `grid` | `False` | `True` evaluates the Cartesian product of batched bodies and time windows. |
| `device` *(keyword-only)* | `None` | Optional JAX device (for example CPU or CUDA GPU) for placing propagation arrays. |

Starting from an unpropagated `SmallBody` at 2025 January 2 TDB (`state0`), we propagate forward to 2025 February 15
TDB using the standard dynamical system and GR15 (`f64`, `tol=1e-12`):

```python
from difforb.body import SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator

t0 = Time.from_tdb_date(2025, 1, 2)
state0 = State(
    tdb=t0.tdb(),
    pos=[1.685775738339898, -1.336388854313325, -0.2144927004440800],
    vel=[0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
    frame=BCRS,
)

body = SmallBody.create(state0)
print("Before propagate:", body)

force_model = DynamicSystem.from_standard_system().build_force_model()
integrator = GaussRadauIntegrator()
t_end = Time.from_tdb_date(2025, 2, 15)

body = body.propagate(t0.tdb(), t_end.tdb(), force_model, integrator)
print("After propagate: ", body)
```

```text title="Output"
Before propagate: <SmallBody shape=() epoch_jd=2460677.500000000 frame=BCRS mag_model=none trajectory=uninitialized>
After propagate:  <SmallBody shape=() epoch_jd=2460677.500000000 frame=BCRS mag_model=none trajectory=ready>
```

Once `trajectory=ready`, the original unpropagated state and the dense trajectory are both stored on `body`. Leave
extra margin at both ends of `[t_start, t_end]` if optical or radar light-time iteration will query earlier emission or
bounce epochs.

## 2. Check coverage and query intermediate states

Before evaluating arbitrary epochs, you can verify that they fall inside the solved interval with
`body.trajectory.is_covered(jd1, jd2)`. Two query interfaces then evaluate the same collocation polynomial:

- `body.trajectory.evaluate(jd1, jd2)` returns raw barycentric `(pos, vel)` arrays in au and $\mathrm{au}\,\mathrm{day}^{-1}$.
- `body.state(tdb, frame=...)` returns a full `State` object in BCRS or any requested reference frame.

```python
import numpy as np

inside = Time.from_tdb_date(2025, 1, 20)
outside = Time.from_tdb_date(2025, 3, 1)

print("Covered 2025-01-20:", bool(body.trajectory.is_covered(inside.tdb().jd1, inside.tdb().jd2)))
print("Covered 2025-03-01:", bool(body.trajectory.is_covered(outside.tdb().jd1, outside.tdb().jd2)))

pos_i, vel_i = body.trajectory.evaluate(inside.tdb().jd1, inside.tdb().jd2)
state_i = body.state(inside.tdb())

print("Trajectory pos (au):  ", np.round(np.asarray(pos_i), 8))
print("Trajectory vel (au/d):", np.round(np.asarray(vel_i), 8))
print("State frame and pos:  ", state_i.frame.name, np.round(np.asarray(state_i.pos), 8))
```

```text title="Output"
Covered 2025-01-20: True
Covered 2025-03-01: False
Trajectory pos (au):   [ 1.8396007  -1.20465751 -0.14124085]
Trajectory vel (au/d): [0.00809158 0.00763366 0.00411113]
State frame and pos:   BCRS [ 1.8396007  -1.20465751 -0.14124085]
```

Both interfaces return identical BCRS coordinates at 2025 January 20 TDB. Prefer `body.state(...)` for high-level
frame transforms and ephemeris work, and `body.trajectory.evaluate(...)` inside low-level JAX kernels.

## 3. Select a JAX execution device

Passing `device=` to `propagate(...)` copies the propagation inputs (initial state, force model, integrator, and time
bounds) onto that JAX device for integration and returns a propagated `SmallBody` residing on that device without
altering floating-point precision (`"f64"` or `"d64"`). The example below targets `cpu` and runs on both macOS and
Linux. On a CUDA-enabled Linux machine, substitute `jax.devices("cuda")[0]`.

Subsequent query inputs (and any `EphemerisGenerator` built from the propagated body) must reside on the same device:

```python
import equinox as eqx
import jax

from difforb.body import Site
from difforb.ephemeris import EphemerisGenerator

device = jax.devices("cpu")[0]
body_dev = body.propagate(t0.tdb(), t_end.tdb(), force_model, integrator, device=device)

arrays, meta = eqx.partition(inside.tdb(), eqx.is_array)
query_dev = eqx.combine(jax.device_put(arrays, device), meta)
state_dev = body_dev.state(query_dev)
print("Device state dtype:", state_dev.pos.dtype.name, "device:", next(iter(state_dev.pos.devices())))

gen_dev = EphemerisGenerator(body_dev)
observer = Site.from_code("568").require_ground()
arrays, meta = eqx.partition((gen_dev, inside, observer), eqx.is_array)
gen_dev, query_t_dev, observer_dev = eqx.combine(jax.device_put(arrays, device), meta)
table = gen_dev.optical_table(query_t_dev, observer_dev)
print(
    f"Device optical RA/Dec (deg): {float(table.astrometric_ra):.6f}, "
    f"{float(table.astrometric_dec):.6f} ({table.astrometric_ra.dtype.name})"
)
```

```text title="Output"
Device state dtype: float64 device: TFRT_CPU_0
Device optical RA/Dec (deg): 319.647739, -8.888241 (float64)
```

Propagation remains fully compatible with `jax.jit`, `jax.jacfwd`, and `jax.jvp`. Note that CPU and CUDA results
should be compared within numerical tolerances rather than requiring bitwise equality.

## See Also

- [Numerical Integrators and Dense Trajectories](../concepts/numerical-integrators-and-dense-trajectories.md):
  collocation polynomials behind dense output.
- [Adaptive Gauss-Radau Integrator](configure-gauss-radau-integrator.md): double-double (`"d64"`) propagation and
  higher collocation orders.
- [Optical and Vector Ephemerides](get-optical-outputs-in-observer-and-vector-modes.md) and
  [Planetary Radar Ephemerides](get-radar-outputs-in-monostatic-and-bistatic-geometry.md): generating ephemeris tables
  from `body`.
- [Body and Sites API](../api/body.md) and [Integrator API](../api/integrator.md): full signatures.
