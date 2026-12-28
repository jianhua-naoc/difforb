# Batch Inputs and Grid Evaluation

Most core DiffOrb types (`Time`, `State`, `KepElement`, `Site`, `SmallBody`, and `EphemerisGenerator`) are registered
as JAX/Equinox PyTrees and vectorized natively. The same API accepts scalar inputs, batched arrays, or mixed scalar
and batched arguments without Python loops, and switching between point-wise pairing and Cartesian-product evaluation
is controlled by a single `grid=True` flag.

!!! note
    Sections 4 through 6 require a planetary SPK kernel (`de441.bsp`) registered via `set_default_ephemeris(...)`
    (see [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. PyTree shapes, `batch_shared` data, and batch-aware APIs

Every DiffOrb PyTree separates dynamic array leaves from static configuration metadata (such as reference frames or
solver flags). Its `.shape` attribute reports only the leading batch dimensions:

- Component axes inside a single instance are excluded from `.shape`. For a `State` with `pos.shape == (N, 3)`, the
  trailing `3` stores `(x, y, z)` and `state.shape` is `(N,)`.
- Shared reference tables (such as `Time.eop`) are marked with `eqx.field(metadata={"batch_shared": True})`. DiffOrb
  dispatch keeps them unmapped during `vmap` rather than broadcasting or slicing them along batch axes. Direct calls to
  `jax.vmap` or `eqx.filter_vmap` do not inspect this metadata and must specify `in_axes`/`out_axes` explicitly.

### Batch-aware public APIs

| Interface | Batch source | Output batch shape |
| --- | --- | --- |
| `Time.from_*`, `TimeDelta(...)` | Calendar or split-JD arrays | Broadcast input shape |
| `State(...)`, `State.from_array(...)`, `State.to(...)` | `tdb`, `pos`, `vel`, or stacked arrays | Leading state batch shape |
| `KepElement.from_*`, `KepElement.state()` | Element arrays or batched `State` | Element / state batch shape |
| `Site.from_code(...)`, `Site.from_geodetic(...)`, `Site.from_gcrs(...)` | Observatory code or coordinate arrays | Site batch shape |
| `Site.state(t, ..., grid=...)` | Site and `Time` batches | Point-wise broadcast, or `(site, time)` with `grid=True` |
| `EphemerisBody.state(tdb, ...)` | `TDBView` epoch batch | Epoch batch shape |
| `SmallBody.create(...)`, `SmallBody.propagate(...)` | Batched initial `State` or `KepElement` | Target batch shape |
| `SmallBody.state(tdb, grid=...)` | Target and `TDBView` batches | Point-wise broadcast, or `(target, time)` with `grid=True` |
| `EphemerisGenerator.vector_table(...)`, `optical_table(...)` | Target, observer, and epoch batches | Point-wise broadcast, or `(target, observer, time)` with `grid=True` |
| `EphemerisGenerator.radar_table(...)` | Target, `rx`, `tx`/`tx_freq`, and epoch batches | Point-wise broadcast, or `(target, rx, tx, time)` with `grid=True` (collapsing scalar groups) |
| `EphemerisGenerator.elements_table(...)`, `find_apsides(...)`, `find_close_approaches(...)` | Target and epoch or interval batches | Target-time or target-event batch shape |

Orbit-determination APIs (`OrbitEstimator`) intentionally operate on 1 target problem at a time, since orbit
determination involves interactive data selection, outlier inspection, and model comparisons rather than blind array
vectorization.

## 2. Inspect batch shapes and slice rows on `State`

Below, 3 epochs and 3 positions broadcast with 1 shared velocity vector:

```python
import jax.numpy as jnp
import numpy as np

from difforb.core import BCRS, State, Time

t = Time.from_tdb_date([2025, 2025, 2025], [1, 1, 1], [2, 3, 4])
state = State(
    tdb=t.tdb(),
    pos=jnp.array([
        [1.0, 0.0, 0.0],
        [1.1, 0.1, 0.0],
        [1.2, 0.2, 0.1],
    ]),
    vel=[0.01, 0.02, 0.03],
    frame=BCRS,
)

print(f"Time shape: {t.shape}, State shape: {state.shape}, pos: {state.pos.shape}, vel: {state.vel.shape}")
print(f"Row 1 shape: {state[1].shape}, array: {np.array2string(np.asarray(state[1].array), precision=2)}")
```

```text title="Output"
Time shape: (3,), State shape: (3,), pos: (3, 3), vel: (3, 3)
Row 1 shape: (), array: [1.1  0.1  0.   0.01 0.02 0.03]
```

Indexing `state[1]` extracts 1 scalar `State` with empty batch shape `()` and 6-vector `[1.1, 0.1, 0.0, 0.01, 0.02, 0.03]`.
Do not count the trailing 3-element Cartesian axis as a batch dimension (`state.shape` is `(3,)` while `state.pos.shape`
is `(3, 3)`). In `State(...)`, `pos` and `vel` broadcast with each other, while `tdb.shape` must match their broadcast
leading shape exactly.

## 3. Broadcast 1 scalar object with a batched input

A scalar `Site` broadcasts directly over a batched `Time` input without requiring `grid=True`:

```python
from difforb.body import Site

site = Site.from_code("568").require_ground()
epochs = Time.from_utc_date([2025, 2025, 2025], [1, 1, 1], [2, 3, 4])
site_states = site.state(epochs)

print(f"Site shape: {site.shape}, states shape: {site_states.shape}, pos shape: {site_states.pos.shape}")
```

```text title="Output"
Site shape: (), states shape: (3,), pos shape: (3, 3)
```

Evaluating Mauna Kea (`568`, shape `()`) at 3 epochs produces a `(3,)` batch of `GCRS` observer states with `(3, 3)`
positions.

## 4. Propagate batched `SmallBody` targets and query point-wise vs. grid

`SmallBody` preserves the batch shape of its initial orbits through `propagate(...)`. Afterward, `body.state(...)`
supports both point-wise pairing (default `grid=False`) and all-pairs evaluation (`grid=True`, axis order
`(target, time)`):

```python
from difforb.body import SmallBody
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator
from difforb.spk import set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")

t0 = Time.from_tdb_date([2025, 2025], [1, 1], [2, 2])
orbits = State(
    tdb=t0.tdb(),
    pos=jnp.array([
        [1.685775738339898, -1.336388854313325, -0.2144927004440800],
        [1.735775738339898, -1.286388854313325, -0.1944927004440800],
    ]),
    vel=jnp.array([
        [0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
        [0.008795712853117517, 0.007085684417802803, 0.004120851173846060],
    ]),
    frame=BCRS,
)

force_model = DynamicSystem.from_standard_system().build_force_model()
integrator = GaussRadauIntegrator()
body = SmallBody.create(orbits).propagate(
    t0.tdb(),
    Time.from_tdb_date(2025, 1, 8).tdb(),
    force_model,
    integrator,
)
print(f"SmallBody shape: {body.shape}, trajectory ready: {body.trajectory is not None}")

query_pw = Time.from_tdb_date([2025, 2025], [1, 1], [4, 6]).tdb()
query_grid = Time.from_tdb_date([2025, 2025, 2025], [1, 1, 1], [3, 4, 5]).tdb()
states_pw = body.state(query_pw)
states_grid = body.state(query_grid, grid=True)

print(f"Point-wise: state={states_pw.shape}, pos={states_pw.pos.shape}")
print(f"Grid:       state={states_grid.shape}, pos={states_grid.pos.shape}")
```

```text title="Output"
SmallBody shape: (2,), trajectory ready: True
Point-wise: state=(2,), pos=(2, 3)
Grid:       state=(2, 3), pos=(2, 3, 3)
```

In point-wise mode, target 0 is queried at 2025 January 4 and target 1 at 2025 January 6, which produces shape `(2,)`.
With `grid=True`, both targets are evaluated at all 3 dates and return `(2, 3)` states with `(2, 3, 3)` positions.

## 5. Build target-observer-time grids with `EphemerisGenerator`

Observer ephemeris tables follow the canonical axis order `(target, observer, time)` under `grid=True`:

```python
from difforb.ephemeris import EphemerisGenerator

observers = Site.from_code(["568", "253"]).require_ground()
obs_times = Time.from_utc_date([2025, 2025, 2025], [1, 1, 1], [3, 4, 5])

generator = EphemerisGenerator(body)
vec = generator.vector_table(obs_times, observers, grid=True)

print(
    f"VectorTable shape: {vec.shape}, "
    f"geometric pos: {vec.geometric.pos.shape}, "
    f"light_time: {vec.light_time.shape}"
)
```

```text title="Output"
VectorTable shape: (2, 2, 3), geometric pos: (2, 2, 3, 3), light_time: (2, 2, 3)
```

Here 2 targets, 2 observatories (`568` and `253`), and 3 epochs produce batch shape `(2, 2, 3)`, scalar `light_time`
shape `(2, 2, 3)`, and Cartesian position shape `(2, 2, 3, 3)`.

## 6. Compare point-wise and grid evaluation on batched `Site`

The same `grid=False` vs. `grid=True` convention applies to `Site.state(...)`:

```python
paired_times = Time.from_utc_date([2025, 2025], [1, 1], [2, 3])
paired = observers.state(paired_times)
grid = observers.state(epochs, grid=True)

print(f"Site point-wise: {paired.shape}, grid: {grid.shape}, grid pos: {grid.pos.shape}")
```

```text title="Output"
Site point-wise: (2,), grid: (2, 3), grid pos: (2, 3, 3)
```

Point-wise evaluation pairs observatory `568` with 2025 January 2 and observatory `253` with 2025 January 3, which
produces shape `(2,)`. Setting `grid=True` evaluates both observatories at all 3 epochs in `(site, time)` order and
returns shape `(2, 3)`. Keep the default `grid=False` for paired observations to avoid an unintended $N \times N$
Cartesian product.

## See Also

- [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md) and
  [Optical and Vector Ephemerides](get-optical-outputs-in-observer-and-vector-modes.md): applying batching to ephemeris
  production.
- [State API](../api/state.md) and [Ephemeris Products API](../api/ephemeris.md): complete signatures.
