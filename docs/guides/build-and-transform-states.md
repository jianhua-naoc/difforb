# States and Frame Transformations

Cartesian position and velocity vectors in DiffOrb are stored in a frame-aware `State` object paired with a `TDBView`
epoch (`t.tdb()`). Every `State` uses astronomical units (au) for position and $\mathrm{au}\,\mathrm{day}^{-1}$ for
velocity, tags its reference frame (`BCRS`, `GCRS`, `HELIO_ICRS`, `HELIO_J2000`, or `HELIO_ECLIP_J2000`) explicitly,
and converts between frames through `State.to(...)` and frame-specific convenience methods.

!!! note
    Section 3 requires a planetary SPK kernel (`de441.bsp`) covering your state epoch for conversions involving the Sun
    or Earth (see [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. Create a `State` from position and velocity or a stacked 6-vector

### `State(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `tdb` | *(required)* | `TDBView` epoch (`t.tdb()`). |
| `pos` | *(required)* | Cartesian position vector in au, shape `(..., 3)`. |
| `vel` | *(required)* | Cartesian velocity vector in $\mathrm{au}\,\mathrm{day}^{-1}$, shape `(..., 3)`. |
| `frame` | *(required)* | Reference `Frame` (`BCRS`, `GCRS`, `HELIO_ICRS`, `HELIO_J2000`, or `HELIO_ECLIP_J2000`). |

Pass a `TDBView` (`t.tdb()`, not a bare `Time`), `pos`, and `vel` separately to `State(...)`, or pass a stacked
`[x, y, z, vx, vy, vz]` array to `State.from_array(tdb, array, frame)`:

```python
import numpy as np

from difforb.core import BCRS, State, Time

t = Time.from_tdb_date(2025, 1, 2)
state = State(
    tdb=t.tdb(),
    pos=[1.685775738339898, -1.336388854313325, -0.2144927004440800],
    vel=[0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
    frame=BCRS,
)

print("Array [x,y,z,vx,vy,vz]:", np.array2string(np.asarray(state.array), precision=8))
print(f"Distance (au):   {float(state.dist):.8f}")
print(f"Light time (d):  {float(state.lt):.8f}")

state_from_array = State.from_array(
    tdb=Time.from_tdb_jd(2451545.0, 0.0).tdb(),
    array=[1.0, -2.0, 0.5, 0.01, 0.02, -0.03],
    frame=BCRS,
)
print(
    "From array:",
    np.array2string(np.asarray(state_from_array.array), precision=4),
    "frame:",
    state_from_array.frame.name,
)
```

```text title="Output"
Array [x,y,z,vx,vy,vz]: [ 1.68577574 -1.33638885 -0.2144927   0.00899571  0.00698568  0.00402085]
Distance (au):   2.16189318
Light time (d):  0.01248605
From array: [ 1.   -2.    0.5   0.01  0.02 -0.03] frame: BCRS
```

`state.array` concatenates position and velocity in `[x, y, z, vx, vy, vz]` order. The derived properties `state.dist`
and `state.lt` return the Euclidean norm $\|\mathbf{r}\|$ (2.16189318 au) and Euclidean one-way light time
$\|\mathbf{r}\| / c$ (0.01248605 days, about 17.98 minutes).

## 2. Build batched states via broadcasting

`State` broadcasts `pos` and `vel` together, while `tdb.shape` must match their broadcast leading batch shape. Below,
2 position vectors broadcast with 1 shared velocity vector to match 2 epochs:

```python
import jax.numpy as jnp

batched = State(
    tdb=Time.from_tdb_jd(
        jnp.array([2451545.0, 2451546.0]),
        jnp.array([0.0, 0.25]),
    ).tdb(),
    pos=jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    vel=jnp.array([0.1, 0.2, 0.3]),
    frame=BCRS,
)

print(f"Batched shape: {batched.shape}, pos shape: {batched.pos.shape}, vel shape: {batched.vel.shape}")
print("Broadcasted vel:\n", np.asarray(batched.vel))
```

```text title="Output"
Batched shape: (2,), pos shape: (2, 3), vel shape: (2, 3)
Broadcasted vel:
 [[0.1 0.2 0.3]
 [0.1 0.2 0.3]]
```

The batch shape is `(2,)`, while `pos` and `vel` each append the trailing 3-element Cartesian axis to give shape
`(2, 3)`.

## 3. Transform a `State` between reference frames

Use `state.to(frame, *, sun=None, earth=None)` if the target frame is selected dynamically, or a convenience method if
the target frame is fixed at the call site:

### Frame conversion methods

| Method | Required bodies | Output frame |
| --- | --- | --- |
| `state.to(frame, *, sun=None, earth=None)` | `sun` and/or `earth` if source or target frame uses the Sun or Earth origin | Any supported `Frame` |
| `state.bcrs(*, sun=None, earth=None)` | `sun` (from heliocentric) or `earth` (from `GCRS`) | `BCRS` |
| `state.gcrs(*, sun=None, earth=None)` | `earth` (and `sun` if source is heliocentric) | `GCRS` |
| `state.helio_icrs(*, sun=None, earth=None)` | `sun` (and `earth` if source is `GCRS`) | `HELIO_ICRS` |
| `state.helio_j2000(*, sun=None, earth=None)` | `sun` (and `earth` if source is `GCRS`) | `HELIO_J2000` |
| `state.helio_eclip_j2000(*, sun=None, earth=None)` | `sun` (and `earth` if source is `GCRS`) | `HELIO_ECLIP_J2000` |

Below we transform `state` from `BCRS` to `HELIO_ECLIP_J2000`, `HELIO_ICRS`, and `GCRS`, and round-trip back to `BCRS`:

```python
from difforb.body import EphemerisBody
from difforb.core import HELIO_ECLIP_J2000
from difforb.spk import set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")
sun = EphemerisBody("sun")
earth = EphemerisBody("earth")

helio_eclip = state.to(HELIO_ECLIP_J2000, sun=sun)
helio_icrs = state.helio_icrs(sun=sun)
geo_gcrs = state.gcrs(earth=earth)
back_bcrs = helio_eclip.bcrs(sun=sun)

print(f"HELIO_ECLIP_J2000 pos (au): {np.array2string(np.asarray(helio_eclip.pos), precision=8)}")
print(f"HELIO_ICRS pos (au):        {np.array2string(np.asarray(helio_icrs.pos), precision=8)}")
print(f"GCRS pos (au):              {np.array2string(np.asarray(geo_gcrs.pos), precision=8)}")
print(f"BCRS round-trip max diff:   {float(jnp.max(jnp.abs(back_bcrs.array - state.array))):.3e}")
```

```text title="Output"
HELIO_ECLIP_J2000 pos (au): [ 1.69149918 -1.30651888  0.33461236]
HELIO_ICRS pos (au):        [ 1.69149918 -1.33180879 -0.21270253]
GCRS pos (au):              [ 1.8873583  -2.21594996 -0.59596888]
BCRS round-trip max diff:   2.776e-17
```

Comparing `HELIO_ICRS` and `HELIO_ECLIP_J2000` shows the same $x$ component (1.69149918 au) with a rotation about the
ICRS $x$-axis by the obliquity of the ecliptic shifting $y$ and $z$. Shifting the origin to Earth (`GCRS`) moves the
vector by roughly 1 au. Returning from `HELIO_ECLIP_J2000` to `BCRS` recovers the input state to $2.78 \times 10^{-17}$
(at the double-precision roundoff level). On `State.to(...)` and all frame convenience methods, `sun=` and `earth=` are
keyword-only and are required if either the source or target frame uses the Sun or Earth as its origin (since
`State.to(...)` routes through `SSB`).

## See Also

- [Frames and State Representation](../concepts/frames-and-state-representation.md): origins and axis conventions.
- [Keplerian Elements](create-and-convert-keplerian-elements.md): converting between `State` and `KepElement`.
- [SmallBody Initialization](create-a-smallbody-from-state-or-elements.md): creating a `SmallBody` from any `State`.
- [State API](../api/state.md): complete signatures of `State` and the predefined frame constants.
