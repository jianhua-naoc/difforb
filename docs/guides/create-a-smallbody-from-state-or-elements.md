# SmallBody Initialization

`SmallBody` holds a small-body initial orbit together with its optional propagated dense trajectory. Whether an initial
orbit starts as a Cartesian `State` or a `KepElement`, `SmallBody.create(...)` converts it into canonical `BCRS`
storage on `body.orbit0` and leaves `body.trajectory` as `None` until `body.propagate(...)` is called.

!!! note
    Initializing a `SmallBody` from `KepElement` or from a heliocentric or geocentric `State` requires a planetary SPK
    kernel (such as `de441.bsp`), either registered as the default ephemeris or passed via keyword-only `sun=` or
    `earth=` (see [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. Create a `SmallBody` from a `BCRS` `State`

### `SmallBody.create(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `orbit` | *(required)* | Initial `State` (in any supported frame) or `KepElement`. |
| `mag_model` | `None` | Optional photometric magnitude model for apparent-magnitude predictions. |
| `sun` *(keyword-only)* | `None` | Optional `EphemerisBody("sun")` for `KepElement` or heliocentric `State` inputs. Defaults to `EphemerisBody("sun")` from the registered SPK ephemeris if `None`. |
| `earth` *(keyword-only)* | `None` | Optional `EphemerisBody("earth")` for geocentric `State` inputs. Defaults to `EphemerisBody("earth")` from the registered SPK ephemeris if `None`. |

If your initial orbit is already a `BCRS` `State`, pass it directly to `SmallBody.create(...)` with no ephemeris body:

```python
import numpy as np

from difforb.body import SmallBody
from difforb.core import BCRS, State, Time

t = Time.from_tdb_date(2025, 1, 2)
state_input = State(
    tdb=t.tdb(),
    pos=[1.685775738339898, -1.336388854313325, -0.2144927004440800],
    vel=[0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
    frame=BCRS,
)

body_from_state = SmallBody.create(state_input)

print(
    f"Stored frame: {body_from_state.orbit0.frame.name}, "
    f"trajectory ready: {body_from_state.trajectory is not None}"
)
print(f"Stored pos (au): {np.array2string(np.asarray(body_from_state.orbit0.pos), precision=8)}")
```

```text title="Output"
Stored frame: BCRS, trajectory ready: False
Stored pos (au): [ 1.68577574 -1.33638885 -0.2144927 ]
```

`body_from_state.orbit0` holds the initial `BCRS` state unchanged, and `trajectory` remains `None` until you propagate
the body.

## 2. Create a `SmallBody` from `KepElement`

If your initial orbit is published as osculating Keplerian elements, construct a `KepElement` and pass `sun=` to
`SmallBody.create(...)` to translate the heliocentric ecliptic state into canonical `BCRS`:

```python
from difforb.body import EphemerisBody
from difforb.core import KepElement
from difforb.spk import set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")
sun = EphemerisBody("sun")

elements = KepElement.from_classical(
    tdb=t.tdb(),
    a=2.31,
    e=0.203,
    inc=9.30,
    node=67.70,
    peri=87.10,
    m=12.50,
)

body_from_elements = SmallBody.create(elements, sun=sun)

print(
    f"Element state frame: {elements.state().frame.name}, "
    f"pos (au): {np.array2string(np.asarray(elements.state().pos), precision=8)}"
)
print(
    f"Stored orbit0 frame: {body_from_elements.orbit0.frame.name}, "
    f"pos (au): {np.array2string(np.asarray(body_from_elements.orbit0.pos), precision=8)}"
)
```

```text title="Output"
Element state frame: HELIO_ECLIP_J2000, pos (au): [-1.82636537  0.18703007  0.28833235]
Stored orbit0 frame: BCRS, pos (au): [-1.83208881  0.05232465  0.33714587]
```

The position components change between `elements.state()` and `body_from_elements.orbit0` due to both the ecliptic-to-ICRS
axis rotation and the Solar System barycenter offset from the Sun.

## 3. Verify the stored canonical orbit back in element space

To confirm that `body_from_elements.orbit0` preserves the exact osculating orbit after conversion to `BCRS`, convert
`orbit0` back to `KepElement` with `sun=sun`:

```python
import jax.numpy as jnp

roundtrip = KepElement.from_state(body_from_elements.orbit0, sun=sun)

print(
    f"Round-trip: a={float(roundtrip.a):.6f} au, e={float(roundtrip.e):.6f}, "
    f"inc={float(jnp.rad2deg(roundtrip.inc)):.6f} deg, "
    f"node={float(jnp.rad2deg(roundtrip.node)):.6f} deg, "
    f"peri={float(jnp.rad2deg(roundtrip.peri)):.6f} deg, "
    f"M={float(jnp.rad2deg(roundtrip.m)):.6f} deg"
)
```

```text title="Output"
Round-trip: a=2.310000 au, e=0.203000, inc=9.300000 deg, node=67.700000 deg, peri=87.100000 deg, M=12.500000 deg
```

Every osculating element matches the input to all printed decimal places. This round-trip confirms that the internal
`BCRS` conversion is lossless to floating-point precision.

## See Also

- [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md): integrating
  `SmallBody` under a `ForceModel` and querying dense states.
- [States and Frame Transformations](build-and-transform-states.md): converting Cartesian states directly between
  reference frames.
- [Body and Sites API](../api/body.md): complete signatures of `SmallBody`.
