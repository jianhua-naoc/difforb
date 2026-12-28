# Keplerian Elements

Orbital catalogs and minor-planet databases typically publish osculating heliocentric Keplerian elements, while
numerical integrators propagate barycentric Cartesian states. DiffOrb bridges both representations through `KepElement`
(in the heliocentric ecliptic-of-J2000.0 frame) and `State`.

## 1. Create elements from classical orbital parameters

`KepElement.from_classical(...)` accepts a `TDBView` epoch (`t.tdb()`), semimajor axis `a` in au, eccentricity `e`,
and the 4 classical angles (`inc`, `node`, `peri`, `m`). Angles are interpreted in degrees by default.

### `KepElement.from_classical(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `tdb` | *(required)* | `TDBView` epoch (`t.tdb()`). |
| `a` | *(required)* | Semimajor axis in au. |
| `e` | *(required)* | Orbital eccentricity. |
| `inc` | *(required)* | Inclination (degrees if `degrees=True`, radians if `degrees=False`). |
| `node` | *(required)* | Longitude of ascending node (degrees or radians). |
| `peri` | *(required)* | Argument of perihelion (degrees or radians). |
| `m` | *(required)* | Mean anomaly at `tdb` (degrees or radians). |
| `degrees` | `True` | Interpret angular inputs in degrees (`True`) or radians (`False`). |

```python
from difforb.core import KepElement, Time

t = Time.from_tdb_date(2025, 1, 2)

elements = KepElement.from_classical(
    tdb=t.tdb(),
    a=2.31,
    e=0.203,
    inc=9.30,
    node=67.70,
    peri=87.10,
    m=12.50,
)

print(
    f"Shape: {elements.shape}, a={float(elements.a):.6f} au, "
    f"p={float(elements.p):.8f} au, perit_jd={float(elements.perit_jd):.6f}"
)
```

```text title="Output"
Shape: (), a=2.310000 au, p=2.21480721 au, perit_jd=2461915.351949
```

`KepElement` stores the semilatus rectum $p = a(1 - e^2)$ (2.21480721 au here) rather than $a$, which keeps the
representation smooth for parabolic and hyperbolic orbits. The property `elements.a` derives the semimajor axis from
$p$ and $e$, and `elements.perit_jd` gives the perihelion passage epoch in TDB JD (`NaN` for non-periodic orbits).

## 2. Convert elements to a Cartesian `State`

Calling `elements.state()` transforms the osculating elements into their canonical Cartesian frame,
`HELIO_ECLIP_J2000` (heliocentric ecliptic of J2000.0):

```python
import numpy as np

state = elements.state()

print(f"Frame:      {state.frame.name}")
print(f"Pos (au):   {np.array2string(np.asarray(state.pos), precision=8)}")
print(f"Vel (au/d): {np.array2string(np.asarray(state.vel), precision=8)}")
```

```text title="Output"
Frame:      HELIO_ECLIP_J2000
Pos (au):   [-1.82636537  0.18703007  0.28833235]
Vel (au/d): [-0.00225557 -0.01360199 -0.00050347]
```

This Cartesian state can be inspected directly or transformed to `BCRS`, `HELIO_ICRS`, or `GCRS` (see
[States and Frame Transformations](build-and-transform-states.md)).

## 3. Recover elements from a Cartesian `State`

`KepElement.from_state(state, *, sun=None, earth=None)` converts any frame-aware Cartesian `State` back into
osculating heliocentric Keplerian elements. Since `state` is already in `HELIO_ECLIP_J2000`, neither `sun` nor `earth`
is required here. For any `State` not already in `HELIO_ECLIP_J2000` (including `HELIO_ICRS` and `HELIO_J2000`, since
`State.to(...)` routes through `SSB`), pass keyword-only `sun=` (and `earth=` for `GCRS` inputs):

```python
import jax.numpy as jnp

recovered = KepElement.from_state(state)

print(
    f"Recovered: a={float(recovered.a):.6f} au, e={float(recovered.e):.6f}, "
    f"inc={float(jnp.rad2deg(recovered.inc)):.6f} deg, "
    f"node={float(jnp.rad2deg(recovered.node)):.6f} deg, "
    f"peri={float(jnp.rad2deg(recovered.peri)):.6f} deg, "
    f"M={float(jnp.rad2deg(recovered.m)):.6f} deg, "
    f"period={float(recovered.period):.3f} d"
)
```

```text title="Output"
Recovered: a=2.310000 au, e=0.203000, inc=9.300000 deg, node=67.700000 deg, peri=87.100000 deg, M=12.500000 deg, period=1282.379 d
```

All 6 classical elements recover their input values to machine precision, and `recovered.period` returns the Keplerian
orbital period (1282.379 days). Note that stored angles on `KepElement` (`inc`, `node`, `peri`, `m`) are always in
radians.

## 4. Supply angular inputs in radians

If your upstream data is already in radians, pass `degrees=False`:

```python
elements_rad = KepElement.from_classical(
    tdb=t.tdb(),
    a=2.31,
    e=0.203,
    inc=jnp.deg2rad(9.30),
    node=jnp.deg2rad(67.70),
    peri=jnp.deg2rad(87.10),
    m=jnp.deg2rad(12.50),
    degrees=False,
)

print(f"Max state diff (deg vs rad): {float(jnp.max(jnp.abs(elements_rad.state().array - state.array))):.3e}")
```

```text title="Output"
Max state diff (deg vs rad): 0.000e+00
```

Both construction paths produce bitwise-identical Cartesian states.

## See Also

- [Keplerian Elements](../concepts/keplerian-elements.md): semilatus rectum parameterization and coordinate
  singularities.
- [SmallBody Initialization](create-a-smallbody-from-state-or-elements.md): initializing a `SmallBody` from
  `KepElement`.
- [States and Frame Transformations](build-and-transform-states.md): converting `elements.state()` into `BCRS`,
  `HELIO_ICRS`, or `GCRS`.
- [Keplerian Elements API](../api/core.md) and [State API](../api/state.md): all `KepElement` constructors (including
  `from_true_anomaly` and `from_equinoctial`).
