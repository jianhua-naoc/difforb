# Elements, Apsides, and Close Approaches

Once a `SmallBody` carries a propagated dense trajectory, `EphemerisGenerator` extracts osculating heliocentric
Keplerian elements at arbitrary epochs and locates orbital events (perihelion or aphelion passages with `find_apsides`,
and planetary close approaches with `find_close_approaches`) without re-integrating the trajectory. The examples below
propagate **2025 BC10** over 2025 January to July TDB to sample osculating elements and locate its May 2025 perihelion
and April 2025 Earth close approach.

!!! note
    The examples below require planetary (`de441.bsp`) and asteroid (`sb441-n16.bsp`) SPK kernels (see
    [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. Propagate the target and build `EphemerisGenerator`

Propagate **2025 BC10** over a span that encloses both the requested element epochs and the full event-search interval:

```python
import jax.numpy as jnp

from difforb.body import EphemerisBody, SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.ephemeris import EphemerisGenerator
from difforb.integrator import GaussRadauIntegrator
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

t0 = Time.from_tdb_jd(2460741.0, 0.5)
state0 = State(
    tdb=t0.tdb(),
    pos=[-1.371967972861946, 0.1083567046426632, 0.0990169921209984],
    vel=[0.01066683288761389, -0.01158077078726909, -0.006522676597241548],
    frame=BCRS,
)

force_model = DynamicSystem.from_extended_system().build_force_model()
integrator = GaussRadauIntegrator()
body = SmallBody.create(state0).propagate(
    Time.from_tdb_date(2025, 1, 1).tdb(),
    Time.from_tdb_date(2025, 7, 1).tdb(),
    force_model,
    integrator,
)
generator = EphemerisGenerator(body)
```

### `elements_table`, `find_apsides`, and `find_close_approaches` parameters

| Method | Signature | Role |
| --- | --- | --- |
| `elements_table` | `(tdb, grid=False)` | Evaluate osculating heliocentric ecliptic-of-J2000.0 `KepElement` at scalar or batched `TDBView` epochs. |
| `find_apsides` | `(t_start, t_end, center, max_events=5, grid=False)` | Locate periapsis and apoapsis passages relative to `center` (`EphemerisBody`), returning an `ApsidesTable`. |
| `find_close_approaches` | `(t_start, t_end, center, max_distance=0.5, max_events=5, grid=False)` | Locate local distance minima below `max_distance` (in au) relative to `center`, returning a `CloseApproachTable`. |

## 2. Sample osculating elements with `elements_table(...)`

Evaluate osculating heliocentric elements on 2025 February 1, April 5, and June 1 TDB:

```python
t_el = Time.from_tdb_date([2025, 2025, 2025], [2, 4, 6], [1, 5, 1]).tdb()
elems = generator.elements_table(t_el)

print("Elements shape:", elems.shape)
for i, label in enumerate(["2025-02-01", "2025-04-05", "2025-06-01"]):
    print(
        f"  {label} TDB: a={float(elems.a[i]):.6f} au, e={float(elems.e[i]):.6f}, "
        f"i={float(jnp.rad2deg(elems.inc[i])):.4f} deg, "
        f"node={float(jnp.rad2deg(elems.node[i])):.4f} deg, "
        f"peri={float(jnp.rad2deg(elems.peri[i])):.4f} deg, "
        f"M={float(jnp.rad2deg(elems.m[i])):.4f} deg"
    )
```

```text title="Output"
Elements shape: (3,)
  2025-02-01 TDB: a=2.110846 au, e=0.747835, i=4.9845 deg, node=17.3735 deg, peri=272.1618 deg, M=324.7629 deg
  2025-04-05 TDB: a=2.112967 au, e=0.748061, i=4.9864 deg, node=17.3711 deg, peri=272.1444 deg, M=345.0361 deg
  2025-06-01 TDB: a=2.113836 au, e=0.748060, i=4.9864 deg, node=17.3667 deg, peri=272.1159 deg, M=3.3265 deg
```

The returned `KepElement` has batch shape `(3,)`. Earth's gravitational perturbation during the early April close
approach shifts the osculating semimajor axis from 2.110846 au in February to 2.113836 au in June, while the mean
anomaly crosses 0 degrees (perihelion) between April 5 and June 1.

## 3. Find heliocentric apsides with `find_apsides(...)`

Event tables allocate a fixed `max_events` buffer for JAX compatibility and expose `.valid`, `.periapsis`, and
`.apoapsis` filters to extract detected events:

```python
sun = EphemerisBody("sun")
t_search_start = Time.from_tdb_date(2025, 1, 5).tdb()
t_search_end = Time.from_tdb_date(2025, 6, 25).tdb()

apsides = generator.find_apsides(t_search_start, t_search_end, sun, max_events=4)
peri = apsides.periapsis

print(f"Raw buffer shape: {apsides.shape}, valid={len(apsides.valid.distance)}, perihelion={len(peri.distance)}, aphelion={len(apsides.apoapsis.distance)}")
print(f"Perihelion: epoch={peri.t_apsides[0].iso_string} TDB, r={float(peri.distance[0]):.6f} au")
```

```text title="Output"
Raw buffer shape: (4,), valid=1, perihelion=1, aphelion=0
Perihelion: epoch=2025-05-21 15:03:41.139 TDB, r=0.532559 au
```

**2025 BC10** reaches perihelion on 2025 May 21 at 15:03:41.139 TDB at 0.532559 au from the Sun, matching
$q = a(1 - e) \approx 2.1138 \times (1 - 0.74806) = 0.5326$ au.

## 4. Find planetary close approaches with `find_close_approaches(...)`

Passing `earth = EphemerisBody("earth")` and `max_distance=0.2` locates all Earth approaches closer than 0.2 au inside
the search window:

```python
earth = EphemerisBody("earth")
close = generator.find_close_approaches(
    t_search_start,
    t_search_end,
    earth,
    max_distance=0.2,
    max_events=4,
)

AU_KM = 149_597_870.7
print(f"Raw buffer shape: {close.shape}, valid={len(close.valid.distance)}")
for i in range(len(close.valid.distance)):
    d_au = float(close.valid.distance[i])
    d_km = d_au * AU_KM
    v_aud = float(close.valid.relative_velocity[i])
    v_kms = v_aud * AU_KM / 86400.0
    print(
        f"  epoch={close.valid.t_close[i].iso_string} TDB  "
        f"dist={d_au:.6f} au ({d_km:,.0f} km)  "
        f"v_rel={v_aud:.6f} au/d ({v_kms:.3f} km/s)"
    )
```

```text title="Output"
Raw buffer shape: (4,), valid=1
  epoch=2025-04-05 10:11:46.559 TDB  dist=0.024773 au (3,705,983 km)  v_rel=0.013239 au/d (22.923 km/s)
```

The closest Earth approach occurs on 2025 April 5 at 10:11:46.559 TDB at 0.024773 au (3,705,983 km, about 9.6 lunar
distances) with a relative speed of 22.923 $\mathrm{km}\,\mathrm{s}^{-1}$, during the Goldstone radar observing
window.

!!! note
    Unfilled slots up to `max_events` contain padding entries. Always filter with `.valid` (or `.periapsis` /
    `.apoapsis` on `ApsidesTable`), keep `t_start` and `t_end` strictly inside the propagated interval,
    and increase `max_events` on multi-decade arcs to avoid truncating later passages.

## See Also

- [Ephemeris Products](../concepts/ephemeris-products.md): definitions of osculating-element, apsides, and
  close-approach tables.
- [Optical and Vector Ephemerides](get-optical-outputs-in-observer-and-vector-modes.md) and
  [Planetary Radar Ephemerides](get-radar-outputs-in-monostatic-and-bistatic-geometry.md): observer-based tables from
  the same `generator`.
- [Ephemeris Products Workflow](../workflows/ephemeris-products-workflow.md): 10-year end-to-end ephemeris pipeline.
- [Ephemeris Products API](../api/ephemeris.md): complete signatures of `ApsidesTable` and `CloseApproachTable`.
