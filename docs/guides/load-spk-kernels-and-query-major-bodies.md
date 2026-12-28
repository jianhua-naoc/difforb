# SPK Kernels and Major Bodies

DiffOrb evaluates planetary and perturbing-asteroid states directly in JAX from NAIF SPK kernels (such as JPL DE441
and SB441-N16) rather than binding to a single hard-coded ephemeris. You can register one process-local default
ephemeris with `set_default_ephemeris(...)` or pass an explicit `Ephemeris` instance wherever multiple kernel sets must
coexist.

!!! note
    The examples below require at least one local SPK kernel such as `de441.bsp` (and optionally `sb441-n16.bsp` for
    the 16 large main-belt asteroid perturbers).

## 1. Register single or merged SPK kernels

The simplest workflow configures one process-local default ephemeris via `set_default_ephemeris(...)` (separate worker
processes must each register their own ephemeris). Downstream components (`EphemerisBody`, `DynamicSystem`,
`SmallBody`, and `OrbitEstimator`) automatically read from this default ephemeris unless an explicit `Ephemeris` is
supplied.

### `set_default_ephemeris(...)` and `Ephemeris(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `ephemeris` / `filepath` | *(required)* | One SPK file path, a sequence of SPK paths merged into one ephemeris graph, or (for `set_default_ephemeris`) an existing `Ephemeris` object. |
| `load_window` | `"default"` | Inclusive `(t_start, t_end)` pair of scalar `TDBView` epochs restricting loaded SPK segments. `"default"` loads 1800 January 1 through 2200 January 1 TDB, and `None` loads the full kernel coverage. Keyword-only in `set_default_ephemeris(...)`, where it cannot be combined with an existing `Ephemeris` object. |

```python
from difforb.spk import load_default_ephemeris, set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")
eph = load_default_ephemeris()
print("DE441 bodies (first 12):", eph.available_bodies[:12])
print("DE441 total bodies:", len(eph.available_bodies))

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])
eph_merged = load_default_ephemeris()
asteroids = [b for b in eph_merged.available_bodies if b in ("CERES", "VESTA", "PALLAS", "JUNO")]
print("Merged total bodies:", len(eph_merged.available_bodies), "sample asteroids:", asteroids)
```

```text title="Output"
DE441 bodies (first 12): ['VENUS BARYCENTER', 'VENUS', 'MERCURY BARYCENTER', 'MERCURY', 'EARTH BARYCENTER', 'EARTH', 'MOON', 'SOLAR SYSTEM BARYCENTER', 'SUN', 'PLUTO BARYCENTER', 'NEPTUNE BARYCENTER', 'URANUS BARYCENTER']
DE441 total bodies: 15
Merged total bodies: 31 sample asteroids: ['CERES', 'JUNO', 'PALLAS', 'VESTA']
```

Inspecting `eph.available_bodies` is the most reliable way to verify exact body spellings in your loaded kernels.
DiffOrb uppercases input names internally. However, it does not invent aliases. For example, `"earth"`, `"sun"`, and
`"mars barycenter"` match `EARTH`, `SUN`, and `MARS BARYCENTER`, while `"mars"` will only succeed if `MARS` itself is
present in `available_bodies`.

## 2. Query major-body states with `EphemerisBody`

`EphemerisBody` resolves one body from the active ephemeris, chains the required SPK segments back to the Solar System
barycenter, and caches the segment path for fast repeated evaluation.

Call `.state(tdb, frame=..., sun=...)` with a `TDBView` (`t.tdb()`, not a bare `Time`, as described in
[Time Objects and Scales](work-with-time-objects-and-scales.md)):

```python
import numpy as np

from difforb.body import EphemerisBody
from difforb.core import HELIO_ICRS, Time

t = Time.from_tdb_date(2025, 1, 2)

earth = EphemerisBody("earth")
sun = EphemerisBody("sun")
mars = EphemerisBody("mars barycenter")

earth_bcrs = earth.state(t.tdb())
mars_helio = mars.state(t.tdb(), frame=HELIO_ICRS, sun=sun)

print("Earth BCRS pos (au):      ", np.round(np.asarray(earth_bcrs.pos), 8))
print("Mars HELIO_ICRS pos (au): ", np.round(np.asarray(mars_helio.pos), 8))
print("Earth merged SPK segments:", len(earth.segments))
```

```text title="Output"
Earth BCRS pos (au):       [-0.20158253  0.87956107  0.38147617]
Mars HELIO_ICRS pos (au):  [-0.53437915  1.37836443  0.64663682]
Earth merged SPK segments: 2
```

Here `earth.state(t.tdb())` returns Earth's canonical barycentric state in BCRS, chained automatically over 2 SPK
segments (`EARTH -> EARTH BARYCENTER -> SOLAR SYSTEM BARYCENTER`). Passing `frame=HELIO_ICRS, sun=sun` evaluates the
native BCRS state and translates it to heliocentric ICRS.

## 3. Restrict memory usage with `load_window` and explicit `Ephemeris`

DiffOrb preloads SPK Chebyshev segments into memory to keep JAX evaluation fast. By default (`load_window="default"`),
`Ephemeris` and `set_default_ephemeris` load 1800 January 1 through 2200 January 1 TDB to keep multi-millennium kernels
such as DE441 compact in memory. Pass a narrower `load_window=(window_start, window_end)` (a pair of `TDBView` epochs
with enough margin for light-time iteration and integration endpoints) for minimal memory footprint, or pass
`load_window=None` if you need the full kernel span.

If you need multiple independent kernel configurations in one Python process without modifying the process-local
default, construct an explicit `Ephemeris` and pass `eph=` directly to `EphemerisBody`:

```python
from difforb.spk import Ephemeris

window_start = Time.from_tdb_jd(2460740.0, 0.0).tdb()
window_end = Time.from_tdb_jd(2460742.0, 0.0).tdb()

eph_win = Ephemeris("/path/to/de441.bsp", load_window=(window_start, window_end))
earth_win = EphemerisBody("earth", eph=eph_win)

t_query = Time.from_tdb_jd(2460741.0, 0.0).tdb()
print("Windowed Earth BCRS pos (au):", np.round(np.asarray(earth_win.state(t_query).pos), 8))
```

```text title="Output"
Windowed Earth BCRS pos (au): [-0.96719306  0.21829149  0.09481601]
```

## See Also

- [Dynamical Models](../concepts/dynamical-models.md): perturbing-body ephemerides in the force model.
- [Force Models and Dynamic Systems](configure-force-models-and-dynamic-systems.md): assembling standard, extended, and
  custom dynamical systems.
- [States and Frame Transformations](build-and-transform-states.md): frame conversions using SPK-backed Sun and Earth
  bodies.
- [SPK Ephemerides API](../api/spk.md) and [Body and Sites API](../api/body.md): exact signatures.
