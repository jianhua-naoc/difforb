# Ground and Space Sites

Optical and planetary radar reductions require the observer's geocentric position and velocity in `GCRS` at each
observation epoch. DiffOrb represents all 3 classes of astronomical observers through a single `Site` class:

- **Fixed ground observatories** (such as MPC code `F51` or JPL radar code `"-14"`), whose terrestrial `ITRS`
  coordinates come from the installed MPC optical code table or the bundled JPL radar table.
- **Roving ground observers** (such as MPC code `247`), identified by `"code @ lon_deg, lat_deg, alt_m"` keys that
  pair the roving code with WGS84 coordinates.
- **Space-based observers** (such as WISE `C51` or JWST `274`), which carry instantaneous `GCRS` position and velocity
  vectors in au and $\mathrm{au}\,\mathrm{day}^{-1}$ (encoded with `#` payloads in observation keys).

!!! note
    Terrestrial `ITRS` to `GCRS` transformations use the local EOP table from
    [Earth Orientation Data (EOP)](configure-earth-orientation-data.md). Transforming a site state into `BCRS` or a
    heliocentric frame also requires a planetary SPK kernel.

## `Site` Constructors

| Constructor | Category | Role |
| --- | --- | --- |
| `Site.from_code(keys)` | Ground (fixed or roving) | Resolve 1 or more MPC or JPL observatory codes (or roving `"code @ lon, lat, alt"` keys). |
| `Site.from_geodetic(lon, lat, alt, type=WGS84)` | Ground | Build a ground site from east longitude (deg), geodetic latitude (deg), and ellipsoid height (m). |
| `Site.from_geocentric(lon, parallax_const1, parallax_const2, type=WGS84)` | Ground | Build a ground site from east longitude (deg) and MPC geocentric constants $\rho\cos\phi'$ and $\rho\sin\phi'$ (in Earth radii). |
| `Site.from_itrs(itrs)` | Ground | Wrap an existing `ITRS` terrestrial position object. |
| `Site.from_state(state)` | Space | Build a space `Site` from a canonical `GCRS` `State`. |
| `Site.from_gcrs(pos_au, vel_au_per_d=None)` | Space | Build a space `Site` directly from `GCRS` position (au) and optional velocity ($\mathrm{au}\,\mathrm{day}^{-1}$) arrays. |

Calling `.require_ground()` validates that every entry in the resolved `Site` is terrestrial before reading ground-only
attributes such as `site.ground_itrs`.

## 1. Create ground sites from codes, roving keys, or coordinates

Pass any standard MPC optical code (`"F51"`), JPL radar code (`"-14"`), or roving observer key
(`"247 @ lon_deg, lat_deg, alt_m"`) to `Site.from_code(...)`. For custom observing sites without an observatory code,
use `Site.from_geodetic(...)` or `Site.from_geocentric(...)`:

```python
import jax.numpy as jnp
import numpy as np

from difforb.body import Site

f51 = Site.from_code("F51").require_ground()
roving = Site.from_code("247 @ 120.0, 30.0, 1000.0").require_ground()
geodetic = Site.from_geodetic(120.0, 30.0, 1000.0).require_ground()
geocentric = Site.from_geocentric(120.0, 0.75, 0.4330127019).require_ground()

print(
    f"F51: lon={float(jnp.rad2deg(f51.itrs_lon)):.5f} deg, "
    f"lat={float(jnp.rad2deg(f51.ground_itrs.geodetic_lat)):.5f} deg, "
    f"alt={float(f51.ground_itrs.geodetic_alt):.1f} m"
)
print(
    f"Roving: is_ground={bool(roving.is_ground)}, is_roving={bool(roving.is_roving_ground)}, "
    f"lon={float(jnp.rad2deg(roving.itrs_lon)):.4f} deg, "
    f"lat={float(jnp.rad2deg(roving.ground_itrs.geodetic_lat)):.4f} deg, "
    f"alt={float(roving.ground_itrs.geodetic_alt):.1f} m"
)
print(
    f"Geodetic: lon={float(jnp.rad2deg(geodetic.itrs_lon)):.4f} deg, "
    f"lat={float(jnp.rad2deg(geodetic.ground_itrs.geodetic_lat)):.4f} deg, "
    f"alt={float(geodetic.ground_itrs.geodetic_alt):.1f} m"
)
print(
    f"Geocentric: lon={float(jnp.rad2deg(geocentric.itrs_lon)):.4f} deg, "
    f"ITRS pos (m)={np.array2string(np.asarray(geocentric.ground_itrs.pos), precision=3)}"
)
```

```text title="Output"
F51: lon=203.74409 deg, lat=20.70723 deg, alt=3067.7 m
Roving: is_ground=True, is_roving=True, lon=120.0000 deg, lat=30.0000 deg, alt=1000.0 m
Geodetic: lon=120.0000 deg, lat=30.0000 deg, alt=1000.0 m
Geocentric: lon=120.0000 deg, ITRS pos (m)=[-2391801.375  4142721.503  2761814.335]
```

Pan-STARRS1 (`F51`) resolves directly from the installed MPC observatory code table to Haleakala (203.74409 degrees
east, 20.70723 degrees north, 3067.7 m elevation), while roving code `247` parses the inline WGS84 coordinates
(`Site.from_code(...)` accepts `@` payloads only for codes registered as roving sites). All 4 ground constructors
store the terrestrial position in the same `ITRS` Cartesian field (`ground_itrs.pos`, in meters). Note that
`from_geodetic` and `from_geocentric` take longitude (and latitude) in degrees, while `site.itrs_lon` and
`site.ground_itrs.geodetic_lat` are in radians.

## 2. Evaluate a ground site in canonical `GCRS`

Calling `site.state(t)` transforms the terrestrial position and rotational velocity into `GCRS` in au and
$\mathrm{au}\,\mathrm{day}^{-1}$ (since `frame` defaults to `GCRS`). Pass a full `Time` object (not `TDBView`), since `site.state(...)` derives `UT1`
and Earth-rotation matrices internally from `t`:

### `Site.state(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `t` | *(required)* | Scalar or batched `Time` epoch. |
| `frame` | `GCRS` | Target `Frame` (non-`GCRS` frames require a registered SPK ephemeris or explicit `earth=` or `sun=`). |
| `sun` *(keyword-only)* | `None` | Optional `EphemerisBody("sun")` for heliocentric frames. Defaults to `EphemerisBody("sun")` from the registered SPK ephemeris if `None`. |
| `earth` *(keyword-only)* | `None` | Optional `EphemerisBody("earth")` for non-`GCRS` frames. Defaults to `EphemerisBody("earth")` from the registered SPK ephemeris if `None`. |
| `grid` *(keyword-only)* | `False` | `True` evaluates the Cartesian product of batched sites and batched epochs. |

```python
from difforb.core import Time

t = Time.from_utc_date(2025, 1, 2, 3, 4, 5.678)
site_gcrs = geodetic.state(t)

print(f"GCRS pos (au):   {np.array2string(np.asarray(site_gcrs.pos), precision=8)}")
print(f"GCRS vel (au/d): {np.array2string(np.asarray(site_gcrs.vel), precision=8)}")
```

```text title="Output"
GCRS pos (au):   [-1.42228188e-06 -3.69298055e-05  2.12007214e-05]
GCRS vel (au/d): [ 2.32676039e-04 -9.28549867e-06 -5.65110289e-07]
```

The geocentric distance is $\|\mathbf{r}\| \approx 4.26 \times 10^{-5}\,\mathrm{au}$ (roughly 6374 km, Earth's radius
plus 1000 m altitude at 30 degrees latitude), and the diurnal rotational speed is
$\|\mathbf{v}\| \approx 2.33 \times 10^{-4}\,\mathrm{au}\,\mathrm{day}^{-1}$ (about $403\,\mathrm{m}\,\mathrm{s}^{-1}$).

## 3. Create a space `Site` and reuse its `GCRS` state

Space-based observers supply instantaneous `GCRS` vectors rather than terrestrial coordinates. Construct a space `Site`
from a `GCRS` `State` via `Site.from_state(...)` or directly from arrays via `Site.from_gcrs(...)`. Note that a space
`Site` does not propagate a spacecraft orbit. It stores the supplied `GCRS` vectors (`gcrs_pos`, `gcrs_vel`) and reuses
them through the same `site.state(t, frame=...)` interface:

```python
from difforb.core import GCRS, State

t_sat = Time.from_tdb_date(2025, 1, 2)
sat_gcrs = State(
    tdb=t_sat.tdb(),
    pos=[1.0e-4, 2.0e-4, -3.0e-4],
    vel=[1.0e-6, -2.0e-6, 3.0e-6],
    frame=GCRS,
)

space = Site.from_state(sat_gcrs)
sp_state = space.state(t_sat)
space_from_arr = Site.from_gcrs(
    [1.0e-4, 2.0e-4, -3.0e-4],
    [1.0e-6, -2.0e-6, 3.0e-6],
)

print(f"Space shape: {space.shape}, is_space={bool(space.is_space)}")
print(f"GCRS pos (au):   {np.array2string(np.asarray(sp_state.pos), precision=6)}")
print(f"GCRS vel (au/d): {np.array2string(np.asarray(sp_state.vel), precision=6)}")
print(f"Stored pos matches: {bool(jnp.allclose(space.gcrs_pos, space_from_arr.gcrs_pos))}")
print(f"Stored vel matches: {bool(jnp.allclose(space.gcrs_vel, space_from_arr.gcrs_vel))}")
```

```text title="Output"
Space shape: (), is_space=True
GCRS pos (au):   [ 0.0001  0.0002 -0.0003]
GCRS vel (au/d): [ 1.e-06 -2.e-06  3.e-06]
Stored pos matches: True
Stored vel matches: True
```

Both constructors produce identical `gcrs_pos` and `gcrs_vel` arrays (`Site.from_state(...)` requires a `GCRS`
`State`). In `EphemerisGenerator.optical_table(...)`, a space `Site` skips atmospheric refraction and returns `NaN` for
`azimuth` and `elevation`. During observation grouping (weighting, debiasing, and residual summaries), fixed ground
observatories group by code, roving observers group by code plus coordinates, and space observatories group by
spacecraft code independent of instantaneous orbital position.

## See Also

- [Earth Rotation and Orientation Parameters](../concepts/earth-rotation-and-orientation-parameters.md) and
  [Earth Rotation Matrices](get-earth-rotation-quantities-and-matrices.md): terrestrial-to-celestial transformations.
- [Optical and Vector Ephemerides](get-optical-outputs-in-observer-and-vector-modes.md) and
  [Planetary Radar Ephemerides](get-radar-outputs-in-monostatic-and-bistatic-geometry.md): passing `Site` into
  `EphemerisGenerator`.
- [Batch Inputs and Grid Evaluation](use-batch-inputs-across-difforb-apis.md): evaluating batched sites over multiple
  epochs.
- [Body and Sites API](../api/body.md): complete signatures of `Site`.
