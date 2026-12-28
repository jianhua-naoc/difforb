# Optical and Vector Ephemerides

From one propagated `SmallBody`, `EphemerisGenerator` computes both **optical tables** (sky coordinates, topocentric
pointing, and observing geometry) and **state vector tables** (geometric, astrometric, and apparent relative Cartesian
states) using the same dense trajectory and one-way light-time solver.

!!! note
    The examples below reuse the propagated `SmallBody` (`body`, spanning 2025 January 2 to 2025 February 15 TDB) from
    [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md). The
    propagated span must extend earlier than `t_obs` by at least the one-way light time.

## 1. Build `EphemerisGenerator` and an optical table

Wrap the propagated `body` in `EphemerisGenerator`, choose an observing site (here Xinglong Observatory, code `"327"`), and
define a 3-day grid of UTC receive epochs.

### `optical_table(...)` and `vector_table(...)` parameters

| Method / Parameter | Default | Role |
| --- | --- | --- |
| `optical_table(t_obs, observer, ...)` | *(method)* | Compute astrometric and apparent RA/Dec, azimuth/elevation, range, elongation, phase angle, and magnitude. |
| `apply_refraction` | `False` | Apply atmospheric refraction to ground-observer apparent sky coordinates and elevation (`optical_table` only). |
| `weather` | `WeatherParams()` | Standard-atmosphere defaults, or custom `WeatherParams(temperature, pressure, humidity, wavelength)` used if `apply_refraction=True`. |
| `vector_table(t_obs, observer, grid=False)` | *(method)* | Compute geometric, astrometric, and apparent relative state vectors and one-way light time. |
| `grid` | `False` | `True` evaluates the Cartesian product over batched targets, epochs, and observers. |

```python
import numpy as np

from difforb.body import Site
from difforb.core import Time
from difforb.ephemeris import EphemerisGenerator

observer = Site.from_code("327").require_ground()
t_obs = Time.from_utc_date(2025, 1, 20, 10) + np.arange(0.0, 3.0, 1.0)

generator = EphemerisGenerator(body)
optical = generator.optical_table(t_obs, observer)

print(f"Astrometric RA/Dec (deg): {float(optical.astrometric_ra[0]):.6f}, {float(optical.astrometric_dec[0]):.6f}")
print(f"Apparent RA/Dec (deg):    {float(optical.apparent_ra[0]):.6f}, {float(optical.apparent_dec[0]):.6f}")
print(f"Azimuth / Elev (deg):     {float(optical.azimuth[0]):.6f}, {float(optical.elevation[0]):.6f}")
print(f"Delta (au) / Elong (deg): {float(optical.delta[0]):.6f}, {float(optical.elongation[0]):.6f}")
```

```text title="Output"
Astrometric RA/Dec (deg): 319.857370, -8.821690
Apparent RA/Dec (deg):    320.187462, -8.717794
Azimuth / Elev (deg):     248.401903, 10.997608
Delta (au) / Elong (deg): 3.103139, 20.258324
```

All angular fields (`astrometric_ra`, `astrometric_dec`, `apparent_ra`, `apparent_dec`, `azimuth`, `elevation`,
`elongation`, `phase_angle`) are returned in degrees, while `delta` and `r` are in au. For space-based observers,
`azimuth` and `elevation` are `NaN`, while the sky coordinates and geometry values remain valid.

## 2. Enable atmospheric refraction and custom weather

At low elevation (here 11.0 degrees above the horizon), atmospheric refraction noticeably lifts the apparent elevation.
Setting `apply_refraction=True` enables the numerical refraction model, and passing `WeatherParams` lets you supply
local observatory conditions (`temperature` in K, `pressure` in hPa/mb, `humidity` from 0 to 1, and `wavelength` in
$\mu\mathrm{m}$):

```python
from difforb.astrometry.reduction import WeatherParams

opt_refr = generator.optical_table(t_obs, observer, apply_refraction=True)

weather = WeatherParams(
    temperature=293.15,
    pressure=980.0,
    humidity=0.4,
    wavelength=0.65,
)
opt_custom = generator.optical_table(
    t_obs,
    observer,
    apply_refraction=True,
    weather=weather,
)

print(f"Elevation no refraction (deg):  {float(optical.elevation[0]):.6f}")
print(f"Elevation std refraction (deg): {float(opt_refr.elevation[0]):.6f}")
print(f"Elevation custom weather (deg): {float(opt_custom.elevation[0]):.6f}")
```

```text title="Output"
Elevation no refraction (deg):  10.997608
Elevation std refraction (deg): 11.077943
Elevation custom weather (deg): 11.072077
```

Standard atmospheric refraction raises the apparent elevation by 0.080 degrees (about 4.8 arcmin) at this 11-degree
elevation, while the warmer, lower-pressure local weather parameters reduce that shift by 0.006 degrees (21 arcsec).
Note that `weather` is applied only if `apply_refraction=True` for a ground observer.

## 3. Compute geometric, astrometric, and apparent state vectors

Calling `generator.vector_table(t_obs, observer)` returns the one-way light time (in days) together with relative
target-observer Cartesian states at all 3 Horizons-style reduction levels:

```python
vectors = generator.vector_table(t_obs, observer)

print(f"One-way light time (days): {float(vectors.light_time[0]):.9f}")
print("Geometric pos (au):  ", np.round(np.asarray(vectors.geometric.pos[0]), 8))
print("Astrometric pos (au):", np.round(np.asarray(vectors.astrometric.pos[0]), 8))
print("Apparent pos (au):   ", np.round(np.asarray(vectors.apparent.pos[0]), 8))
```

```text title="Output"
One-way light time (days): 0.017922237
Geometric pos (au):   [ 2.34425241 -1.97676764 -0.47582349]
Astrometric pos (au): [ 2.34410777 -1.97690469 -0.4758972 ]
Apparent pos (au):    [ 2.34391584 -1.97711331 -0.47597586]
```

Apparent vectors and apparent sky coordinates differ in reduction level: `vectors.apparent` applies one-way light time
and stellar aberration in ICRS, while `optical.apparent_ra` and `optical.apparent_dec` additionally include solar
gravitational light deflection, rotation to the true equator and equinox of date, and optional atmospheric refraction.

## See Also

- [Ephemeris Products](../concepts/ephemeris-products.md) and [Light-Time Model](../concepts/light-time-model.md):
  geometric, astrometric, and apparent reduction levels.
- [Planetary Radar Ephemerides](get-radar-outputs-in-monostatic-and-bistatic-geometry.md): two-way radar delay,
  Doppler shift, and pointing.
- [Elements, Apsides, and Close Approaches](elements-apsides-and-close-approaches.md): osculating elements and orbital
  events.
- [Ephemeris Products Workflow](../workflows/ephemeris-products-workflow.md): 10-year multi-product pipeline.
- [Ephemeris Products API](../api/ephemeris.md): complete signatures of `OpticalTable` and `VectorTable`.
