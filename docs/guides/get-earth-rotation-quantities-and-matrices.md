# Earth Rotation Matrices

Transforming terrestrial observatory coordinates from the International Terrestrial Reference System (`ITRS`) to the
Geocentric Celestial Reference System (`GCRS`) combines polar motion, the Earth Rotation Angle (`ERA`), and celestial
intermediate-pole precession and nutation. DiffOrb exposes every scalar quantity and $3 \times 3$ rotation matrix as
properties on `Time` (all angular properties are returned in radians, and `t.ERA` is a scalar angle rather than a
matrix).

!!! note
    Modern polar-motion and nutation-correction properties use the local EOP table from
    [Earth Orientation Data (EOP)](configure-earth-orientation-data.md).

## 1. Read scalar Earth-rotation quantities

Every `Time` object exposes interpolated EOP angles and `ERA` directly in radians:

| Property | Units | Role |
| --- | --- | --- |
| `t.xpole`, `t.ypole` | rad | Polar-motion coordinates interpolated from EOP data. |
| `t.cor_delta_longitude`, `t.cor_delta_obliquity` | rad | Nutation corrections ($\delta\psi$, $\delta\varepsilon$) interpolated from EOP data. |
| `t.ERA` | rad | Earth Rotation Angle evaluated from `UT1` (scalar angle, not a matrix). |

```python
import jax.numpy as jnp

from difforb.core import Time

t = Time.from_utc_date(2025, 1, 2, 3, 4, 5.678)

print(
    f"Polar motion (arcsec): "
    f"x_p={float(jnp.rad2deg(t.xpole) * 3600.0):+.6f}, "
    f"y_p={float(jnp.rad2deg(t.ypole) * 3600.0):+.6f}"
)
print(
    f"Nutation corr (mas):   "
    f"dPsi={float(jnp.rad2deg(t.cor_delta_longitude) * 3600.0 * 1000.0):+.6f}, "
    f"dEps={float(jnp.rad2deg(t.cor_delta_obliquity) * 3600.0 * 1000.0):+.6f}"
)
print(f"ERA (rad):             {float(t.ERA):.12f} ({float(jnp.rad2deg(t.ERA)):.6f} deg)")
```

```text title="Output"
Polar motion (arcsec): x_p=+0.142860, y_p=+0.304986
Nutation corr (mas):   dPsi=+0.755613, dEps=-0.309439
ERA (rad):             2.578107797847 (147.714696 deg)
```

These values match the EOP verification at the same epoch in
[Earth Orientation Data (EOP)](configure-earth-orientation-data.md), with `ERA` at 2.578107797847 rad
(147.714696 degrees).

## 2. Inspect CIO-based matrices (`ITRS` $\leftrightarrow$ `GCRS`)

DiffOrb uses the CIO-based chain for ground-site `ITRS` to `GCRS` transformations and exposes each $3 \times 3$ matrix
pair directly:

| Property | Mapping |
| --- | --- |
| `t.inversed_polar_motion_matrix` | `ITRS` $\to$ `TIRS` |
| `t.polar_motion_matrix` | `TIRS` $\to$ `ITRS` |
| `t.gcrs_to_cirs_matrix` | `GCRS` $\to$ `CIRS` |
| `t.cirs_to_gcrs_matrix` | `CIRS` $\to$ `GCRS` |

```python
import numpy as np

itrs_to_tirs = t.inversed_polar_motion_matrix
tirs_to_itrs = t.polar_motion_matrix
gcrs_to_cirs = t.gcrs_to_cirs_matrix
cirs_to_gcrs = t.cirs_to_gcrs_matrix

print("ITRS -> TIRS row 0:", np.array2string(np.asarray(itrs_to_tirs[0]), precision=8))
print("CIRS -> GCRS row 0:", np.array2string(np.asarray(cirs_to_gcrs[0]), precision=8))
print(
    f"Polar-motion round-trip max error: "
    f"{float(jnp.max(jnp.abs(itrs_to_tirs @ tirs_to_itrs - jnp.eye(3)))):.3e}"
)
print(
    f"CIO round-trip max error:          "
    f"{float(jnp.max(jnp.abs(gcrs_to_cirs @ cirs_to_gcrs - jnp.eye(3)))):.3e}"
)
```

```text title="Output"
ITRS -> TIRS row 0: [ 1.00000000e+00  5.79983012e-11 -6.92603270e-07]
CIRS -> GCRS row 0: [ 9.99997047e-01 -8.50292043e-08  2.43017187e-03]
Polar-motion round-trip max error: 2.220e-16
CIO round-trip max error:          7.763e-20
```

Both forward/inverse matrix pairs satisfy $\mathbf{R}\mathbf{R}^{-1} = \mathbf{I}$ to machine precision
($2.22 \times 10^{-16}$ and $7.76 \times 10^{-20}$).

## 3. Inspect classical equinox-based matrices

For comparisons with equinox-based reduction formulas or apparent true-of-date coordinates, `Time` also exposes the
IAU 2006/2000A frame-bias-plus-precession and nutation matrices:

- `t.precession_bias_matrix`: maps `GCRS` to the mean equator and equinox of date.
- `t.nutation_matrix`: maps the mean equator and equinox of date to the true equator and equinox of date.

```python
print("Precession-bias row 0:", np.array2string(np.asarray(t.precession_bias_matrix[0]), precision=8))
print("Nutation row 0:       ", np.array2string(np.asarray(t.nutation_matrix[0]), precision=8))
```

```text title="Output"
Precession-bias row 0: [ 0.99998142 -0.0055914  -0.00242929]
Nutation row 0:        [ 1.00000000e+00 -1.49506158e-06 -6.48087325e-07]
```

Multiplying `t.nutation_matrix @ t.precession_bias_matrix` transforms a `GCRS` direction vector into the true equator
and equinox of date used for apparent equatorial coordinates.

## See Also

- [Earth Rotation and Orientation Parameters](../concepts/earth-rotation-and-orientation-parameters.md): IAU 2006/2000A
  CIO-based and equinox-based transformation chains.
- [Ground and Space Sites](create-ground-and-space-sites.md): applying Earth rotation automatically to terrestrial
  observatories.
- [Time API](../api/time.md): complete matrix and scalar properties.
