# Earth Orientation Data (EOP)

High-precision `UT1` conversions and Earth-rotation transformations rely on tabulated Earth Orientation Parameters (EOP)
from the International Earth Rotation and Reference Systems Service (IERS). DiffOrb reads these parameters from a local
EOP file managed by `difforb.core.eop` and caches the parsed table for the current Python process.

!!! note
    Network access is required only for `update_eop()` or `python -m difforb.data install eop --force`. To print the
    active DiffOrb data directory from a shell, run `python -m difforb.data dir`.

## 1. Check local EOP coverage

Call `load_default_eop_file()` to read the installed local EOP table without triggering any network request. If the
local file is missing, this call raises `DataNotInstalledError` (a subclass of `FileNotFoundError`):

```python
from difforb.core import Time
from difforb.core.eop import load_default_eop_file

eop = load_default_eop_file()

start = Time.from_utc_jd(float(eop.final_date_range[0]), 0.0)
end = Time.from_utc_jd(float(eop.final_date_range[1]), 0.0)

print(f"Samples:          {len(eop.tt_jds)}")
print(f"Final range UTC:  {start.utc.iso_string} -> {end.utc.iso_string}")
```

```text title="Output"
Samples:          23525
Final range UTC:  1962-01-01 00:00:00.000 -> 2026-05-29 00:00:00.000
```

The exact end date depends on the local file installed on your machine. For recent optical or planetary radar
observations, check that the final-data range covers all observation epochs in your dataset.

## 2. Update the default EOP file

If the local EOP file is missing or outdated, call `update_eop()` to download the latest IERS EOP table and refresh
the cached table for the current Python process:

```python
from difforb.core.eop import update_eop

eop = update_eop()
print(f"Updated final range end JD: {float(eop.final_date_range[1]):.1f}")
```

You can perform the same update from the command line before running scripts:

```bash
python -m difforb.data install eop --force
```

In offline environments, keep the installed local file or transfer an updated copy into the DiffOrb data directory.

## 3. Verify EOP values at one modern epoch

Once the local EOP table is available, evaluate a `Time` epoch to confirm that `UT1 - UTC`, polar motion
(`xpole`, `ypole`), and the celestial pole offsets (`cor_delta_longitude`, `cor_delta_obliquity`) interpolate as
expected. Computing `UT1 - UTC` from the split Julian date components (`jd1` and `jd2`) avoids floating-point
cancellation:

```python
import jax.numpy as jnp

from difforb.core import Time

t = Time.from_utc_date(2025, 1, 2, 3, 4, 5.678)

ut1_minus_utc = ((t.ut1.jd1 - t.utc.jd1) + (t.ut1.jd2 - t.utc.jd2)) * 86400.0
print(f"UT1 - UTC (s):    {float(ut1_minus_utc):+.6f}")
print(
    f"Polar motion:     "
    f"x_p={float(jnp.rad2deg(t.xpole) * 3600.0):+.6f}\", "
    f"y_p={float(jnp.rad2deg(t.ypole) * 3600.0):+.6f}\""
)
print(
    f"dPsi, dEps (mas): "
    f"dPsi={float(jnp.rad2deg(t.cor_delta_longitude) * 3600.0 * 1000.0):+.6f}, "
    f"dEps={float(jnp.rad2deg(t.cor_delta_obliquity) * 3600.0 * 1000.0):+.6f}"
)
```

```text title="Output"
UT1 - UTC (s):    +0.046471
Polar motion:     x_p=+0.142860", y_p=+0.304986"
dPsi, dEps (mas): dPsi=+0.755613, dEps=-0.309439
```

At 2025 January 2 UTC, `UT1` leads `UTC` by 0.046471 s, polar motion is roughly 0.14 arcsec in $x_p$ and 0.30 arcsec
in $y_p$, and the celestial pole offsets are sub-milliarcsecond. The `Time` properties (`t.xpole`, `t.ypole`,
`t.cor_delta_longitude`, and `t.cor_delta_obliquity`) return radians for Earth-rotation transforms, while the
underlying `EarthOrientationData` angular arrays (`xpoles`, `ypoles`, `dpsis`, and `depss`) stay in arcseconds.

## See Also

- [Earth Rotation and Orientation Parameters](../concepts/earth-rotation-and-orientation-parameters.md): IERS
  conventions and EOP boundary behavior.
- [Time Objects and Scales](work-with-time-objects-and-scales.md): time-scale conversions and split Julian dates.
- [Earth Rotation Matrices](get-earth-rotation-quantities-and-matrices.md): `ERA` and `ITRS` to `GCRS` rotation
  matrices.
- [Earth Orientation Parameters API](../api/eop.md) and [Time API](../api/time.md): complete signatures.
