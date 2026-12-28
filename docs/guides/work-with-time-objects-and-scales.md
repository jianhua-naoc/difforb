# Time Objects and Scales

Every epoch in DiffOrb is represented by a `Time` object stored internally in canonical Terrestrial Time (`TT`) as a
2-part split Julian date `(jd1, jd2)`. Separating the large base part (`jd1`) from the small fractional remainder
(`jd2`) preserves sub-nanosecond precision during arithmetic and conversions among `UTC`, `TAI`, `TT`, `UT1`, and
`TDB`.

!!! note
    Modern `UT1` views rely on the local EOP table from [Earth Orientation Data (EOP)](configure-earth-orientation-data.md).

## 1. Create a `Time` object and inspect its split Julian date

Choose the constructor matching the time scale of your input data. DiffOrb converts the input into canonical `TT` at
construction time and exposes each time scale as a view on the same physical instant:

### Common `Time` constructors

| Family | Exact methods | Parameters |
| --- | --- | --- |
| Calendar date | `from_tt_date`, `from_tai_date`, `from_utc_date`, `from_ut1_date`, `from_ut_date`, `from_tdb_date` | `year, month, day, hour=0.0, min=0.0, sec=0.0` (plus optional `eop=None`, `gregorian_start=...`, and `location=None, grid=False` for `tdb`) |
| Split Julian date | `from_tt_jd`, `from_tai_jd`, `from_utc_jd`, `from_ut1_jd`, `from_ut_jd`, `from_tdb_jd` | `<scale>_jd1, <scale>_jd2` (for example `utc_jd1, utc_jd2`, plus optional `eop=None`, `gregorian_start=...`, and `location=None, grid=False` for `tdb`) |

```python
from difforb.core import Time

t = Time.from_utc_date(2025, 1, 2, 3, 4, 5.678)

print(f"UTC:    {t.utc.iso_string}  (JD {float(t.utc.jd):.9f})")
print(f"TT:     {t.tt.iso_string}  (JD {float(t.tt.jd):.9f})")
print(f"TT split JD: jd1={float(t.tt.jd1):.1f}, jd2={float(t.tt.jd2):.16f}")
```

```text title="Output"
UTC:    2025-01-02 03:04:05.677  (JD 2460677.627843495)
TT:     2025-01-02 03:05:14.862  (JD 2460677.628644236)
TT split JD: jd1=2460678.0, jd2=-0.3713557638888889
```

Here `t.utc` and `t.tt` represent the exact same physical instant separated by 69.184 s (37 leap seconds plus the fixed
32.184 s `TT - TAI` offset). Keeping `jd1` and `jd2` separate avoids losing fractional-second precision to the 2.46
million-day Julian date magnitude.

## 2. Convert among `UTC`, `TAI`, `TT`, `UT1`, and `TDB`

Every `Time` object exposes `.utc`, `.tai`, `.tt`, `.ut1`, and `.ut` as properties, and `.tdb(location=None, grid=False)`
as a method (since the relativistic `TDB - TT` offset depends slightly on terrestrial observer location `ITRS`):

```python
from difforb.body import Site

site = Site.from_code("F51").require_ground()
geocenter_tdb = t.tdb()
topocenter_tdb = t.tdb(site.ground_itrs)

print(f"UTC:        {t.utc.iso_string}")
print(f"TAI:        {t.tai.iso_string}")
print(f"TT:         {t.tt.iso_string}")
print(f"UT1:        {t.ut1.iso_string}")
print(f"TDB (geo):  {geocenter_tdb.iso_string}")
print(f"TDB (topo): {topocenter_tdb.iso_string}")
```

```text title="Output"
UTC:        2025-01-02 03:04:05.677
TAI:        2025-01-02 03:04:42.677
TT:         2025-01-02 03:05:14.862
UT1:        2025-01-02 03:04:05.724
TDB (geo):  2025-01-02 03:05:14.861
TDB (topo): 2025-01-02 03:05:14.861
```

Subtracting `.jd1` and `.jd2` separately reveals every inter-scale offset down to sub-nanosecond resolution without
floating-point cancellation (subtracting 2 single-float `.jd` values near 2.46 million days loses tens of microseconds,
since 1 ULP is roughly 40 $\mu\mathrm{s}$):

```python
def diff_seconds(view_a, view_b) -> float:
    return float(((view_a.jd1 - view_b.jd1) + (view_a.jd2 - view_b.jd2)) * 86400.0)

print(f"TAI - UTC (s):        {diff_seconds(t.tai, t.utc):+.6f}")
print(f"TT  - TAI (s):        {diff_seconds(t.tt, t.tai):+.6f}")
print(f"UT1 - UTC (s):        {diff_seconds(t.ut1, t.utc):+.6f}")
print(f"TDB - TT  (geo, us):  {diff_seconds(geocenter_tdb, t.tt) * 1e6:+.3f}")
print(f"TDB topo - geo (us):  {diff_seconds(topocenter_tdb, geocenter_tdb) * 1e6:+.3f}")
```

```text title="Output"
TAI - UTC (s):        +37.000000
TT  - TAI (s):        +32.184000
UT1 - UTC (s):        +0.046471
TDB - TT  (geo, us):  -53.755
TDB topo - geo (us):  -1.956
```

Each offset matches its physical definition. `TAI - UTC` (+37.000000 s) is the cumulative leap-second count in 2025,
and `TT - TAI` (+32.184000 s) is the exact defining constant. `UT1 - UTC` (+0.046471 s) comes from the interpolated
IERS EOP table. `TDB - TT` (-53.755 $\mu\mathrm{s}$) at the geocenter is the periodic relativistic term computed with
the Fairhead-Bretagnon series and SOFA `iauDtdb` adjustments, and the topocentric term at Pan-STARRS1 (F51) adds
-1.956 $\mu\mathrm{s}$. Pass the underlying `ITRS` object (`site.ground_itrs`) to `t.tdb(...)`, not the `Site` wrapper
itself.

## 3. Format calendar strings and inspect fields

Every time-scale view exposes calendar fields (`.ymdhms`, `.year`, `.month`, `.day`, `.hour`, `.min`, `.sec`) and
custom formatting through `format_string(template)`. The default `.iso_string` property is shorthand for
`format_string("{YYYY}-{MM}-{DD} {hh}:{mm}:{ss.3}")`:

```python
print(
    f"Calendar fields (TT): year={int(t.tt.year)}, month={int(t.tt.month)}, "
    f"day={int(t.tt.day)}, sec={float(t.tt.sec):.3f}"
)
print("Default ISO: ", t.tt.iso_string)
print("Padded:      ", t.tt.format_string("{YYYY}/{MM}/{DD} {hh}:{mm}:{ss.6}"))
print("Compact:     ", t.tt.format_string("{Y}-{M}-{D}T{h}:{m}:{s.2}"))
print("Date only:   ", t.tt.format_string("{YYYY}-{MM}-{DD}"))
```

```text title="Output"
Calendar fields (TT): year=2025, month=1, day=2, sec=14.862
Default ISO:  2025-01-02 03:05:14.862
Padded:       2025/01/02 03:05:14.862000
Compact:      2025-1-2T3:5:14.86
Date only:    2025-01-02
```

### `format_string(...)` placeholders

| Placeholder | Meaning | Example |
| --- | --- | --- |
| `{YYYY}` / `{Y}` | 4-digit zero-padded year / unpadded year | `2025` / `2025` |
| `{MM}` / `{M}` | 2-digit zero-padded month / unpadded month | `01` / `1` |
| `{DD}` / `{D}` | 2-digit zero-padded day / unpadded day | `02` / `2` |
| `{hh}` / `{h}` | 2-digit zero-padded hour / unpadded hour | `03` / `3` |
| `{mm}` / `{m}` | 2-digit zero-padded minute / unpadded minute | `05` / `5` |
| `{ss}` / `{s}` | Integer seconds (zero-padded / unpadded) | `14` / `14` |
| `{ss.N}` / `{s.N}` | Seconds with `N >= 1` fractional digits (truncated, not rounded) | `14.862000` / `14.86` |

Fractional seconds are truncated rather than rounded. As a result, 5.678 s UTC displays as `"05.677"` at 3 decimal
places due to binary floating-point representation of the fractional second (`5.678 - 5 = 0.6779999999999999`).

## 4. Batch epochs and shift by uniform SI intervals

Every `Time` constructor accepts broadcastable Python lists or JAX/NumPy arrays. Adding a plain float shifts a `Time`
by uniform SI days (86400 SI seconds per day), while `TimeDelta.from_seconds(...)` or `TimeDelta.from_days(...)` makes
units explicit:

```python
from difforb.core import TimeDelta

batch = Time.from_utc_date(
    [2025, 2025], [1, 1], [2, 3], [0, 12], [0, 0], [0.0, 30.0]
)
print("Batch shape:", batch.shape)
print("Batch UTC:  ", batch.utc.iso_string)
print("Batch fmt:  ", batch.utc.format_string("{YYYY}-{MM}-{DD} {hh}:{mm}:{ss}"))

shifted_by_float = t + 1.5
shifted_by_delta = t + TimeDelta.from_seconds(90.0)
delta = shifted_by_delta - t
print(f"+1.5 days (UTC):  {shifted_by_float.utc.iso_string}")
print(f"+90.0 s (UTC):    {shifted_by_delta.utc.iso_string}")
print(f"Difference (s):   {float(delta.seconds):.6f}")
```

```text title="Output"
Batch shape: (2,)
Batch UTC:   ['2025-01-02 00:00:00.000', '2025-01-03 12:00:30.000']
Batch fmt:   ['2025-01-02 00:00:00', '2025-01-03 12:00:30']
+1.5 days (UTC):  2025-01-03 15:04:05.677
+90.0 s (UTC):    2025-01-02 03:05:35.677
Difference (s):   90.000000
```

Calling `.iso_string` or `format_string(...)` on a batched view returns nested Python lists matching `.shape`, and
subtracting 2 `Time` objects returns a `TimeDelta`.

## 5. Handle pre-1962 historical epochs

In DiffOrb, `UTC` is defined only on or after 1962 January 1. For earlier epochs, construct `Time` from `UT1` or mixed
`UT` (`UT1` before 1962 January 1 and `UTC` on or after 1962 January 1):

```python
historical = Time.from_ut1_date(1950, 1, 1, 0, 0, 0.0)

print(f"Historical UT1: {historical.ut1.iso_string}")
print(f"Historical UT:  {historical.ut.iso_string}")
```

```text title="Output"
Historical UT1: 1950-01-01 00:00:00.000
Historical UT:  1950-01-01 00:00:00.000
```

Accessing `historical.utc` raises `EquinoxRuntimeError` with the message
`UTC is only defined for epochs on or after 1962-01-01`. For batched datasets spanning both pre-1962 and post-1962
epochs, use `Time.from_ut_date(...)` and read `.ut`.

## See Also

- [Time Scales and Epoch Storage](../concepts/time-scales-and-epoch-storage.md): astronomical time-scale definitions.
- [Earth Rotation Matrices](get-earth-rotation-quantities-and-matrices.md): polar motion, `ERA`, and rotation
  matrices.
- [States and Frame Transformations](build-and-transform-states.md): pairing `t.tdb()` with Cartesian vectors.
- [Time API](../api/time.md): complete signatures of `Time` and `TimeDelta`.
