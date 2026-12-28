# Loading and Filtering Observations

DiffOrb loads optical and radar observation data through 2 entry points: `load_online_observations(...)` queries the
IAU Minor Planet Center (MPC) Observations API and the NASA/JPL Small-Body Radar Astrometry API and merges both feeds
into one `ObservationData` object, while `load_local_observations(...)` reloads a saved ADES pipe-separated values
(`.psv`) file offline. Once loaded, `ObservationData` provides immutable filtering, grouping, concatenation, and
replacement operations keyed by stable `indices`. The examples below use the near-Earth asteroid
**2025 BC10**.

!!! note
    Section 1 requires network access to the MPC and JPL APIs. Sections 2 through 7 work offline once a local `.psv`
    file has been saved.

## 1. Download online observations and save a local ADES `.psv` file

Pass any designation or name recognized by the MPC (the same identifier is forwarded to the JPL radar service). If no
radar observations exist for the target, the returned `ObservationData` carries an empty radar table alongside the
optical table. Passing `save_path=` writes a reproducible local ADES `.psv` file:

### `load_online_observations(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `desig` | *(required)* | Target designation or name recognized by MPC and JPL (for example `"2025 BC10"` or `"99942"`). |
| `save_path` | `None` | Optional local `.psv` file path to write the merged ADES PSV observation data. |

```python
from pathlib import Path

from difforb.astrometry import load_online_observations

saved_path = Path("/path/to/2025_BC10.psv")
obs = load_online_observations("2025 BC10", save_path=str(saved_path))

print(obs)
print(f"Optical: {obs.num_optical}, Radar: {obs.num_radar}")
print(f"UT span: {obs.t_start.ut.iso_string} -> {obs.t_end.ut.iso_string}")
print(f"Saved {len(obs)} observations to {saved_path.name} (exists={saved_path.exists()})")
```

```text title="Output"
<ObservationData name='2025 BC10' num_observations=807 num_optical=799 num_radar=8 ut_start_jd=2460704.063582176 ut_end_jd=2460771.777673148 optical_shape=(799,) radar_shape=(8,)>
Optical: 799, Radar: 8
UT span: 2025-01-28 13:31:33.500 -> 2025-04-06 06:39:50.960
Saved 807 observations to 2025_BC10.psv (exists=True)
```

Online archives evolve as observatories submit new observations or re-reduce older nights. Saving a local `.psv`
file (`save_path` requires a `.psv` suffix) guarantees that every subsequent run uses identical observations
and stable `indices`.

## 2. Reload offline and inspect sub-table properties

`load_local_observations(...)` reads ADES `.psv` files (not legacy MPC1992 files) and rebuilds a single-target
`ObservationData` object offline. Optical observations (fixed ground, roving ground, and space-based) live in
`obs.optical` (`OpticalObservationData`), and radar observations live in `obs.radar` (`RadarObservationData`):

```python
from difforb.astrometry import load_local_observations

obs = load_local_observations("/path/to/2025_BC10.psv")

print(obs)
print(f"has_optical={obs.has_optical}, has_radar={obs.has_radar}, is_mixed={obs.is_mixed}")
print(f"Total: {obs.num_observations}, optical: {obs.num_optical}, radar: {obs.num_radar}")
print(f"Space observations: {int(obs.optical.is_space.sum())}, roving observations: {int(obs.optical.is_roving.sum())}")
print(f"Radar delay: {int(obs.radar.is_delay.sum())}, Doppler: {int(obs.radar.is_doppler.sum())}")
```

```text title="Output"
<ObservationData name='2025 BC10' num_observations=807 num_optical=799 num_radar=8 ut_start_jd=2460704.063582176 ut_end_jd=2460771.777673148 optical_shape=(799,) radar_shape=(8,)>
has_optical=True, has_radar=True, is_mixed=True
Total: 807, optical: 799, radar: 8
Space observations: 0, roving observations: 40
Radar delay: 4, Doppler: 4
```

## 3. Inspect stable `indices` and export a DataFrame

Both `obs.optical` and `obs.radar` carry an `indices` array tracking each observation's stable identifier from the
loaded file, and `obs.indices` returns the sorted union. Weight overrides, manual outlier overrides, and dataset
subsets always address observations by `index` rather than by positional table index. Calling
`obs.to_dataframe(sort_by="index")` combines optical and radar observations into a single pandas DataFrame in index
order (`sort_by="time"` sorts chronologically, and `sort_by="group"` keeps optical observations before radar
observations):

```python
print("Optical indices (first 5):", obs.optical.indices[:5].tolist())
print("Radar indices (first 5):  ", obs.radar.indices[:5].tolist())

df = obs.to_dataframe(sort_by="index")
cols = [
    "index", "t_iso", "obs_type", "obs_mode",
    "rx_code", "tx_code", "observer_type", "catalog_code", "radar_unit",
]
print(df.loc[df["index"].isin([0, 7, 799]), cols].to_string(index=False))
```

```text title="Output"
Optical indices (first 5): [0, 1, 2, 3, 4]
Radar indices (first 5):   [799, 800, 801, 802, 803]
 index                   t_iso obs_type             obs_mode rx_code tx_code observer_type catalog_code radar_unit
     0 2025-01-28 13:31:33.500  optical                  CCD     F51     NaN  fixed-ground       Gaia3E        NaN
     7 2025-02-06 09:33:50.088  optical                  CCD     G96     NaN  fixed-ground        Gaia2        NaN
   799 2025-04-05 19:50:00.000    radar Radar Delay (Center)     -14     -14           NaN          NaN         us
```

In this file, the 799 optical observations occupy `indices` 0 through 798, and the 8 Goldstone radar observations occupy
799 through 806 (position 0 inside `obs.radar` therefore has `index` 799).

## 4. Filter observations with `select` and `drop`

`ObservationData` does not support direct positional indexing in mixed order. Instead, it provides immutable `select`
and `drop` methods that preserve untouched `indices`.

### `select(...)` and `drop(...)` parameters

`indices` is the only positional parameter. Calling `obs.select([0, 1, 2])` or `obs.drop([0, 1, 2])` therefore filters
directly by observation ID without a keyword. Every metadata filter is keyword-only:

| Parameter | Accepted input | Role |
| --- | --- | --- |
| `indices` | `int` or iterable of `int` | Positional or keyword. Stable observation IDs to keep or drop (intersected with any metadata filters). |
| `kind` *(keyword-only)* | `"optical"`, `"radar"`, `"delay"`, `"doppler"` | Observation type or radar measurement subtype. |
| `observatory` *(keyword-only)* | `str` or iterable of `str` | Receiver observatory code, raw key, or identity key. Passing a list matches any listed observatory (OR). |
| `tx_observatory` *(keyword-only)* | `str` or iterable of `str` | Radar transmitter observatory selector. Passing a list matches any listed transmitter (OR). |
| `date` *(keyword-only)* | `str` | UTC ISO date prefix (for example `"2025-03-03"` or `"2025-03"`). |
| `before`, `after` *(keyword-only)* | `Time`, ISO `str`, or UT JD `float` | Exclusive upper (`before`) and inclusive lower (`after`) UT epoch bounds. |
| `catalog` *(keyword-only)* | `str` or iterable of `str` | Optical reference star catalog code. Passing a list matches any listed catalog (OR). |
| `mode` *(keyword-only)* | `ObsMode`, `str`, or iterable | Observation mode enum, name, ADES code, or description. Passing a list matches any listed mode (OR). |

### Basic filtering by `indices` or a single criterion

Start with direct selection or removal using positional `indices` or a single metadata keyword:

```python
obs_first3 = obs.select([0, 1, 2])
obs_w74 = obs.select(observatory="W74")
obs_delay = obs.select(kind="delay")
obs_no_126 = obs.drop(observatory="126")

print(f"Positional select([0, 1, 2]): {len(obs_first3)} observations ({obs_first3.indices.tolist()})")
print(f"Observatory W74:              {len(obs_w74)} observations (first 5: {obs_w74.indices[:5].tolist()})")
print(f"Radar delay observations:     {len(obs_delay)} observations ({obs_delay.indices.tolist()})")
print(f"Without observatory 126:      {len(obs_no_126)} observations")
```

```text title="Output"
Positional select([0, 1, 2]): 3 observations ([0, 1, 2])
Observatory W74:              22 observations (first 5: [47, 48, 49, 50, 51])
Radar delay observations:     4 observations ([799, 801, 803, 804])
Without observatory 126:      747 observations
```

### Combining filters with AND and OR

Combining multiple criteria follows 3 rules:

- **AND between different parameters:** Passing `indices` and/or multiple keyword filters keeps (or drops) only
  observations satisfying every argument simultaneously.
- **OR within one list parameter:** Passing a list to `observatory`, `tx_observatory`, `catalog`, or `mode` selects
  observations matching any element in that list.
- **OR between different parameters:** For `drop(...)`, chain calls (`obs.drop(...).drop(...)`) to remove the union of
  both criteria. For `select(...)`, take the union of `.indices` with `np.union1d(...)` and pass it back to
  `obs.select(...)` (do not use `+`, which appends observations with new IDs and duplicates overlapping entries).

```python
import numpy as np

# AND between different parameters
obs_first10_f51 = obs.select(range(10), observatory="F51")
obs_f51_jan = obs.select(observatory="F51", before="2025-02-01T00:00:00")
obs_gaia3_ccd = obs.select(catalog="Gaia3", mode="CCD")

# OR within one list parameter
obs_surveys = obs.select(observatory=["F51", "G96"])
obs_gaia = obs.select(catalog=["Gaia2", "Gaia3"])

# OR between different parameters
or_ids = np.union1d(
    obs.select(observatory="F51").indices,
    obs.select(after="2025-04-05").indices,
)
obs_or = obs.select(or_ids)
obs_drop_or = obs.drop(observatory="126").drop(after="2025-04-05")

print(f"Indices 0..9 AND F51:             {len(obs_first10_f51)} observations ({obs_first10_f51.indices.tolist()})")
print(f"F51 AND before 2025-02-01 UTC:    {len(obs_f51_jan)} observations ({obs_f51_jan.indices.tolist()})")
print(f"Gaia3 AND CCD:                    {len(obs_gaia3_ccd)} observations")
print(f"F51 OR G96:                       {len(obs_surveys)} observations")
print(f"Gaia2 OR Gaia3 catalog:           {len(obs_gaia)} observations")
print(f"F51 OR after 2025-04-05 (union):  {len(obs_or)} observations")
print(f"Drop 126 OR after 2025-04-05:     {len(obs_drop_or)} observations")
```

```text title="Output"
Indices 0..9 AND F51:             7 observations ([0, 1, 2, 3, 4, 5, 6])
F51 AND before 2025-02-01 UTC:    3 observations ([0, 1, 2])
Gaia3 AND CCD:                    56 observations
F51 OR G96:                       26 observations
Gaia2 OR Gaia3 catalog:           420 observations
F51 OR after 2025-04-05 (union):  38 observations
Drop 126 OR after 2025-04-05:     723 observations
```

## 5. Group observations with `group_by`

`obs.group_by(by="observatory")` returns a `pandas.DataFrame` summarizing observation counts and UTC epoch spans for
each group. Built-in keys include `"observatory"` (default, grouped by `observatory` and `obs_type`), `"tracklet"`,
`"catalog"`, `"mode"`, `"date"`, `"obs_type"`, and `"tx_observatory"`. Any DataFrame column name or list of keys is
also accepted:

```python
by_obs = obs.group_by("observatory")
print("Top 5 observatories:")
print(by_obs.sort_values("num_observations", ascending=False).head(5).to_string(index=False))

print("\nTop 5 reference catalogs:")
print(obs.group_by("catalog").sort_values("num_observations", ascending=False).head(5).to_string(index=False))
```

```text title="Output"
Top 5 observatories:
observatory obs_type  num_observations             t_start_iso               t_end_iso  arc_days
        126  optical                60 2025-03-30 22:07:32.159 2025-03-31 21:22:06.240  0.968450
        C23  optical                59 2025-03-18 21:00:48.000 2025-04-05 21:17:25.000 18.011539
        C40  optical                44 2025-03-23 23:08:15.647 2025-04-04 19:13:56.640 11.837280
        168  optical                39 2025-03-24 18:31:58.079 2025-03-30 22:38:34.944  6.171260
        T08  optical                32 2025-03-04 11:32:18.039 2025-04-06 06:39:50.960 32.796909

Top 5 reference catalogs:
catalog_code  num_observations             t_start_iso               t_end_iso  arc_days
       Gaia2               310 2025-02-06 09:33:50.088 2025-04-06 06:39:50.960 58.879177
      ATLAS2               153 2025-03-08 22:44:05.700 2025-04-05 21:17:25.000 27.939807
      Gaia3E               145 2025-01-28 13:31:33.500 2025-04-04 21:08:16.800 66.317168
       Gaia3               110 2025-02-19 23:48:29.885 2025-04-05 22:07:39.899 44.929977
       UCAC4                48 2025-03-24 18:31:58.079 2025-04-01 20:06:44.000  8.065809
```

## 6. Combine datasets with `+`

Use `+` to append newly arrived observations to an existing `ObservationData` object. The left-hand dataset keeps all
of its existing `indices` unchanged, and the appended dataset receives fresh contiguous `indices` starting strictly
above the left-hand maximum:

```python
obs_opt = obs.select(kind="optical")
obs_rad = obs.select(kind="radar")
obs_recombined = obs_opt + obs_rad

print(f"Optical: {len(obs_opt)} (max index={int(obs_opt.indices.max())})")
print(f"Radar:   {len(obs_rad)} (indices={obs_rad.indices.tolist()})")
print(f"Combined (opt + rad): {len(obs_recombined)} observations (max index={int(obs_recombined.indices.max())})")
```

```text title="Output"
Optical: 799 (max index=798)
Radar:   8 (indices=[799, 800, 801, 802, 803, 804, 805, 806])
Combined (opt + rad): 807 observations (max index=806)
```

## 7. Replace observations with `replace`

If an observatory re-reduces an earlier night, `obs.replace(indices=None, observations=..., *, ...)` removes matching
observations (using the exact same selectors as `drop(...)`) and appends the replacement `ObservationData`. Untouched
observations keep their original `indices`, and the replacement observations receive new `indices` strictly above the
previous maximum:

```python
obs_w74 = obs.select(observatory="W74")
obs_replaced = obs.replace(observatory="W74", observations=obs_w74)

old_w74_ids = obs_w74.indices
new_w74_ids = obs_replaced.select(observatory="W74").indices

print(f"Original W74 indices: {old_w74_ids[:3].tolist()} ... {int(old_w74_ids[-1])} ({len(old_w74_ids)} observations)")
print(f"Replaced W74 indices: {new_w74_ids[:3].tolist()} ... {int(new_w74_ids[-1])} ({len(new_w74_ids)} observations)")
print(f"Total after replace:  {len(obs_replaced)} observations")
```

```text title="Output"
Original W74 indices: [47, 48, 49] ... 84 (22 observations)
Replaced W74 indices: [807, 808, 809] ... 828 (22 observations)
Total after replace:  807 observations
```

Notice that `replace(observatory="W74", observations=...)` assigns new `indices` 807 through 828 rather than reusing
the dropped IDs. Earlier weight overrides or manual outlier sets referencing old IDs can therefore never apply
accidentally to newly inserted observations.

## See Also

- [Observation Weighting](choose-and-override-observation-weights.md): assigning statistical or reported ADES
  uncertainties on `obs`.
- [Optical Debiasing](inspect-optical-debias-corrections.md): catalog-level and observatory-level optical debiasing.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): fitting an orbit to `obs`.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): computing alternative fits on filtered
  observation subsets.
- [Observation Data API](../api/observation-data.md): complete signatures of loaders and `ObservationData`.
