# Ephemeris Products

In DiffOrb, numerical propagation and ephemeris generation are decoupled: you integrate a target once to construct a
dense trajectory, and then evaluate optical tables, state vector tables, planetary radar predictions, osculating
elements, apsides, and close approaches without re-integrating. Below we propagate the main-belt asteroid
**85472 Xizezong** over 10 years under the extended dynamical system, generate all major ephemeris products from that
shared trajectory, and compare optical predictions with JPL Horizons for both **85472 Xizezong** and a 100-asteroid
main-belt sample.

!!! note
    This workflow requires `de441.bsp`, `sb441-n16.bsp`, and local EOP data (see
    [SPK Kernels and Major Bodies](../guides/load-spk-kernels-and-query-major-bodies.md) and
    [Earth Orientation Data (EOP)](../guides/configure-earth-orientation-data.md)). The external JPL Horizons
    comparisons in Section 5 also require `astroquery`, `astropy`, `numpy`, `matplotlib`, `requests`, and `tqdm`
    with network access.

## 1. Build and propagate the target once

Start from a fixed JPL Horizons `BCRS` state of **85472 Xizezong** at TDB JD 2461000.5 (2025 November 21.0 TDB) and
propagate forward to 2035 November 26 UTC under `DynamicSystem.from_extended_system()` with 15th-order
`GaussRadauIntegrator` (`GR15`, `tol=1e-12`). Starting 1 day before the first observation epoch (2025 November 22 UTC)
and extending 1 day past the final query epoch (2035 November 25 UTC) keeps all light-time iterations and event
searches inside the dense interpolation window:

```python
from difforb.body import SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.ephemeris import EphemerisGenerator
from difforb.integrator import GaussRadauIntegrator
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

t0 = Time.from_tdb_jd(2461000.0, 0.5)
orbit0 = State(
    tdb=t0.tdb(),
    pos=[
        1.685775738339898,
        -1.336388854313325,
        -0.2144927004440800,
    ],
    vel=[
        0.008995712853117517,
        0.006985684417802803,
        0.004020851173846060,
    ],
    frame=BCRS,
)

force_model = DynamicSystem.from_extended_system().build_force_model()
integrator = GaussRadauIntegrator()

body = SmallBody.create(orbit0).propagate(
    t_start=t0.tdb(),
    t_end=Time.from_utc_date(2035, 11, 26).tdb(),
    force_model=force_model,
    integrator=integrator,
)

generator = EphemerisGenerator(body)
print("Trajectory ready:", body.trajectory is not None)
```

```text title="Output"
Trajectory ready: True
```

All remaining ephemeris products reuse `generator` and its stored dense trajectory.

## 2. Generate an optical table and a state vector table

Evaluate optical astrometric coordinates every 10 days over 10 years from Xinglong Observatory (code `327`), and build
the corresponding state vector table on the same UTC grid (see
[Optical and Vector Ephemerides](../guides/get-optical-outputs-in-observer-and-vector-modes.md)):

```python
import jax.numpy as jnp
import numpy as np

from difforb.body import Site

observer = Site.from_code("327").require_ground()
t_obs_start = Time.from_utc_date(2025, 11, 22)
t_obs = t_obs_start + jnp.arange(0.0, 3650.0, 10.0)

optical = generator.optical_table(t_obs, observer)
vector_table = generator.vector_table(t_obs, observer)

print("Astrometric RA (deg): ", float(optical.astrometric_ra[0]))
print("Astrometric Dec (deg):", float(optical.astrometric_dec[0]))
print("Topocentric dist (au):", float(optical.delta[0]))
print("Solar elongation (deg):", float(optical.elongation[0]))
print("One-way light time (d):", float(vector_table.light_time[0]))
print("Astrometric pos (au): ", np.asarray(vector_table.astrometric.pos[0], dtype=float))
print("Apparent vel (au/d):  ", np.asarray(vector_table.apparent.vel[0], dtype=float))
```

```text title="Output"
Astrometric RA (deg):  299.63079154708237
Astrometric Dec (deg): -12.728699350320287
Topocentric dist (au): 2.4837233057400416
Solar elongation (deg): 59.85538434604309
One-way light time (d): 0.014344789725735281
Astrometric pos (au):  [ 1.19779699 -2.10586811 -0.54725073]
Apparent vel (au/d):   [ 0.0240664  -0.00070639  0.00058723]
```

At the opening epoch (2025 November 22 UTC), **85472 Xizezong** is at a topocentric distance of 2.484 au (20.66 minutes
one-way light time) and a solar elongation of 59.86 degrees.

## 3. Compute a theoretical monostatic radar prediction

Using the same `generator`, evaluate a theoretical monostatic Goldstone DSS-14 (code `253`, 8560 MHz carrier
frequency) receive-epoch radar table on 2025 December 1 UTC (see
[Planetary Radar Ephemerides](../guides/get-radar-outputs-in-monostatic-and-bistatic-geometry.md)):

```python
radar_site = Site.from_code("253").require_ground()
t_radar = Time.from_utc_date(2025, 12, 1)

radar = generator.radar_table(
    t_radar,
    rx=radar_site,
    tx=radar_site,
    tx_freq=8.56e9,
)

print("Radar delay (us):  ", float(radar.radar_delay))
print("Two-way range (au):", float(radar.radar_range))
print("Doppler shift (Hz):", float(radar.radar_doppler))
print("Two-way rate (au/d):", float(radar.radar_rate))
```

```text title="Output"
Radar delay (us):   2586838645.3943214
Two-way range (au): 5.183995683383441
Doppler shift (Hz): -1173883.335861241
Two-way rate (au/d): 0.02374434567641431
```

At 5.184 au two-way range, the round-trip light time is 2586.84 s (about 43.11 minutes). The returned `RadarTable`
also provides transmitter pointing (`tx_azimuth`, `tx_elevation`) and receiver pointing (`rx_azimuth`, `rx_elevation`)
in degrees.

## 4. Extract osculating elements and search for orbital events

`generator.elements_table(...)` converts the dense trajectory to heliocentric ecliptic-of-J2000.0 osculating elements
at any requested `TDBView` epoch. `find_apsides(...)` and `find_close_approaches(...)` locate heliocentric perihelia or
aphelia and planetary close approaches directly from the same trajectory (see
[Elements, Apsides, and Close Approaches](../guides/elements-apsides-and-close-approaches.md)):

```python
from difforb.body import EphemerisBody

t_elem = Time.from_tdb_date(2026, 7, 1)
elements = generator.elements_table(t_elem.tdb())

sun = EphemerisBody("sun")
earth = EphemerisBody("earth")
t_end = Time.from_utc_date(2035, 11, 25)

apsides = generator.find_apsides(t0.tdb(), t_end.tdb(), sun, max_events=3)
close = generator.find_close_approaches(
    t0.tdb(),
    t_end.tdb(),
    earth,
    max_distance=2.5,
    max_events=3,
)

print("Osculating a (au):", float(elements.a))
print("Osculating e:     ", float(elements.e))
print("Osculating i (rad):", float(elements.inc))
print("Apside epochs (TDB JD):", np.asarray(apsides.valid.t_apsides.jd, dtype=float))
print("Apside distances (au): ", np.asarray(apsides.valid.distance, dtype=float))
print("Close-approach epochs (TDB JD):", np.asarray(close.valid.t_close.jd, dtype=float))
print("Close-approach distances (au): ", np.asarray(close.valid.distance, dtype=float))
print("Close-approach rel vel (au/d): ", np.asarray(close.valid.relative_velocity, dtype=float))
```

```text title="Output"
Osculating a (au): 2.3099264144840133
Osculating e:      0.20294990321914474
Osculating i (rad): 0.16238174175527775
Apside epochs (TDB JD): [2461426.15370567 2462066.9021046  2462708.63990151]
Apside distances (au):  [2.77863543 1.84195244 2.77879022]
Close-approach epochs (TDB JD): [2461350.61712342 2461826.37614569 2462388.18797333]
Close-approach distances (au):  [1.76941689 1.26527174 1.42852572]
Close-approach rel vel (au/d):  [0.00828067 0.00579234 0.00638136]
```

The first 3 heliocentric apsides alternate between aphelion (2.779 au) and perihelion (1.842 au), matching
$a(1 \pm e) \approx 2.310 \times (1 \pm 0.203)$. The closest Earth encounter in the first 3 approaches occurs at JD
2461826.38 TDB at 1.265 au with a relative speed of 0.00579 $\mathrm{au}\,\mathrm{day}^{-1}$.

## 5. Compare optical ephemerides with JPL Horizons

### Single-target 10-year comparison (**85472 Xizezong**)

Compare DiffOrb daily astrometric RA and Dec at Xinglong Observatory (`327`) with JPL Horizons over 3650 consecutive
days:

```python
import astropy.units as u
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astroquery.jplhorizons import Horizons

t_horizons = t_obs_start + jnp.arange(0.0, 3650.0, 1.0)
optical_daily = generator.optical_table(t_horizons, observer)
epochs_utc_jd = np.asarray(t_horizons.utc.jd, dtype=float)

horizons = Horizons(
    id="85472",
    location="327",
    epochs={"start": "2025-11-22", "stop": "2035-11-19", "step": "1d"},
)
eph = horizons.ephemerides(
    refsystem="ICRF",
    refraction=False,
    extra_precision=True,
    cache=False,
)

difforb_astrometric = SkyCoord(
    ra=np.asarray(optical_daily.astrometric_ra, dtype=float) * u.deg,
    dec=np.asarray(optical_daily.astrometric_dec, dtype=float) * u.deg,
    frame="icrs",
)
horizons_astrometric = SkyCoord(
    ra=np.asarray(eph["RA"], dtype=float) * u.deg,
    dec=np.asarray(eph["DEC"], dtype=float) * u.deg,
    frame="icrs",
)

separation = difforb_astrometric.separation(horizons_astrometric).to(u.mas)
values = separation.value

print("Daily epochs:", len(values))
print(
    "Min / Max / Median / P95 (mas):",
    float(values.min()),
    float(values.max()),
    float(np.median(values)),
    float(np.percentile(values, 95)),
)
print("First 3 separations (mas):", values[:3])
print("Horizons epoch 0 RA/Dec (deg):", float(eph["RA"][0]), float(eph["DEC"][0]))
```

```text title="Reference output"
Daily epochs: 3650
Min / Max / Median / P95 (mas): 0.0002265390586468172 0.2688633196678126 0.03117657213906492 0.15746311558315265
First 3 separations (mas): [0.00397177 0.00392566 0.00597746]
Horizons epoch 0 RA/Dec (deg): 299.630791546 -12.72869935
```

Over the full 10-year span (3650 daily epochs), the angular separation between DiffOrb and JPL Horizons has a median of
0.031 mas, a 95th percentile of 0.157 mas, and a maximum of 0.269 mas.

```python
years = (epochs_utc_jd - epochs_utc_jd[0]) / 365.25

fig, ax = plt.subplots()
ax.plot(years, separation.value)
ax.set(
    xlabel="Years since 2025-11-22 UTC",
    ylabel="Astrometric separation [mas]",
)
ax.set_ylim(0.0, 0.3)
```

![Astrometric separation between DiffOrb and JPL Horizons for 85472 Xizezong](../assets/85472-xizezong-optical-vs-horizons.png)

### Batched 100-target main-belt comparison

To validate batch propagation and batched optical tables on a broader population, draw 100 numbered main-belt asteroids
(`MBA` orbit class from the [JPL Small-Body Database](https://ssd-api.jpl.nasa.gov/doc/sbdb_filter.html)) with a fixed
random seed while excluding the 16 perturbing asteroids already carried by `SB441-N16`. Query 1 `BCRS` initial state
for each asteroid at 2026 January 1 TDB, propagate all 100 targets together in 1 batched `SmallBody`, and compare
10-day astrometric RA and Dec from batched optical tables over 10 years with JPL Horizons from Xinglong Observatory
(`327`):

```python
from pathlib import Path

import requests
from tqdm import tqdm

target_count = 100
random_seed = 43
number_min = 1
number_max = 895_910
excluded_target_ids = {
    1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511, 704,
}


def fetch_orbit_class(target_id):
    response = requests.get(
        "https://ssd-api.jpl.nasa.gov/sbdb.api",
        params={"sstr": str(target_id), "no-orbit": "1"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["object"]["orbit_class"]["code"]


rng = np.random.default_rng(random_seed)
selected = set()
checked = set()
while len(selected) < target_count:
    target_id = int(rng.integers(number_min, number_max + 1))
    if target_id in excluded_target_ids or target_id in checked:
        continue
    checked.add(target_id)
    if fetch_orbit_class(target_id) != "MBA":
        continue
    selected.add(target_id)

target_ids = np.array(sorted(selected), dtype=int)

initial_epoch = Time.from_tdb_date(2026, 1, 1)
initial_epoch_jd = float(np.asarray(initial_epoch.tdb().jd))

time_offsets = np.arange(0.0, 365.0 * 10.0, 10.0)
compare_times = Time.from_utc_date(2026, 1, 1) + jnp.asarray(time_offsets)
horizons_range = {
    "start": "2026-01-01",
    "stop": "2035-12-22",
    "step": "10d",
}

observer_code = "327"
observer = Site.from_code(observer_code).require_ground()


def fetch_bcrs_state(target_id):
    table = Horizons(
        id=str(target_id),
        id_type="smallbody",
        location="@0",
        epochs=initial_epoch_jd,
    ).vectors(
        refplane="frame",
        aberrations="geometric",
        cache=True,
    )
    row = table[0]
    return {
        "target_id": int(target_id),
        "x": float(row["x"]),
        "y": float(row["y"]),
        "z": float(row["z"]),
        "vx": float(row["vx"]),
        "vy": float(row["vy"]),
        "vz": float(row["vz"]),
    }


state_rows = [fetch_bcrs_state(target_id) for target_id in tqdm(target_ids)]

initial_epoch_floor = np.floor(initial_epoch_jd)
state_epoch = Time.from_tdb_jd(
    np.full(len(state_rows), initial_epoch_floor),
    np.full(len(state_rows), initial_epoch_jd - initial_epoch_floor),
)

initial_state = State(
    tdb=state_epoch.tdb(),
    pos=np.column_stack([
        [row["x"] for row in state_rows],
        [row["y"] for row in state_rows],
        [row["z"] for row in state_rows],
    ]),
    vel=np.column_stack([
        [row["vx"] for row in state_rows],
        [row["vy"] for row in state_rows],
        [row["vz"] for row in state_rows],
    ]),
    frame=BCRS,
)

target_batch = SmallBody.create(initial_state).propagate(
    t_start=Time.from_utc_date(2025, 12, 20).tdb(),
    t_end=Time.from_utc_date(2036, 1, 3).tdb(),
    force_model=force_model,
    integrator=integrator,
)

batch_generator = EphemerisGenerator(target_batch)
difforb_optical = batch_generator.optical_table(
    compare_times,
    observer,
    grid=True,
)
difforb_coord = SkyCoord(
    ra=np.asarray(difforb_optical.astrometric_ra, dtype=float) * u.deg,
    dec=np.asarray(difforb_optical.astrometric_dec, dtype=float) * u.deg,
    frame="icrs",
)

horizons_ra = np.empty((len(target_ids), len(time_offsets)))
horizons_dec = np.empty_like(horizons_ra)

for row_index, target_id in enumerate(tqdm(target_ids)):
    eph = Horizons(
        id=str(target_id),
        id_type="smallbody",
        location=observer_code,
        epochs=horizons_range,
    ).ephemerides(
        refsystem="ICRF",
        refraction=False,
        extra_precision=True,
        quantities="1",
        cache=True,
    )
    if len(eph) != len(time_offsets):
        raise RuntimeError(f"{target_id} returned {len(eph)} epochs")

    horizons_ra[row_index] = np.asarray(eph["RA"], dtype=float)
    horizons_dec[row_index] = np.asarray(eph["DEC"], dtype=float)

horizons_coord = SkyCoord(
    ra=horizons_ra * u.deg,
    dec=horizons_dec * u.deg,
    frame="icrs",
)

separation = difforb_coord.separation(horizons_coord).to_value(u.mas)

print("Targets:", len(target_ids))
print("Epochs: ", len(time_offsets))
print("Median (mas):", float(np.median(separation)))
print("P95 (mas):   ", float(np.percentile(separation, 95)))
print("P99 (mas):   ", float(np.percentile(separation, 99)))
print("Max (mas):   ", float(np.max(separation)))
```

```text title="Reference output"
Targets: 100
Epochs:  365
Median (mas): 0.039751306486715945
P95 (mas):    0.27954097710283615
P99 (mas):    0.49429578523240236
Max (mas):    1.077196629072347
```

Over all 36,500 target-epoch pairs (100 asteroids by 365 epochs), the median separation from JPL Horizons is 0.040 mas,
95 percent of pairs fall below 0.280 mas, 99 percent fall below 0.494 mas, and the maximum separation is 1.077 mas.

```python
years = np.asarray(time_offsets, dtype=float) / 365.25
p00, p05, p50, p95, p100 = np.percentile(separation, [0, 5, 50, 95, 100], axis=0)
flat = np.sort(separation.ravel())
cdf = np.arange(1, flat.size + 1, dtype=float) / flat.size

fig, (ax_time, ax_cdf) = plt.subplots(1, 2, figsize=(6.85, 2.85))

ax_time.fill_between(years, p00, p100, color="0.55", alpha=0.12, linewidth=0, label="0-100 percentile")
ax_time.fill_between(years, p05, p95, color="#1f77b4", alpha=0.18, linewidth=0, label="5-95 percentile")
ax_time.plot(years, p50, color="#1f77b4", linewidth=1.6, label="median")
ax_time.axhline(1.0, color="0.25", linestyle=(0, (4, 3)), linewidth=0.9, label="1 mas")
ax_time.set_yscale("log")
ax_time.set_xlabel("propagation time [yr]")
ax_time.set_ylabel("DiffOrb-Horizons separation [mas]")
ax_time.legend()

ax_cdf.plot(flat, cdf, color="0.4", linewidth=1.5)
ax_cdf.axvline(np.median(separation), color="#1f77b4", linewidth=1.1, label="median")
ax_cdf.axvline(np.percentile(separation, 95), color="#d95f02", linewidth=1.1, label="95th")
ax_cdf.axvline(1.0, color="0.25", linestyle=(0, (4, 3)), linewidth=0.9, label="1 mas")
ax_cdf.set_xscale("log")
ax_cdf.set_xlabel("DiffOrb-Horizons separation [mas]")
ax_cdf.set_ylabel("cumulative fraction")
ax_cdf.legend()

for ax in (ax_time, ax_cdf):
    ax.tick_params(which="both", direction="in", top=True, right=True)

fig.tight_layout()

fig_path = Path("numbered-small-bodies-vs-horizons.png")
fig.savefig(fig_path, dpi=400)
print(fig_path)
```

![Astrometric separation between DiffOrb and JPL Horizons for 100 numbered main-belt asteroids](../assets/numbered-small-bodies-vs-horizons.png)

This 100-target batch check serves as an external validation benchmark rather than a fixed unit test. Exact numbers can
change if JPL Horizons updates an orbit solution or if a different dynamical model, SPK kernel set, or software version
is used.

## Summary of Outputs

Propagating **85472 Xizezong** once and reusing `EphemerisGenerator(body)` (together with `batch_generator` for the
100-asteroid sample) produces:

- Optical tables with astrometric and apparent sky coordinates (`optical_table`).
- State vector tables and one-way light times (`vector_table`).
- Monostatic or bistatic radar tables with radar delay, Doppler shift, and pointing (`radar_table`).
- Heliocentric osculating-element tables (`elements_table`).
- Heliocentric apsides tables and planetary close-approach tables (`find_apsides`, `find_close_approaches`).
- Single-target and 100-target batched JPL Horizons validation plots.

## See Also

- [Dynamical Models](../concepts/dynamical-models.md),
  [Numerical Integrators and Dense Trajectories](../concepts/numerical-integrators-and-dense-trajectories.md),
  [Light-Time Model](../concepts/light-time-model.md), and
  [Ephemeris Products](../concepts/ephemeris-products.md): underlying models.
