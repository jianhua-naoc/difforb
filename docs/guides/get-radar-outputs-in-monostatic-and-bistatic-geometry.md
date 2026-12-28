# Planetary Radar Ephemerides

Planetary radar experiments require 2 distinct ephemeris modes: **receive-epoch mode** (`epoch_at="receive"`) for
reducing recorded delay and Doppler astrometry, and **transmit-epoch mode** (`epoch_at="transmit"`) for antenna
pointing and Doppler guidance before a scheduled transmit epoch. DiffOrb supports both modes in monostatic (`tx == rx`)
and bistatic (`tx != rx`) geometry through `EphemerisGenerator.radar_table(...)`, demonstrated below on **2025 BC10**
at Goldstone DSS-14 and Green Bank GBT.

!!! note
    The examples below require planetary (`de441.bsp`) and asteroid (`sb441-n16.bsp`) SPK kernels (see
    [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)). The propagated trajectory must cover
    the reference epoch as well as the bounce, transmit, and receive epochs reached by the two-way light-time solver.

## 1. Propagate the target and build `EphemerisGenerator`

Start from a BCRS state of **2025 BC10** at TDB JD 2460741.5, propagate through 2025 April 6 UTC under the extended
dynamical system, and construct ground `Site` objects for Goldstone DSS-14 (`"-14"`) and the Green Bank Telescope
(`"-9"`). Prefer JPL radar codes (`"-14"`, `"-9"`) over general MPC codes for accurate antenna coordinates, pass
`tx_freq` in Hz (multiplying JPL MHz values by $10^6$), and keep query epochs on or after 1962 January 1 UTC:

```python
from difforb.body import Site, SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.ephemeris import EphemerisGenerator
from difforb.integrator import GaussRadauIntegrator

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
    t0.tdb(),
    Time.from_utc_date(2025, 4, 6).tdb(),
    force_model,
    integrator,
)

dss14 = Site.from_code("-14").require_ground()
gbt = Site.from_code("-9").require_ground()
tx_freq = 8.56e9  # 8560 MHz in Hz

generator = EphemerisGenerator(body)
print("Trajectory ready:", body.trajectory is not None)
```

```text title="Output"
Trajectory ready: True
```

### `EphemerisGenerator.radar_table(...)` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `t` | *(required)* | Scalar or batched `Time` reference epoch (must be on or after 1962 January 1 UTC). |
| `rx` | *(required)* | Receiving `Site` (typically a ground site, while space sites return `NaN` pointing angles). |
| `tx` | `None` | Transmitting `Site` (typically a ground site). If omitted, `tx` defaults to `rx` (monostatic radar). |
| `tx_freq` | `0.0` | Transmitted carrier frequency in Hz (multiply JPL MHz values by $10^6$). |
| `epoch_at` | `"receive"` | `"receive"` treats `t` as the echo receive epoch. `"transmit"` treats `t` as the signal transmit epoch. |
| `grid` | `False` | `True` evaluates the Cartesian product over batched targets, epochs, and sites. |

## 2. Compare monostatic delay and Doppler shift with JPL observations

If `tx` is omitted, `radar_table(...)` uses `rx` as both transmitter and receiver. Below we evaluate one Goldstone
delay epoch and one Doppler epoch from the NASA/JPL Small-Body Radar Astrometry database for **2025 BC10** and inspect
the differences (`model - JPL`):

```python
delay_epoch = Time.from_utc_date(2025, 4, 5, 19, 50, 0.0)
jpl_delay_us = 25268924.08
delay_pred = generator.radar_table(
    delay_epoch,
    rx=dss14,
    tx_freq=tx_freq,
)

doppler_epoch = Time.from_utc_date(2025, 4, 5, 19, 30, 0.0)
jpl_doppler_hz = -245905.543
doppler_pred = generator.radar_table(
    doppler_epoch,
    rx=dss14,
    tx_freq=tx_freq,
)

print(
    f"Monostatic delay (us):   {float(delay_pred.radar_delay):.3f} "
    f"(JPL: {jpl_delay_us:.2f}, diff: {float(delay_pred.radar_delay) - jpl_delay_us:+.3f} us)"
)
print(f"Two-way range (au):      {float(delay_pred.radar_range):.8f}")
print(
    f"Monostatic Doppler (Hz): {float(doppler_pred.radar_doppler):.3f} "
    f"(JPL: {jpl_doppler_hz:.3f}, diff: {float(doppler_pred.radar_doppler) - jpl_doppler_hz:+.3f} Hz)"
)
print(f"Two-way rate (au/d):     {float(doppler_pred.radar_rate):.9f}")
```

```text title="Output"
Monostatic delay (us):   25268924.209 (JPL: 25268924.08, diff: +0.129 us)
Two-way range (au):      0.05063864
Monostatic Doppler (Hz): -245905.756 (JPL: -245905.543, diff: -0.213 Hz)
Two-way rate (au/d):     0.004973979
```

Both observables match the JPL radar observations to well within the 1 $\mu\mathrm{s}$ and 1 Hz measurement
uncertainties (+0.129 $\mu\mathrm{s}$ in delay and -0.213 Hz in Doppler shift). All 4 printed radar observables
(`radar_delay` in $\mu\mathrm{s}$, `radar_doppler` in Hz, `radar_range` in au, and `radar_rate` in
$\mathrm{au}\,\mathrm{day}^{-1}$) are two-way quantities.

## 3. Compute bistatic delay, Doppler shift, and separate endpoint pointing

To model a bistatic experiment (here Goldstone DSS-14 transmitting to Green Bank GBT), pass distinct `tx=` and `rx=`
sites. `radar_table(...)` solves the up-leg from `tx` to the bounce epoch and the down-leg from the bounce epoch to
`rx`. It returns separate transmitter and receiver azimuth and elevation angles:

```python
bistatic = generator.radar_table(
    delay_epoch,
    rx=gbt,
    tx=dss14,
    tx_freq=tx_freq,
)

print(
    f"Bistatic (DSS-14 -> GBT) delay (us):   {float(bistatic.radar_delay):.3f} "
    f"(diff vs monostatic: {float(bistatic.radar_delay - delay_pred.radar_delay):+.3f} us)"
)
print(
    f"Bistatic (DSS-14 -> GBT) Doppler (Hz): {float(bistatic.radar_doppler):.3f} "
    f"(diff vs monostatic: {float(bistatic.radar_doppler - delay_pred.radar_doppler):+.3f} Hz)"
)
print(f"Bistatic TX az/el (deg): {float(bistatic.tx_azimuth):.4f}, {float(bistatic.tx_elevation):.4f}")
print(f"Bistatic RX az/el (deg): {float(bistatic.rx_azimuth):.4f}, {float(bistatic.rx_elevation):.4f}")
```

```text title="Output"
Bistatic (DSS-14 -> GBT) delay (us):   25260759.343 (diff vs monostatic: -8164.867 us)
Bistatic (DSS-14 -> GBT) Doppler (Hz): -258521.741 (diff vs monostatic: -3287.457 Hz)
Bistatic TX az/el (deg): 66.4628, 25.9494
Bistatic RX az/el (deg): 85.4653, 55.3377
```

Relative to monostatic DSS-14, the eastern baseline to Green Bank shortens the round-trip delay by 8.165 ms and changes
the received Doppler shift by -3.287 kHz, while the target is at 25.95 degrees elevation at DSS-14 and 55.34
degrees elevation at GBT.

## 4. Compute transmit-epoch pointing for radar guidance

During observation planning, the scheduled transmit epoch at the observatory is known ahead of the echo receive epoch. Setting
`epoch_at="transmit"` solves the two-way light-time geometry forward in time from the transmit epoch:

```python
guidance = generator.radar_table(
    doppler_epoch,
    rx=dss14,
    tx_freq=tx_freq,
    epoch_at="transmit",
)

print(f"Guidance TX az/el (deg): {float(guidance.tx_azimuth):.4f}, {float(guidance.tx_elevation):.4f}")
print(f"Guidance RX az/el (deg): {float(guidance.rx_azimuth):.4f}, {float(guidance.rx_elevation):.4f}")
print(f"Guidance round-trip delay (us): {float(guidance.radar_delay):.3f}")
```

```text title="Output"
Guidance TX az/el (deg): 64.1140, 21.9859
Guidance RX az/el (deg): 64.1607, 22.0605
Guidance round-trip delay (us): 25234524.414
```

Even for a monostatic antenna, the 25.23 s round-trip light time shifts the target by 0.047 degrees in azimuth and
0.075 degrees in elevation between the transmit epoch (`tx_azimuth`, `tx_elevation`) and the receive epoch (`rx_azimuth`,
`rx_elevation`).

## See Also

- [Light-Time Model](../concepts/light-time-model.md): two-way radar light-time and automatic-differentiation Doppler
  formulation.
- [Elements, Apsides, and Close Approaches](elements-apsides-and-close-approaches.md): osculating elements and orbital
  events from the same trajectory.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md) and
  [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): joint optical and radar orbit fits and
  multi-solution radar prediction comparisons via `OrbitComparison.ephemeris_generator(...)`.
- [Ephemeris Products API](../api/ephemeris.md): complete signatures of `EphemerisGenerator.radar_table`.
