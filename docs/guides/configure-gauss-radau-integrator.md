# Adaptive Gauss-Radau Integrator

DiffOrb propagates small-body trajectories using an adaptive, arbitrary-odd-order, dual-precision Gauss-Radau
collocation integrator (`GaussRadauIntegrator`, denoted GR-$N$ where $N = 2m + 1 \ge 7$). Standard 64-bit double
precision (`precision="f64"`) with order 15 reproduces the classic IAS15 scheme, while 106-bit double-double precision
(`precision="d64"`) paired with higher odd orders suppresses roundoff accumulation far below the binary64 floor.

!!! note
    The examples below require a planetary SPK kernel (`de441.bsp`) covering the 1-year propagation span (see
    [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)).

## 1. Default configuration (GR15 in `f64`)

Calling `GaussRadauIntegrator()` with no arguments selects 15th-order collocation (GR15, reproducing IAS15) in standard
IEEE 754 double precision (`precision="f64"`) with tolerance `1e-12` and the generalized PRS23 step-size controller
(`adaptive_mode=2`):

```python
from difforb.integrator import GaussRadauIntegrator

gr15 = GaussRadauIntegrator()
print(gr15)
```

```text title="Output"
<GaussRadauIntegrator order=15 precision=f64 tol=+1.000000000000000E-12 max_steps=2048 initial_step=+1.000000000000000E-06 adaptive_mode=2 safety_factor=+2.500000000000000E-01 min_step=+0.000000000000000E+00>
```

### `GaussRadauIntegrator` parameters

The first 3 arguments (`order`, `tol`, `max_steps`) may be passed positionally or by keyword. The remaining 5
are keyword-only:

| Parameter | Default | Role |
| --- | --- | --- |
| `order` | `15` | Odd Gauss-Radau collocation order with `order >= 7` (for example `15`, `19`, `23`, or `27`). |
| `tol` | `None` (`1e-12` for `f64`, `1e-16` for `d64`) | Adaptive step-size error tolerance. |
| `max_steps` | `2048` | Pre-allocated dense-output step capacity in each direction (forward and backward). |
| `precision` | `"f64"` | Arithmetic backend: `"f64"` (IEEE 754 binary64) or `"d64"` (106-bit double-double). |
| `initial_step` | `1e-6` | Initial trial step size in days. |
| `adaptive_mode` | `2` | Step-size controller: `1` for RS2015 (Rein & Spiegel 2015) or `2` for PRS23 (Pham, Rein & Spiegel 2024). |
| `safety_factor` | `0.25` | Minimum step-ratio threshold for accepting a trial step. Its reciprocal `1 / safety_factor` caps step growth. |
| `min_step` | `0.0` | Lower floor on the proposed next step size in days (`0.0` disables the floor). |

If `tol` is omitted (`tol=None`), `GaussRadauIntegrator` automatically selects `1e-12` for `"f64"` and `1e-16` for
`"d64"`.

## 2. Choose double-double precision (`d64`) and collocation order

Over multi-decade propagations, deeply chaotic trajectories, or repeated close planetary encounters, binary64 roundoff
error eventually limits accuracy even at 15th order. Switching to `precision="d64"` evaluates state updates,
gravitational forces, SPK polynomials, and variational derivatives in 106-bit double-double arithmetic.

At strict tolerances, higher odd collocation orders take much larger steps and run faster than GR15 in `d64`. For the
default `d64` tolerance `tol=1e-16`, **GR23 (`order=23`)** provides the best balance between step size and
computational cost. Above order 23, runtime plateaus while compilation cost and dense buffer size increase. For tighter
tolerances such as `1e-20` to `1e-24`, **GR27 (`order=27`)** is recommended.

Below we compare GR15 (`f64`) and GR23 (`d64`) over a 1-year propagation in the standard dynamical system:

```python
import numpy as np

from difforb.body import SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator
from difforb.spk import set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")
force_model = DynamicSystem.from_standard_system().build_force_model()

t0 = Time.from_tdb_date(2024, 1, 2).tdb()
t1 = Time.from_tdb_date(2025, 1, 2).tdb()
state0 = State(
    tdb=t0,
    pos=[1.685775738339898, -1.336388854313325, -0.2144927004440800],
    vel=[0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
    frame=BCRS,
)

gr15 = GaussRadauIntegrator(order=15, tol=1e-12)
gr23 = GaussRadauIntegrator(order=23, precision="d64", tol=1e-16)
print(gr23)

s15 = SmallBody.create(state0).propagate(t0, t1, force_model, gr15).state(t1, frame=BCRS)
s23 = SmallBody.create(state0).propagate(t0, t1, force_model, gr23).state(t1, frame=BCRS)

AU_M = 149597870700.0
pos_diff_m = float(np.linalg.norm(np.asarray(s15.pos) - np.asarray(s23.pos))) * AU_M
print(f"1-yr GR15 (f64) vs GR23 (d64) position difference: {pos_diff_m:.3e} m")
```

```text title="Output"
<GaussRadauIntegrator order=23 precision=d64 tol=+1.000000000000000E-16 max_steps=2048 initial_step=+1.000000000000000E-06 adaptive_mode=2 safety_factor=+2.500000000000000E-01 min_step=+0.000000000000000E+00>
1-yr GR15 (f64) vs GR23 (d64) position difference: 6.643e-05 m
```

Over a smooth 1-year main-belt arc, GR15 (`f64`) and GR23 (`d64`) agree to 0.066 mm, right at the binary64 roundoff
scale of a 2 au orbit. The advantage of GR23 (`d64`) increases over multi-decade spans, eccentric comets, and close
planetary flybys where binary64 roundoff accumulates over thousands of steps.

!!! warning
    Standard 64-bit arithmetic (`precision="f64"`) cannot resolve local truncation errors below its roundoff floor,
    which causes excessive step rejections if `tol` is set below `1e-13`. Switch to `precision="d64"` (with `order=23`
    or `27`) for tolerances below `1e-13`.

## 3. Tune step-size control and buffer capacity

### Step-size controller (`adaptive_mode` and `safety_factor`)

- `adaptive_mode=2` (default) uses the generalized PRS23 timescale criterion (Pham, Rein & Spiegel 2024), which adapts
  smoothly during close planetary encounters and checks high-order collocation tail decay before accepting a step.
- `adaptive_mode=1` uses the generalized RS2015 error-ratio criterion (Rein & Spiegel 2015). If you switch to
  `adaptive_mode=1`, pair it with a realistic `initial_step` (such as `0.1` days) rather than the tiny `1e-6` day
  default.
- `safety_factor` defaults to `0.25`. A trial step is accepted if `raw_ratio >= safety_factor`, and next-step growth is
  capped at `1 / safety_factor`. Thus, a larger value closer to `1.0` is more conservative.

```python
gr15_prs = GaussRadauIntegrator(order=15, tol=1e-12, adaptive_mode=2, initial_step=0.1)
gr15_rs = GaussRadauIntegrator(order=15, tol=1e-12, adaptive_mode=1, initial_step=0.1)

s_prs = SmallBody.create(state0).propagate(t0, t1, force_model, gr15_prs).state(t1, frame=BCRS)
s_rs = SmallBody.create(state0).propagate(t0, t1, force_model, gr15_rs).state(t1, frame=BCRS)

mode_diff_m = float(np.linalg.norm(np.asarray(s_prs.pos) - np.asarray(s_rs.pos))) * AU_M
print(f"1-yr PRS23 vs RS2015 position difference: {mode_diff_m:.3e} m")
```

```text title="Output"
1-yr PRS23 vs RS2015 position difference: 3.547e-04 m
```

### Buffer capacity (`max_steps`) and initial step (`initial_step`)

Since JAX requires fixed-shape arrays inside compiled loops, `max_steps` sets the maximum number of accepted steps
stored in each propagation direction (forward and backward):

- Increase `max_steps` (for example to `4096` or `8192`) for multi-decade propagations, high-eccentricity comets, or
  very tight tolerances.
- Keep `max_steps` moderate (`512` to `2048`) for short arcs or large batched runs to reduce memory usage.
- Set `initial_step` to a modest fraction of the orbital timescale (such as `0.1` or `0.2` days for main-belt and
  near-Earth asteroids) to skip early step-growth warm-up from `1e-6` days.

```python
long_arc = GaussRadauIntegrator(
    order=15,
    tol=1e-12,
    max_steps=8192,
    initial_step=0.1,
    min_step=1e-6,
)
print(long_arc)
```

```text title="Output"
<GaussRadauIntegrator order=15 precision=f64 tol=+1.000000000000000E-12 max_steps=8192 initial_step=+1.000000000000000E-01 adaptive_mode=2 safety_factor=+2.500000000000000E-01 min_step=+1.000000000000000E-06>
```

## 4. Reuse the same integrator in orbit determination

Any `GaussRadauIntegrator` instance works identically in `SmallBody.propagate(...)` and `OrbitEstimator(...)`,
including exact forward-mode differentiation in both `"f64"` and `"d64"` precision:

```python
from difforb.od import OrbitEstimator

estimator = OrbitEstimator(
    force_model=force_model,
    integrator=gr23,
)
print(estimator)
```

```text title="Output"
<OrbitEstimator orbit_representation=BCRS weight_policy=VFCC17 debias_policy=Eggl outlier_policy=CarpinoOutlierPolicy has_prior=False>
```

## See Also

- [Numerical Integrators and Dense Trajectories](../concepts/numerical-integrators-and-dense-trajectories.md):
  Gauss-Radau collocation, double-double arithmetic, and dense output.
- [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md): checking
  trajectory coverage and evaluating dense states.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): configuring an integrator inside
  `OrbitEstimator`.
- [Integrator API](../api/integrator.md): complete signatures of `GaussRadauIntegrator`.
