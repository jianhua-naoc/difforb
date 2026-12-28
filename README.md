<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/difforb-banner-white.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/brand/difforb-banner.png">
  <img alt="DiffOrb" src="docs/assets/brand/difforb-banner.png" width="320">
</picture>

<p><strong>Differentiable, batchable small-body astrodynamics in JAX.</strong><br>
High-precision orbit propagation, orbit determination, and Horizons-like ephemeris products.</p>

<p>
  <a href="https://difforb.readthedocs.io/en/latest/"><img alt="Documentation" src="https://img.shields.io/badge/docs-Read%20the%20Docs-0d746c?style=flat-square"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square">
  <img alt="JAX" src="https://img.shields.io/badge/backend-JAX-0f2e33?style=flat-square">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-4b5563?style=flat-square"></a>
</p>

<p>
  <a href="https://difforb.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="https://difforb.readthedocs.io/en/latest/installation/">Installation</a> ·
  <a href="https://difforb.readthedocs.io/en/latest/concepts/">Concepts</a> ·
  <a href="https://difforb.readthedocs.io/en/latest/guides/">Guides</a> ·
  <a href="https://difforb.readthedocs.io/en/latest/workflows/">Workflows</a> ·
  <a href="https://difforb.readthedocs.io/en/latest/api/">API</a>
</p>

</div>

---

## Capabilities

- **Native JAX and Automatic Differentiation**: Supports end-to-end automatic differentiation, JIT compilation, and vectorization behind an object-oriented Python interface. Internally, DiffOrb uses automatic differentiation to compute differential-correction Jacobians and derive radar Doppler shifts from the converged delay model.
- **High-Precision Gauss-Radau Integrator**: Propagate BCRS orbits with an adaptive, arbitrary-odd-order Gauss-Radau integrator (15th, 19th, 23rd order, and higher) in double or 106-bit double-double precision, producing continuous dense trajectories for light-time reduction and ephemerides.
- **Automatic Batching and Grid Evaluation**: Evaluate many targets, epochs, observatories, or orbital states in one call without Python loops.
- **Composable Orbit Determination**: Double-r initial orbit determination, staged Levenberg-Marquardt differential correction, Carpino outlier rejection, catalog-level and observatory-level optical debiasing, observation weighting, non-gravitational parameters, comet photocenter offsets, Gaussian priors, solution comparison, and posterior sampling.
- **Horizons-Like Ephemeris Products**: Optical tables, monostatic and bistatic planetary radar tables, state vector tables, osculating-element tables, apsides, and close approaches from one shared trajectory.

## Installation

DiffOrb requires Python 3.12 or later.

```bash
python -m pip install difforb
```

Download the Earth orientation parameters (EOP), MPC observatory list, and catalog debiasing model:

```bash
python -m difforb.data install all
python -m difforb.data status
```

## Quick Start

### Propagate an orbit in double-double precision

```python
from difforb.body import SmallBody
from difforb.core import BCRS, State, Time
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator
from difforb.spk import set_default_ephemeris

set_default_ephemeris("/path/to/de441.bsp")

t0 = Time.from_tdb_date(2025, 1, 2).tdb()
t1 = Time.from_tdb_date(2025, 2, 15).tdb()
t_query = Time.from_tdb_date(2025, 1, 20).tdb()

state0 = State(
    tdb=t0,
    pos=[1.685775738339898, -1.336388854313325, -0.2144927004440800],
    vel=[0.008995712853117517, 0.006985684417802803, 0.004020851173846060],
    frame=BCRS,
)

force_model = DynamicSystem.from_standard_system().build_force_model()
integrator = GaussRadauIntegrator(order=23, precision="d64")

body = SmallBody.create(state0).propagate(t0, t1, force_model, integrator)
state = body.state(t_query, frame=BCRS)

print(state.frame.name)
print(state.pos)
print(state.vel)
```

```text
BCRS
[ 1.8396007  -1.20465751 -0.14124085]
[0.00809158 0.00763366 0.00411113]
```

### Run orbit determination and compare solutions

```python
from difforb.astrometry import (
    EgglDebiasPolicy,
    ObservatoryDebiasPolicy,
    VFCC17WeightPolicy,
    load_online_observations,
)
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator
from difforb.od import CarpinoOutlierPolicy, OrbitComparison, OrbitEstimator
from difforb.spk import set_default_ephemeris

set_default_ephemeris(["/path/to/de441.bsp", "/path/to/sb441-n16.bsp"])

obs = load_online_observations("2025 BC10")
force_model = DynamicSystem.from_extended_system().build_force_model()

estimator = OrbitEstimator(
    force_model=force_model,
    integrator=GaussRadauIntegrator(),
    weight_policy=VFCC17WeightPolicy(),
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
    outlier_policy=CarpinoOutlierPolicy(),
)

fit = estimator.fit(obs)
print(fit.report())

# Refit without radar observations and compare with the baseline solution
optical_fit = fit.refit(observations=obs.drop(kind="radar"))
print(OrbitComparison({"optical+radar": fit, "optical-only": optical_fit}).report())
```

<details>
<summary><strong>Executed Output (2025 BC10, 807 observations)</strong></summary>

```text
OrbitFit (2025 BC10)
  Status:         CONVERGED (correction_converged, 3 LM steps, 2 outlier iters)
  Epoch (TDB JD): 2460762.500000  |  Representation: BCRS
  Observations:   805/807 inliers (0 force_inliers, 0 force_outliers, 2 auto_outliers)
  Normalized RMS: 0.2916
  Optical RMS:    0.422" (RA*cosd=0.512", Dec=0.306")
  Radar RMS:      delay=0.473 us, Doppler=0.327 Hz
  Parameters (value +/- 1-sigma):
    x                = -1.108504391829e+00 +/- 1.5376e-08
    y                = -1.355488108870e-01 +/- 1.8878e-08
    z                = -3.950205723264e-02 +/- 1.8909e-08
    vx               = +1.471064093363e-02 +/- 2.2283e-09
    vy               = -1.150860811525e-02 +/- 2.2474e-09
    vz               = -6.603143162357e-03 +/- 2.5033e-09

OrbitComparison (reference='optical+radar', epoch_tdb_jd=2460762.500000)
        label  converged  num_observations  num_inliers  num_force_inliers  num_force_outliers  num_auto_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  delta_r_km  delta_v_mm_s
optical+radar       True               807          805                  0                   0                  2            0        0.291580            0.421792      0.473085        0.326727     0.00000      0.000000
 optical-only       True               799          797                  0                   0                  2            0        0.281403            0.400798           NaN             NaN    85.20118    131.219885
```

</details>

## Documentation

| Section | Description |
| :--- | :--- |
| [**Installation**](https://difforb.readthedocs.io/en/latest/installation/) | Package setup, external data installation, and SPK kernel configuration |
| [**Concepts**](https://difforb.readthedocs.io/en/latest/concepts/) | Time scales, reference frames, dynamical models, Gauss-Radau integration, debiasing, and estimation theory |
| [**Guides**](https://difforb.readthedocs.io/en/latest/guides/) | Task-focused tutorials with runnable code and executed outputs |
| [**Workflows**](https://difforb.readthedocs.io/en/latest/workflows/) | End-to-end Horizons-validated ephemeris and orbit-determination pipelines |
| [**API Reference**](https://difforb.readthedocs.io/en/latest/api/) | Module signatures, parameters, and return fields |

## License

DiffOrb source code, documentation, and DiffOrb-maintained bundled data files are licensed under the Apache License,
Version 2.0. Data files downloaded from external sources remain governed by the original providers' terms.
