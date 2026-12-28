# Non-Gravitational Parameters

Small bodies can experience weak non-gravitational accelerations from the Yarkovsky effect, cometary
outgassing, or solar radiation pressure. DiffOrb lets you attach parameterized non-gravitational force terms directly to
a `DynamicSystem`, choose which parameters are fitted versus held fixed, and estimate them jointly with the 6-element
orbital state inside `OrbitEstimator`. (For comet optical photocenter offsets `S0`, which belong to the optical
measurement model rather than the dynamical force model, see
[Comet Photocenter Offset](estimate-comet-photocenter-offset.md).)

The examples below demonstrate 3 real targets modeled in the JPL Small-Body Database (SBDB): the near-Earth asteroid
**2006 WB** for `EmpiricalYarkovskyEffect`, the periodic comet **19P/Borrelly** for standard water-ice
`CometOutgassingEffect`, and the interstellar comet **2I/Borisov** for a custom sublimation law and outgassing lag `DT`.

!!! note
    Install the default data files (`python -m difforb.data install all`), keep `de441.bsp` and `sb441-n16.bsp`
    available locally, and download the observation files via `load_online_observations("2006 WB", ...)`,
    `load_online_observations("19P", ...)`, and `load_online_observations("2I", ...)` (see
    [Loading and Filtering Observations](load-observations.md)).

## Supported Built-In Models

DiffOrb provides 3 built-in non-gravitational force terms:

| Model | Fitted parameters | Default prefix | Main use |
| --- | --- | --- | --- |
| `CometOutgassingEffect` | Any subset of `A1`, `A2`, `A3`, `DT` | `"Outgassing"` | Marsden cometary outgassing with optional activity lag |
| `EmpiricalYarkovskyEffect` | `A2` | `"Yarkovsky"` | Empirical Yarkovsky effect ($\propto r^{-2}$) |
| `EmpiricalRadiationPressure` | `A1` | `"RadiationPressure"` | Empirical radial solar radiation pressure ($\propto r^{-2}$) |

## 1. Configure `EmpiricalYarkovskyEffect`

Each non-gravitational force accepts initial parameter values in $\mathrm{au}\,\mathrm{day}^{-2}$ (and `DT` in TDB days
for cometary outgassing) together with an `estimated_params` tuple selecting which parameters are free during
differential correction.

### `EmpiricalYarkovskyEffect` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `sun` | `None` | Optional `EphemerisBody("sun")` providing the heliocentric direction and distance. If omitted, it is resolved from the default ephemeris. |
| `estimated_params` | `("A2",)` | Tuple of parameter names to estimate (`()` keeps `A2` fixed). |
| `A2` | `0.0` | Initial transverse acceleration at 1 au in $\mathrm{au}\,\mathrm{day}^{-2}$. |
| `param_prefix` | `"Yarkovsky"` | Prefix forming the parameter name `"Yarkovsky_A2"`. |

```python
from difforb.dynamics import DynamicSystem, EmpiricalYarkovskyEffect
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

system_yark = DynamicSystem.from_extended_system()
system_yark.add_non_grav_force(
    EmpiricalYarkovskyEffect(A2=0.0, estimated_params=("A2",))
)

force_model_yark = system_yark.build_force_model()

print("Estimated parameter names:", force_model_yark.get_all_estimated_param_names())
print("Initial parameter values: ", force_model_yark.get_all_estimated_params().tolist())
```

```text title="Output"
Estimated parameter names: ['Yarkovsky_A2']
Initial parameter values:  [0.0]
```

## 2. Detect the Yarkovsky effect on 2006 WB

**2006 WB** is an Aten near-Earth asteroid observed from 2006 November 16 to 2024 December 11 (321 optical observations
and 14 planetary radar measurements). Over this 18-year optical-and-radar arc, the Yarkovsky effect produces a
strong orbital signature.

Below we build an `OrbitEstimator` with `force_model_yark` and fit the 6 orbital coordinates together with
`"Yarkovsky_A2"` in one solve:

```python
from difforb.astrometry import (
    EgglDebiasPolicy,
    ObservatoryDebiasPolicy,
    load_local_observations,
)
from difforb.core import BCRS, State, Time
from difforb.integrator import GaussRadauIntegrator
from difforb.od import OrbitEstimator

obs_wb = load_local_observations("/path/to/2006_WB.psv")

# Reference BCRS state at JD 2461200.5 (2026-06-09.0 TDB, JPL SBDB #47 epoch)
initial_wb = State(
    tdb=Time.from_tdb_jd(2461200.5, 0.0).tdb(),
    pos=[0.6581025151633557, 0.6982642811928926, 0.2773070431693935],
    vel=[-0.01185476794239504, 0.008691178788598724, 0.005169734138134688],
    frame=BCRS,
)

est_wb = OrbitEstimator(
    force_model=force_model_yark,
    integrator=GaussRadauIntegrator(max_steps=4096),
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
)

fit_yark = est_wb.fit(obs_wb, initial_orbit=initial_wb)
print(fit_yark.report())
```

```text title="Output"
OrbitFit (2006 WB)
  Status:         CONVERGED (correction_converged, 10 LM steps, 4 outlier iters)
  Epoch (TDB JD): 2461200.500000  |  Representation: BCRS
  Observations:   330/335 inliers (0 force_inliers, 0 force_outliers, 5 auto_outliers)
  Normalized RMS: 0.4625
  Optical RMS:    0.545" (RA*cosd=0.591", Dec=0.495")
  Radar RMS:      delay=1.717 us, Doppler=0.099 Hz
  Parameters (value +/- 1-sigma):
    x                = +6.581025251182e-01 +/- 8.7664e-08
    y                = +6.982642764862e-01 +/- 6.3393e-08
    z                = +2.773070401518e-01 +/- 4.1381e-08
    vx               = -1.185476788861e-02 +/- 1.3551e-09
    vy               = +8.691178813970e-03 +/- 1.5417e-09
    vz               = +5.169734110149e-03 +/- 8.9765e-10
    Yarkovsky_A2     = -7.409514163645e-14 +/- 4.3190e-15  (SNR=17.2)
```

Over 330 active inliers, the joint 7-parameter fit achieves a normalized RMS of 0.4625 and an optical RMS of
0.545 arcsec, together with radar RMS values of 1.717 $\mu\mathrm{s}$ in delay and 0.099 Hz in Doppler shift. The
fitted $A_2$ is $-7.41 \pm 0.43 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$ (SNR = 17.2), which agrees with
the published JPL SBDB #47 value ($-7.31 \pm 0.49 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$ from 330
observations over the same arc) within $0.25\sigma$. For a side-by-side comparison of this Yarkovsky solution with gravity-only, optical-only, and catalog-only debiasing
fits on **2006 WB**, see [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md).

## 3. Estimate water-ice cometary outgassing on 19P/Borrelly

For active comets, `CometOutgassingEffect` models radial (`A1`), transverse (`A2`), and normal (`A3`) accelerations
scaled by the Marsden water-ice sublimation law. Any parameter omitted from `estimated_params` stays fixed during
differential correction.

Below we fit **19P/Borrelly** over the 2014 July 29 to 2025 July 12 arc of JPL SBDB #K283/1 (2,563 MPC optical
observations), estimating `A1` and `A2` while keeping `A3=0.0` fixed:

```python
from difforb.astrometry import CometWeightPolicy
from difforb.dynamics import CometOutgassingEffect

obs_19p = load_local_observations("/path/to/19P.psv").select(
    after="2014-07-29",
    before="2025-07-13",
)

system_19p = DynamicSystem.from_extended_system()
system_19p.add_non_grav_force(
    CometOutgassingEffect(
        A1=0.0,
        A2=0.0,
        A3=0.0,
        estimated_params=("A1", "A2"),
    )
)

# Reference BCRS state at JD 2459286.5 (2021-03-13.0 TDB, JPL SBDB #K283/1 epoch)
initial_19p = State(
    tdb=Time.from_tdb_jd(2459286.5, 0.0).tdb(),
    pos=[1.455301702839016, -2.029453667732946, -2.195484692259069],
    vel=[0.003044687176916595, 0.008605483657650632, 0.00347101458755855],
    frame=BCRS,
)

est_19p = OrbitEstimator(
    force_model=system_19p.build_force_model(),
    weight_policy=CometWeightPolicy(),
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
)

fit_19p = est_19p.fit(obs_19p, initial_orbit=initial_19p)
print(fit_19p.report())
```

```text title="Output"
OrbitFit (P/1904 Y2)
  Status:         CONVERGED (correction_converged, 9 LM steps, 5 outlier iters)
  Epoch (TDB JD): 2459286.500000  |  Representation: BCRS
  Observations:   2458/2563 inliers (0 force_inliers, 0 force_outliers, 105 auto_outliers)
  Normalized RMS: 0.6246
  Optical RMS:    0.663" (RA*cosd=0.690", Dec=0.636")
  Parameters (value +/- 1-sigma):
    x                = +1.455301703433e+00 +/- 9.0404e-07
    y                = -2.029453761352e+00 +/- 5.3532e-07
    z                = -2.195484587985e+00 +/- 4.2666e-07
    vx               = +3.044687137632e-03 +/- 2.8356e-09
    vy               = +8.605483903495e-03 +/- 9.0279e-10
    vz               = +3.471014122005e-03 +/- 1.5075e-09
    Outgassing_A1    = +3.155459791397e-09 +/- 1.0026e-10  (SNR=31.5)
    Outgassing_A2    = -6.022877354115e-10 +/- 3.5309e-11  (SNR=17.1)
```

Over 2,458 inliers, DiffOrb recovers `Outgassing_A1` = $+3.155 \pm 0.100 \times 10^{-9}\,\mathrm{au}\,\mathrm{day}^{-2}$
(SNR = 31.5) and `Outgassing_A2` = $-6.023 \pm 0.353 \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$
(SNR = 17.1). Both components agree within $0.2\sigma$ with JPL SBDB #K283/1
($A_1 = +3.142 \pm 0.100 \times 10^{-9}$ and $A_2 = -5.960 \pm 0.350 \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$,
from 2,462 observations).

## 4. Customize the Marsden sublimation law on 2I/Borisov

`CometOutgassingEffect` evaluates the Marsden radial distance law:

\[
g(r) = \alpha \left(\frac{r}{r_0}\right)^{-m} \left[1 + \left(\frac{r}{r_0}\right)^n\right]^{-k}
\]

Here $\alpha$ normalizes $g(1\,\mathrm{au}) = 1$ for a given $(r_0, m, n, k)$ set. The defaults correspond to water-ice
sublimation ($r_0 = 2.808$ au, $m = 2.15$, $n = 5.093$, $k = 4.6142$, $\alpha = 0.1112620426$), and all 5 parameters
can be overridden for comets driven by more volatile species.

For example, the interstellar comet **2I/Borisov** (C/2019 Q4) remained active at large heliocentric distances. JPL
SBDB #54 replaces the water-ice law with an inverse-square law ($r_0 = 1.0$, $\alpha = 1.0$, $m = 2.0$, $n = 0.0$,
$k = 0.0$). Below we fit **2I/Borisov** over the 2019 February 24 to 2020 September 30 arc (3,349 MPC optical
observations) using this custom law with symmetric outgassing (`DT=0.0`):

```python
obs_2i = load_local_observations("/path/to/2I.psv").select(
    after="2019-02-24",
    before="2020-10-01",
)

system_2i = DynamicSystem.from_extended_system()
system_2i.add_non_grav_force(
    CometOutgassingEffect(
        A1=0.0,
        A2=0.0,
        A3=0.0,
        r0=1.0,
        alpha=1.0,
        m=2.0,
        n=0.0,
        k=0.0,
        estimated_params=("A1", "A2", "A3"),
    )
)

# Reference BCRS state at JD 2458853.5 (2020-01-05.0 TDB, JPL SBDB #54 epoch)
initial_2i = State(
    tdb=Time.from_tdb_jd(2458853.5, 0.0).tdb(),
    pos=[-1.750254876060524, 0.8062403277080631, -0.8391116395135427],
    vel=[-0.003274729536356119, -0.01273441796819678, -0.02137666056723257],
    frame=BCRS,
)

est_2i = OrbitEstimator(
    force_model=system_2i.build_force_model(),
    weight_policy=CometWeightPolicy(),
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
)

fit_2i = est_2i.fit(obs_2i, initial_orbit=initial_2i)
print(fit_2i.report())
```

```text title="Output"
OrbitFit (2I)
  Status:         CONVERGED (correction_converged, 9 LM steps, 5 outlier iters)
  Epoch (TDB JD): 2458853.500000  |  Representation: BCRS
  Observations:   3296/3349 inliers (0 force_inliers, 0 force_outliers, 53 auto_outliers)
  Normalized RMS: 0.6163
  Optical RMS:    0.933" (RA*cosd=0.776", Dec=1.067")
  Parameters (value +/- 1-sigma):
    x                = -1.750258989779e+00 +/- 4.4089e-06
    y                = +8.062429186128e-01 +/- 6.2495e-07
    z                = -8.391211417689e-01 +/- 3.1682e-06
    vx               = -3.274858737994e-03 +/- 4.8707e-08
    vy               = -1.273449322207e-02 +/- 2.9559e-08
    vz               = -2.137704088692e-02 +/- 6.1642e-08
    Outgassing_A1    = +4.632647703094e-08 +/- 2.4775e-09  (SNR=18.7)
    Outgassing_A2    = +3.164220954298e-08 +/- 4.9932e-09  (SNR=6.3)
    Outgassing_A3    = +1.826551425340e-09 +/- 1.3863e-09  (SNR=1.3)
```

## 5. Fix or estimate the outgassing lag `DT`

Active comets often show asymmetric outgassing relative to perihelion. `CometOutgassingEffect` models this asymmetry
through an optional activity lag `DT` in TDB days, evaluating $g(r)$ at the shifted heliocentric distance
$r(t - \Delta T)$ along the instantaneous two-body orbit (`DT=0.0` recovers the symmetric model).

Continuing from `fit_2i` above, we warm-start an asymmetric fit that estimates `DT` freely alongside `A1`, `A2`, and
`A3` from `DT=0.0`. For comparison, we also show a second fit that holds `DT=-65.13` fixed by omitting `"DT"` from
`estimated_params`:

```python
system_2i_dt = DynamicSystem.from_extended_system()
system_2i_dt.add_non_grav_force(
    CometOutgassingEffect(
        A1=fit_2i.parameters["Outgassing_A1"],
        A2=fit_2i.parameters["Outgassing_A2"],
        A3=fit_2i.parameters["Outgassing_A3"],
        DT=0.0,
        r0=1.0,
        alpha=1.0,
        m=2.0,
        n=0.0,
        k=0.0,
        estimated_params=("A1", "A2", "A3", "DT"),
    )
)

fit_2i_dt = est_2i.replace(force_model=system_2i_dt.build_force_model()).fit(
    obs_2i,
    initial_orbit=fit_2i.orbit,
)
print(fit_2i_dt.report())

# Fix DT at -65.13 days by omitting "DT" from estimated_params
system_2i_fixed_dt = DynamicSystem.from_extended_system()
system_2i_fixed_dt.add_non_grav_force(
    CometOutgassingEffect(
        A1=fit_2i.parameters["Outgassing_A1"],
        A2=fit_2i.parameters["Outgassing_A2"],
        A3=fit_2i.parameters["Outgassing_A3"],
        DT=-65.13,
        r0=1.0,
        alpha=1.0,
        m=2.0,
        n=0.0,
        k=0.0,
        estimated_params=("A1", "A2", "A3"),
    )
)

fit_2i_fixed_dt = est_2i.replace(force_model=system_2i_fixed_dt.build_force_model()).fit(
    obs_2i,
    initial_orbit=fit_2i.orbit,
)
print()
print("Fixed-DT parameter names:", fit_2i_fixed_dt.parameter_names)
print(f"Fixed-DT nRMS: {fit_2i_fixed_dt.normalized_rms:.4f}")
```

```text title="Output"
OrbitFit (2I)
  Status:         CONVERGED (correction_converged, 49 LM steps, 5 outlier iters)
  Epoch (TDB JD): 2458853.500000  |  Representation: BCRS
  Observations:   3298/3349 inliers (0 force_inliers, 0 force_outliers, 51 auto_outliers)
  Normalized RMS: 0.6148
  Optical RMS:    0.930" (RA*cosd=0.776", Dec=1.062")
  Parameters (value +/- 1-sigma):
    x                = -1.750253345119e+00 +/- 5.1486e-06
    y                = +8.062443250516e-01 +/- 6.4985e-07
    z                = -8.391155266777e-01 +/- 3.9769e-06
    vx               = -3.274931454219e-03 +/- 4.6815e-08
    vy               = -1.273444112581e-02 +/- 3.3842e-08
    vz               = -2.137691073430e-02 +/- 7.7368e-08
    Outgassing_A1    = +4.058155243072e-08 +/- 3.0130e-09  (SNR=13.5)
    Outgassing_A2    = +5.054969254132e-08 +/- 7.5796e-09  (SNR=6.7)
    Outgassing_A3    = +4.235414134370e-09 +/- 1.9815e-09  (SNR=2.1)
    Outgassing_DT    = -5.455163828535e+01 +/- 9.6238e+00  (SNR=5.7)

Fixed-DT parameter names: ('x', 'y', 'z', 'vx', 'vy', 'vz', 'Outgassing_A1', 'Outgassing_A2', 'Outgassing_A3')
Fixed-DT nRMS: 0.6133
```

Starting from `DT=0.0`, the solver recovers an asymmetric pre-perihelion peak of `Outgassing_DT` = $-54.55 \pm 9.62$
days (SNR = 5.7), consistent within $1\sigma$ of the combined uncertainty with JPL SBDB #54
($\Delta T = -65.13 \pm 10.96$ days). The differences in `A1`, `A2`, and `A3` relative to JPL #54
($+4.86 \times 10^{-8}$, $+1.88 \times 10^{-8}$, and $+2.84 \times 10^{-9}\,\mathrm{au}\,\mathrm{day}^{-2}$) arise
from observation selection and weighting: JPL #54 retains a curated subset of 964 observations, while the fit above
uses 3,298 inliers from all 3,349 MPC observations.

Setting `estimated_params=()` keeps every non-gravitational parameter fixed at its constructor value.

!!! note
    Always check the formal uncertainty, SNR ($|\mathrm{value}| / \sigma$), `fit.history.covariance_valid`, and
    `fit.history.covariance_condition` before interpreting a fitted non-gravitational parameter as physical, and verify
    exact parameter names via `force_model.get_all_estimated_param_names()` before building a `GaussianPrior`.

## See Also

- [Dynamical Models](../concepts/dynamical-models.md#non-gravitational-terms): physical formulation of Marsden and
  Yarkovsky accelerations.
- [Force Models and Dynamic Systems](configure-force-models-and-dynamic-systems.md): assembling custom dynamical
  systems.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): comparing Yarkovsky, gravity-only, and
  optical-only solutions with `OrbitComparison`.
- [Priors and Differentiable Posteriors](use-priors-and-differentiable-posteriors.md): regularizing weakly constrained
  non-gravitational parameters with `GaussianPrior`.
- [Dynamics API](../api/dynamics.md) and [Orbit Determination API](../api/od.md): parameter-level reference details.
