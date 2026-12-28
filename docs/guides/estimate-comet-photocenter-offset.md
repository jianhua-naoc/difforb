# Comet Photocenter Offset

For active comets, sublimation on the sunlit hemisphere produces an asymmetric inner coma that displaces the observed
optical center of light sunward from the gravitational center of mass of the nucleus. DiffOrb models this effect in the
optical measurement layer through `PhotocenterCorrection`, which estimates a scalar parameter `S0` jointly with the
orbit while keeping the dynamical trajectory centered on the nucleus. (For dynamical cometary accelerations `A1`, `A2`,
`A3`, and `DT`, see [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md).)

The walkthrough below demonstrates `PhotocenterCorrection` on **1P/Halley** over the exact observing arc of JPL SBDB
solution #75 (1835 August 21 to 1994 January 11, 8,429 public MPC optical observations spanning 3 apparitions). The fit
jointly estimates the orbital state, the Marsden outgassing parameters `A1` and `A2`, and the photocenter offset `S0`.

!!! note
    Install the default data files (`python -m difforb.data install all`), keep `de441.bsp` and `sb441-n16.bsp`
    available locally (covering 1835 to 1994), and download the **1P/Halley** observation data via
    `load_online_observations("1P", save_path="/path/to/1P_Halley.psv")` (see
    [Loading and Filtering Observations](load-observations.md)).

## 1. Configure `PhotocenterCorrection`

`PhotocenterCorrection` implements the inverse-square sunward offset model:[^yeomans-1994][^farnocchia-2021]

\[
\Delta \mathbf{r}_{\mathrm{pc}} = -S_0 \left(\frac{1\,\mathrm{au}}{r_h}\right)^2 \hat{\mathbf{r}}
\]

Here $S_0$ is in km at 1 au, $r_h$ is the heliocentric distance in au, and $\hat{\mathbf{r}}$ is the antisolar unit
vector pointing from the Sun to the comet. A positive $S_0$ shifts the modeled optical photocenter toward the Sun
(sunward) along the comet-Sun line, matching the sign convention of `S0` reported in the JPL Small-Body Database
(SBDB).[^jpl-sbdb-s0]

### `PhotocenterCorrection` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `s0` | `0.0` | Initial (or fixed) sunward photocenter offset parameter $S_0$ in km at 1 au. |
| `estimate` *(keyword-only)* | `False` | `True` fits `"S0"` during differential correction. `False` applies `s0` as a fixed correction. |

Pass `estimate=True` explicitly to fit `S0` as a free parameter, since `estimate` defaults to `False`:

```python
from difforb.astrometry import PhotocenterCorrection

photocenter = PhotocenterCorrection(estimate=True)

print("Estimated parameter names:", photocenter.get_all_estimated_param_names())
print("Initial parameter values: ", photocenter.get_all_estimated_params().tolist())
```

```text title="Output"
Estimated parameter names: ['S0']
Initial parameter values:  [0.0]
```

## 2. Fit 1P/Halley with outgassing and `S0`

Pass `photocenter` to `OrbitEstimator(..., photocenter=photocenter)` or replace it on an existing estimator with
`estimator.replace(photocenter=photocenter)`.

Here we build the extended dynamical system with Marsden water-ice outgassing (`Outgassing_A1` and `Outgassing_A2`). We
restrict the MPC dataset to the JPL #75 date span with `.select(before="1994-01-12")`, giving 8,429 observations from
1835 August 21 to 1994 January 11. We then pair `CometWeightPolicy()` with catalog-level and observatory-level optical
debiasing (`EgglDebiasPolicy() + ObservatoryDebiasPolicy()`) and start from the BCRS state of **1P/Halley** at
JD 2439875.5 (1968 January 20 TDB, the reference epoch of JPL SBDB solution #75):

```python
from difforb.astrometry import (
    CometWeightPolicy,
    EgglDebiasPolicy,
    ObservatoryDebiasPolicy,
    PhotocenterCorrection,
    load_local_observations,
)
from difforb.core import BCRS, State, Time
from difforb.dynamics import CometOutgassingEffect, DynamicSystem
from difforb.od import OrbitEstimator
from difforb.spk import set_default_ephemeris

set_default_ephemeris([
    "/path/to/de441.bsp",
    "/path/to/sb441-n16.bsp",
])

obs = load_local_observations("/path/to/1P_Halley.psv").select(before="1994-01-12")

system = DynamicSystem.from_extended_system()
system.add_non_grav_force(CometOutgassingEffect(estimated_params=("A1", "A2")))
force_model = system.build_force_model()

# Reference BCRS state at JD 2439875.5 (1968-01-20.0 TDB)
initial_orbit = State(
    tdb=Time.from_tdb_jd(2439875.5, 0.0).tdb(),
    pos=[-13.30682771239285, 25.41064868967312, 2.636714138439689],
    vel=[0.001423111492209257, -0.001418202533908274, 4.306015671483014e-05],
    frame=BCRS,
)

estimator = OrbitEstimator(
    force_model=force_model,
    weight_policy=CometWeightPolicy(),
    debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy(),
    photocenter=PhotocenterCorrection(estimate=True),
)

fit_s0 = estimator.fit(obs, initial_orbit=initial_orbit)

print(fit_s0.report())
print()
print(f"Fitted S0: {fit_s0.parameters['S0']:+.2f} +/- {fit_s0.uncertainties['S0']:.2f} km")
```

```text title="Output"
OrbitFit (P/1835 P1)
  Status:         CONVERGED (correction_converged, 16 LM steps, 8 outlier iters)
  Epoch (TDB JD): 2439875.500000  |  Representation: BCRS
  Observations:   8301/8429 inliers (0 force_inliers, 0 force_outliers, 128 auto_outliers)
  Normalized RMS: 0.5558
  Optical RMS:    1.847" (RA*cosd=2.027", Dec=1.648")
  Parameters (value +/- 1-sigma):
    x                = -1.330684819375e+01 +/- 5.1755e-06
    y                = +2.541063727756e+01 +/- 3.0749e-06
    z                = +2.636714719721e+00 +/- 7.9722e-06
    vx               = +1.423112934039e-03 +/- 3.5401e-10
    vy               = -1.418201241122e-03 +/- 3.2113e-10
    vz               = +4.306024499773e-05 +/- 5.8646e-10
    Outgassing_A1    = +2.273618782557e-10 +/- 5.8163e-11  (SNR=3.9)
    Outgassing_A2    = +1.554498923445e-10 +/- 6.8471e-15  (SNR=22702.9)
    S0               = +7.266898407059e+02 +/- 3.6773e+01  (SNR=19.8)

Fitted S0: +726.69 +/- 36.77 km
```

The joint 9-parameter fit converges over 8,301 optical inliers and detects a sunward photocenter offset of
$+726.69 \pm 36.77$ km (SNR = 19.8). The transverse outgassing acceleration `Outgassing_A2`
($+1.55450 \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$) matches the published JPL SBDB #75 value
($+1.55472 \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$) to within 0.02%.

## 3. Compare solutions with and without `S0`

To isolate the impact of modeling the photocenter offset on residuals, the orbital state, and `Outgassing_A1`, run a
second fit with `photocenter=None` via `estimator.replace(...)` and compare the residual RMS, `Outgassing_A1`, and
1968 epoch position directly:

```python
import numpy as np
from difforb.core.constants import AU_KM

fit_no_s0 = estimator.replace(
    force_model=fit_s0.force_model,
    photocenter=None,
).fit(obs, initial_orbit=fit_s0.orbit)

m_s0 = fit_s0.residuals.summary_metrics()
m_no = fit_no_s0.residuals.summary_metrics()
delta_r_km = float(
    np.linalg.norm((np.asarray(fit_no_s0.bcrs_state.pos) - np.asarray(fit_s0.bcrs_state.pos)) * float(AU_KM))
)

print(
    f"With S0    -> inliers={m_s0['num_inliers']}/{len(obs)}, nRMS={fit_s0.normalized_rms:.4f}, "
    f"optRMS={m_s0['optical_rms_arcsec']:.3f} arcsec, "
    f"A1={fit_s0.parameters['Outgassing_A1']:+.3e} +/- {fit_s0.uncertainties['Outgassing_A1']:.2e} au/d^2, "
    f"S0={fit_s0.parameters['S0']:+.2f} +/- {fit_s0.uncertainties['S0']:.2f} km"
)
print(
    f"Without S0 -> inliers={m_no['num_inliers']}/{len(obs)}, nRMS={fit_no_s0.normalized_rms:.4f}, "
    f"optRMS={m_no['optical_rms_arcsec']:.3f} arcsec, "
    f"A1={fit_no_s0.parameters['Outgassing_A1']:+.3e} +/- {fit_no_s0.uncertainties['Outgassing_A1']:.2e} au/d^2"
)
print(f"Epoch position shift (without S0 vs with S0): {delta_r_km:.1f} km")
```

```text title="Output"
With S0    -> inliers=8301/8429, nRMS=0.5558, optRMS=1.847 arcsec, A1=+2.274e-10 +/- 5.82e-11 au/d^2, S0=+726.69 +/- 36.77 km
Without S0 -> inliers=8303/8429, nRMS=0.5748, optRMS=1.886 arcsec, A1=+5.275e-10 +/- 5.52e-11 au/d^2
Epoch position shift (without S0 vs with S0): 4062.7 km
```

Three practical observations follow from this comparison:

- **Residual reduction and `A1` coupling:** Including `S0` lowers the normalized RMS from 0.5748 to 0.5558 and the
  optical RMS from 1.886 arcsec to 1.847 arcsec, while shifting the 1968 epoch state by 4,063 km. Omitting `S0` raises
  `Outgassing_A1` from $+2.274 \times 10^{-10}$ to $+5.275 \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$, since
  the radial non-gravitational parameter absorbs part of the unmodeled sunward astrometric bias.
- **Comparison with JPL SBDB #75:** Over the same 1835 August 21 to 1994 January 11 arc, JPL SBDB #75 reports
  $S_0 = +577.9 \pm 27.3$ km and $A_1 = (+4.89 \pm 0.40) \times 10^{-10}\,\mathrm{au}\,\mathrm{day}^{-2}$. Both
  solutions recover the same positive sunward offset direction and order of magnitude. A primary reason for the
  remaining difference is the observation dataset itself. JPL #75 uses 8,518 observations over this arc. In contrast,
  8,429 observations are publicly available from the MPC over the same span. Differences in observation weighting and
  outlier rejection also contribute to the shift in $S_0$ and $A_1$.
- **Automatic handling of zero-aperture astrometry:** The measurement model applies `S0` only to optical observations
  and automatically skips observations carrying the MPC/ADES note code `e`, which denotes zero-aperture extrapolated
  astrometry.

## See Also

- [Photocenter Correction](../concepts/photocenter-correction.md): geometric model behind `S0`.
- [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md): configuring
  `CometOutgassingEffect` and other non-gravitational terms.
- [Inspecting Fit Results](inspect-differential-correction-results.md) and
  [Observatory and Tracklet Residuals](analyze-residuals-by-observatory-and-tracklet.md): checking covariance diagnostics
  and optical residuals.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): comparing fits with `OrbitComparison`.

## References

[^yeomans-1994]: Yeomans, D. K. (1994). *A review of comets and nongravitational forces*. In A. Milani, M. di Martino,
& A. Cellino (eds.), *Asteroids, Comets, Meteors 1993*, IAU Symposium, Vol. 160, 241-254.
<https://doi.org/10.1017/S007418090004657X>
[^farnocchia-2021]: Farnocchia, D., Bellerose, J., Bhaskaran, S., Micheli, M., & Weryk, R. (2021). *High-fidelity comet
67P ephemeris and predictions based on Rosetta data*. Icarus, 358, 114276.
<https://doi.org/10.1016/j.icarus.2020.114276>
[^jpl-sbdb-s0]: NASA/JPL Solar System Dynamics. *SBDB API* (`model_pars`) and *SBDB Query API* (`S0`, `S0_sigma`).
<https://ssd-api.jpl.nasa.gov/doc/sbdb.html> and <https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html>
