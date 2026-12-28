# Orbit Determination

This end-to-end validation fits the near-Earth asteroid **2025 BC10** using mixed optical and planetary radar
observation data. Starting from raw observations, we run automatic initial orbit determination and staged differential
correction with `OrbitEstimator`, inspect observatory-level residuals via `fit.residuals.group_by("observatory")`, reweight
observatory W74 with reported ADES uncertainties through `fit.refit(...)`, compare both solutions with
`OrbitComparison`, and validate the fitted state and 1-year optical predictions with JPL Horizons (`JPL#51`).

!!! note
    This workflow requires `de441.bsp`, `sb441-n16.bsp`, local EOP data, and `debias2018` (see
    [SPK Kernels and Major Bodies](../guides/load-spk-kernels-and-query-major-bodies.md),
    [Earth Orientation Data (EOP)](../guides/configure-earth-orientation-data.md), and
    [Optical Debiasing](../guides/inspect-optical-debias-corrections.md)), plus network access on the first run to
    download MPC and JPL observations (or a cached ADES `.psv` file). Section 6 also requires `astroquery` and `astropy`
    with network access.

## 1. Load SPK kernels and observation data

Asteroid **2025 BC10** was discovered by Pan-STARRS1 on 2025 January 28 and made a close Earth approach in early April
2025, during which Goldstone DSS-14 obtained radar delay and Doppler shift measurements. The validation dataset
contains 799 optical observations from the IAU MPC and 8 radar observations from the JPL Small-Body Radar Astrometry
database.

Register `de441.bsp` and `sb441-n16.bsp`, then load the observation data from a local cache (or download and cache it
automatically on the first run):

```python
from pathlib import Path

from difforb.astrometry import load_local_observations, load_online_observations
from difforb.spk import Ephemeris, set_default_ephemeris

planetary_kernel = Path("/path/to/de441.bsp")
asteroid_kernel = Path("/path/to/sb441-n16.bsp")
observation_cache = Path("cache/2025_BC10-online.psv")

ephemeris = Ephemeris([str(planetary_kernel), str(asteroid_kernel)])
set_default_ephemeris(ephemeris)

if observation_cache.exists():
    obs = load_local_observations(str(observation_cache))
else:
    obs = load_online_observations("2025 BC10", save_path=str(observation_cache))

print(f"Target:  {obs.name}")
print(f"Counts:  total={len(obs)}, optical={obs.num_optical}, radar={obs.num_radar}")
print(f"UT span: {obs.t_start.ut.iso_string} -> {obs.t_end.ut.iso_string}")
```

```text title="Output"
Target:  2025 BC10
Counts:  total=807, optical=799, radar=8
UT span: 2025-01-28 13:31:33.500 -> 2025-04-06 06:39:50.960
```

Online archives evolve over time as observatories submit new observations or re-reduce older nights. Saving a local
`.psv` file guarantees reproducible observations and stable `indices`.

## 2. Configure the dynamical model and `OrbitEstimator`

Use the extended dynamical system (`DynamicSystem.from_extended_system(ephemeris)`) integrated with 15th-order
`GaussRadauIntegrator` (`GR15`, `tol=1e-12`). For the baseline fit, wrap `VFCC17WeightPolicy` inside
`InteractiveWeightPolicy` (registering `ADESWeightPolicy` as an additional policy for later reweighting), apply
`EgglDebiasPolicy`, and configure `CarpinoOutlierPolicy` with stricter optical thresholds (`chi2_reject_2d=3.5`,
`chi2_recover_2d=2.5`):

```python
from difforb.astrometry import (
    ADESWeightPolicy,
    EgglDebiasPolicy,
    InteractiveWeightPolicy,
    VFCC17WeightPolicy,
)
from difforb.body import EphemerisBody
from difforb.dynamics import DynamicSystem
from difforb.integrator import GaussRadauIntegrator
from difforb.od import CarpinoOutlierPolicy, LevenbergMarquardt, OrbitEstimator

force_model = DynamicSystem.from_extended_system(ephemeris).build_force_model()
integrator = GaussRadauIntegrator(max_steps=4096)

vfcc = VFCC17WeightPolicy()
ades = ADESWeightPolicy()
baseline_weights = InteractiveWeightPolicy(
    default_policy=vfcc,
    additional_policies=[ades],
)

estimator = OrbitEstimator(
    force_model=force_model,
    integrator=integrator,
    weight_policy=baseline_weights,
    debias_policy=EgglDebiasPolicy(),
    outlier_policy=CarpinoOutlierPolicy(
        chi2_reject_2d=3.5,
        chi2_recover_2d=2.5,
        max_iters=10,
    ),
    sun=EphemerisBody("sun", eph=ephemeris),
    earth=EphemerisBody("earth", eph=ephemeris),
)
```

Since `CarpinoOutlierPolicy` and `OrbitEstimator` are immutable, the same estimator can safely serve as the baseline
for multiple alternative fits (see
[Differential Correction](../guides/run-differential-correction-from-an-initial-orbit.md)
and [Outlier Rejection](../guides/configure-outlier-rejection-for-orbit-determination.md)).

## 3. Run the automatic baseline fit and inspect observatory residuals

Calling `estimator.fit(obs, ...)` without an explicit `initial_orbit` runs optical Double-r initial orbit determination
over a 1-day window followed by staged Levenberg-Marquardt differential correction and iterative Carpino outlier
rejection (see [Differential Correction](../guides/run-differential-correction-from-an-initial-orbit.md#3-run-automatic-iod-and-staged-arc-expansion)). Inspect the
overall fit statistics and the observatory-level summary for observatory W74:

```python
method = LevenbergMarquardt(max_iters=20, solver_jit=False)
baseline_fit = estimator.fit(
    obs,
    method=method,
    iod_arc_days=1.0,
    iod_max_candidates=10,
    iod_initial_rho=(1.0, 1.0),
)

obs_stats = baseline_fit.residuals.group_by("observatory")
w74_baseline = obs_stats[obs_stats["observatory"] == "W74"]

cols = [
    "observatory",
    "obs_type",
    "num_observations",
    "num_inliers",
    "rms_ra_arcsec",
    "rms_dec_arcsec",
    "normalized_rms",
]

print(f"Baseline nRMS: {baseline_fit.normalized_rms:.6f}")
print(f"Optical inliers: {len(baseline_fit.residuals.select(kind='optical').inliers)}/{baseline_fit.residuals.num_optical}")
print(f"Radar inliers:   {len(baseline_fit.residuals.select(kind='radar').inliers)}/{baseline_fit.residuals.num_radar}")
print(w74_baseline[cols].to_string(index=False))
```

```text title="Output"
Baseline nRMS: 0.265583
Optical inliers: 791/799
Radar inliers:   8/8
observatory obs_type  num_observations  num_inliers  rms_ra_arcsec  rms_dec_arcsec  normalized_rms
        W74  optical                22           22       0.051443         0.09444        0.070696
```

In this baseline fit, 791 of 799 optical observations and all 8 radar observations are retained as inliers, with an
overall normalized residual RMS of 0.265583. For observatory W74, all 22 optical observations have sub-0.1 arcsec RMS
(0.051 arcsec in RA and 0.094 arcsec in Dec) and a normalized RMS of 0.071. This small normalized RMS indicates that
the default `VFCC17` uncertainty assigned to observatory W74 is overly conservative for these high-precision exposures.

## 4. Reweight observatory W74 with ADES uncertainties and compare fits

Since the ADES observations for observatory W74 include formal astrometric uncertainties, select the W74 `indices`
with `obs.select(...).indices`, switch those observations to `ADESWeightPolicy`, compute a new fit via
`baseline_fit.refit(...)`, and compare both solutions side by side with `OrbitComparison` (see
[Observation Weighting](../guides/choose-and-override-observation-weights.md) and
[Refitting and Solution Comparison](../guides/refit-and-compare-orbit-solutions.md)):

```python
from difforb.od import OrbitComparison

w74_indices = obs.select(kind="optical", observatory="W74").indices

final_weights = InteractiveWeightPolicy(
    default_policy=vfcc,
    additional_policies=[ades],
)
final_weights.select_scheme(w74_indices, ades)

final_fit = baseline_fit.refit(weight_policy=final_weights, method=method)

w74_final = final_fit.residuals.group_by("observatory")
w74_final = w74_final[w74_final["observatory"] == "W74"]

print(f"W74 overrides: {len(w74_indices)} optical observations")
print(f"Final nRMS:    {final_fit.normalized_rms:.6f}")
print(f"Optical inliers: {len(final_fit.residuals.select(kind='optical').inliers)}/{final_fit.residuals.num_optical}")
print(f"Radar inliers:   {len(final_fit.residuals.select(kind='radar').inliers)}/{final_fit.residuals.num_radar}")
print(w74_final[cols].to_string(index=False))

comparison = OrbitComparison({"baseline_vfcc17": baseline_fit, "w74_ades": final_fit})
print()
print(comparison.report())
```

```text title="Output"
W74 overrides: 22 optical observations
Final nRMS:    0.284946
Optical inliers: 783/799
Radar inliers:   8/8
observatory obs_type  num_observations  num_inliers  rms_ra_arcsec  rms_dec_arcsec  normalized_rms
        W74  optical                22           14       0.029229        0.033394        0.711606

OrbitComparison (reference='baseline_vfcc17', epoch_tdb_jd=2460762.500000)
          label  converged  num_observations  num_inliers  num_force_inliers  num_force_outliers  num_auto_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  delta_r_km  delta_v_mm_s
baseline_vfcc17       True               807          799                  0                   0                  8            0        0.265583            0.393295      0.475076        0.325708    0.000000      0.000000
       w74_ades       True               807          791                  0                   0                 16            0        0.284946            0.398060      0.485021        0.322026    3.292932      5.492316
```

Under the smaller reported ADES uncertainties on observatory W74, the Carpino criterion rejects 8 noisier W74
exposures. The remaining 14 W74 inliers reach 0.029 arcsec RMS in RA and 0.033 arcsec in Dec, with a well-calibrated
normalized RMS of 0.712, while all 8 Goldstone radar observations remain inliers. The epoch state shifts by 3.29 km in
position and 5.49 $\mathrm{mm}\,\mathrm{s}^{-1}$ in velocity.

## 5. Inspect the final state and formal covariance

`final_fit` stores the converged `BCRS` state at TDB JD 2460762.5, together with its formal covariance
(`final_fit.covariance`) and posterior-scaled covariance (`final_fit.covariance_posterior`):

```python
orbit = final_fit.bcrs_state

print(final_fit.report())
print(f"Epoch (TDB JD): {float(orbit.tdb.jd):.9f}")
print("Pos (au):  ", [f"{float(v): .15E}" for v in orbit.pos])
print("Vel (au/d):", [f"{float(v): .15E}" for v in orbit.vel])
```

```text title="Output"
OrbitFit (2025 BC10)
  Status:         CONVERGED (correction_converged, 6 LM steps, 3 outlier iters)
  Epoch (TDB JD): 2460762.500000  |  Representation: BCRS
  Observations:   791/807 inliers (0 force_inliers, 0 force_outliers, 16 auto_outliers)
  Normalized RMS: 0.2849
  Optical RMS:    0.398" (RA*cosd=0.481", Dec=0.293")
  Radar RMS:      delay=0.485 us, Doppler=0.322 Hz
  Parameters (value +/- 1-sigma):
    x                = -1.108504390866e+00 +/- 1.5025e-08
    y                = -1.355488148425e-01 +/- 8.0416e-09
    z                = -3.950206088114e-02 +/- 1.0528e-08
    vx               = +1.471064089369e-02 +/- 2.0804e-09
    vy               = -1.150860840295e-02 +/- 8.3604e-10
    vz               = -6.603141629513e-03 +/- 1.0272e-09
Epoch (TDB JD): 2460762.500000000
Pos (au):   ['-1.108504390866239E+00', '-1.355488148424992E-01', '-3.950206088114227E-02']
Vel (au/d): [' 1.471064089369209E-02', '-1.150860840295496E-02', '-6.603141629513073E-03']
```

The fitted position uncertainties are $1.50 \times 10^{-8}$ au in $x$ (about 2.25 km), $8.04 \times 10^{-9}$ au in $y$
(about 1.20 km), and $1.05 \times 10^{-8}$ au in $z$ (about 1.57 km), constrained by the 8 Goldstone radar
observations. The residual plot below shows retained optical observations as filled markers and rejected optical
observations as open orange circles.

![Normalized residuals for the final 2025 BC10 solution](../assets/2025bc10-orbit-determination-residuals.png)

## 6. Validate the fitted state and 1-year predictions with JPL Horizons

As an external validation check, compare `final_fit.bcrs_state` with the JPL Horizons `JPL#51` state at the same TDB
epoch (fresh Horizons queries can differ if JPL updates the orbit solution):

```python
import numpy as np
from astroquery.jplhorizons import Horizons

AU_KM = 149_597_870.700
DAY_S = 86_400.0

orbit = final_fit.bcrs_state
epoch_tdb_jd = float(orbit.tdb.jd)

horizons_vectors = Horizons(
    id="2025 BC10",
    id_type="smallbody",
    location="@0",
    epochs=epoch_tdb_jd,
).vectors(
    refplane="frame",
    aberrations="geometric",
    cache=True,
)

row = horizons_vectors[0]
jpl_state = np.array(
    [row["x"], row["y"], row["z"], row["vx"], row["vy"], row["vz"]],
    dtype=float,
)
difforb_state = np.concatenate([
    np.asarray(orbit.pos, dtype=float),
    np.asarray(orbit.vel, dtype=float),
])
delta = difforb_state - jpl_state

print(f"|dR| = {np.linalg.norm(delta[:3]) * AU_KM:.3f} km")
print(f"|dV| = {np.linalg.norm(delta[3:]) * AU_KM / DAY_S * 1.0e6:.3f} mm / s")
```

```text title="Reference output"
|dR| = 0.273 km
|dV| = 1.008 mm / s
```

The fitted BCRS state agrees with `JPL#51` to 0.273 km in position and 1.008 $\mathrm{mm}\,\mathrm{s}^{-1}$ in
velocity, well inside the formal $1\sigma$ position uncertainty.

To test predictive accuracy, propagate `final_fit` forward for 1 year with `final_fit.ephemeris_generator(...)` and compare daily
optical astrometric positions at Xinglong Observatory (`327`) with JPL Horizons starting on 2025 March 28 UTC:

```python
import astropy.units as u
import jax.numpy as jnp
from astropy.coordinates import SkyCoord

from difforb.body import Site
from difforb.core import Time

observer_code = "327"
offsets_days = np.arange(0.0, 365.0 + 0.5, 1.0, dtype=float)
times = Time.from_utc_date(2025, 3, 28) + jnp.asarray(offsets_days)

gen = final_fit.ephemeris_generator(
    t_start=Time.from_utc_date(2025, 3, 25),
    t_end=Time.from_utc_date(2026, 4, 15),
)
difforb_table = gen.optical_table(times, Site.from_code(observer_code))
difforb_ra = np.asarray(difforb_table.astrometric_ra, dtype=float)
difforb_dec = np.asarray(difforb_table.astrometric_dec, dtype=float)

horizons_ephem = Horizons(
    id="2025 BC10",
    id_type="smallbody",
    location=observer_code,
    epochs={
        "start": "2025-Mar-28",
        "stop": "2026-Mar-28",
        "step": "1d",
    },
).ephemerides(
    refsystem="ICRF",
    refraction=False,
    extra_precision=True,
    quantities="1",
    cache=True,
)

horizons_ra = np.asarray(horizons_ephem["RA"], dtype=float)
horizons_dec = np.asarray(horizons_ephem["DEC"], dtype=float)

difforb_coord = SkyCoord(ra=difforb_ra * u.deg, dec=difforb_dec * u.deg, frame="icrs")
horizons_coord = SkyCoord(ra=horizons_ra * u.deg, dec=horizons_dec * u.deg, frame="icrs")
separation_arcsec = difforb_coord.separation(horizons_coord).to_value(u.arcsec)

print(f"Median separation (arcsec): {np.median(separation_arcsec):.4f}")
print(f"P95 separation (arcsec):    {np.percentile(separation_arcsec, 95.0):.4f}")
print(f"Max separation (arcsec):    {np.max(separation_arcsec):.4f}")
```

```text title="Reference output"
Median separation (arcsec): 0.0105
P95 separation (arcsec):    0.0167
Max separation (arcsec):    0.0452
```

Over the 1-year prediction span, the median angular separation from `JPL#51` is 0.0105 arcsec (10.5 mas), with 95
percent of daily epochs below 0.0167 arcsec. The 0.0452 arcsec peak occurs near the early April 2025 Earth close
approach, where a sub-kilometer state difference projects to a larger topocentric angle.

![One-year astrometric comparison for 2025 BC10](../assets/2025bc10-one-year-astrometry-comparison.png)

## Summary of Outputs

`final_fit` (`OrbitFit`) carries every result needed for downstream analysis:

- `final_fit.bcrs_state` holds the fitted `BCRS` state, and `final_fit.orbit` holds the state in
  `final_fit.estimator.orbit_representation`.
- `final_fit.covariance` and `final_fit.covariance_posterior` hold the formal and posterior-scaled covariance matrices.
- `final_fit.normalized_rms` gives the final normalized residual RMS over inlier observations.
- `final_fit.residuals.group_by("observatory")` provides observatory-level residual summaries, and
  `final_fit.residuals.to_dataframe()` provides per-observation residuals, status flags, and Carpino $\chi^2$ statistics.
- `final_fit.ephemeris_generator(...)` builds an `EphemerisGenerator` directly from the fitted state and force model.
- `final_fit.prior()` and `final_fit.posterior()` support sequential updates and nonlinear posterior sampling.

External state and ephemeris comparisons with `JPL#51` supplement internal residual review, outlier inspection,
covariance checks, and observatory-level diagnostics rather than replacing them.

## See Also

- [Initial Orbit Determination](../concepts/initial-orbit-determination.md),
  [Differential Correction](../concepts/differential-correction.md),
  [Weighting and Debiasing Models](../concepts/weighting-and-debiasing-models.md), and
  [Outlier Rejection](../concepts/outlier-rejection.md): underlying statistical and estimation models.
