# Optical Debiasing

Historical and modern optical astrometry can carry 2 distinct classes of systematic bias: catalog-level biases shared
by all observatories reduced with the same reference star catalog, and observatory-level biases such as unpropagated
stellar proper motions, atmospheric differential chromatic refraction (DCR), timing offsets, and piecewise-constant
instrumental offsets. DiffOrb models these 2 layers separately and combines them additively:

- `EgglDebiasPolicy` applies the catalog-level debiasing model of Eggl et al. (2020), using the archive dataset `debias2018`.
- `ObservatoryDebiasPolicy` applies DiffOrb's bundled observatory-level debiasing table with 4 terms: first-order
  vector spherical harmonic (VSH) terms with linear time variation, atmospheric differential chromatic refraction
  (DCR), timing offsets, and piecewise-constant offsets.
- `EgglDebiasPolicy() + ObservatoryDebiasPolicy()` returns a `CompositeDebiasPolicy` that sums both angular biases and
  timing offsets.

!!! note
    Catalog-level debiasing requires the external `debias2018` dataset (`python -m difforb.data install debias2018`),
    while `observatory_debias.json` is bundled with DiffOrb. Save the **2025 BC10** observation file locally as shown
    in [Loading and Filtering Observations](load-observations.md).

## 1. Compare catalog-level, observatory-level, and combined policies

Every debias policy exposes a `.bias(obs)` method returning a `DebiasResult` with 2 fields:

- `optical_bias`: coordinate-space angular bias `(dRA, dDec)` in radians (`observed - true`, subtracted from optical
  observations). Multiply `dRA` by $\cos\delta$ for sky-plane offsets.
- `optical_time_bias`: optional timing offset $\Delta t = t_{\mathrm{rep}} - t_{\mathrm{true}}$ between the reported
  timestamp and the true exposure midpoint in SI seconds, or `None` if no timing offset is active.

Debiasing applies strictly to optical observations. Radar observations are unaffected. Converting `optical_bias` from radians to
arcseconds makes the magnitudes easy to verify:

```python
import numpy as np

from difforb.astrometry import (
    EgglDebiasPolicy,
    ObservatoryDebiasPolicy,
    load_local_observations,
)

obs = load_local_observations("/path/to/2025_BC10.psv")

eggl = EgglDebiasPolicy()
observatory = ObservatoryDebiasPolicy()
combined = eggl + observatory

for label, policy in [
    ("Eggl (catalog)", eggl),
    ("Observatory", observatory),
    ("Eggl + Observatory", combined),
]:
    res = policy.bias(obs)
    arcsec = np.rad2deg(res.optical_bias) * 3600.0
    nz = np.where(np.any(np.abs(arcsec) > 0.0, axis=1))[0]
    t_nz = 0 if res.optical_time_bias is None else int(np.sum(np.abs(res.optical_time_bias) > 0.0))
    rms_ra = float(np.sqrt(np.mean(arcsec[nz, 0] ** 2))) if len(nz) else 0.0
    rms_dec = float(np.sqrt(np.mean(arcsec[nz, 1] ** 2))) if len(nz) else 0.0
    print(
        f"{label:20s}  nonzero_pos={len(nz):3d}/{obs.num_optical}  "
        f"rms=({rms_ra:.4f}\", {rms_dec:.4f}\")  nonzero_time={t_nz}"
    )
```

```text title="Output"
Eggl (catalog)        nonzero_pos= 53/799  rms=(0.0907", 0.0699")  nonzero_time=0
Observatory           nonzero_pos=531/799  rms=(0.0601", 0.0659")  nonzero_time=52
Eggl + Observatory    nonzero_pos=579/799  rms=(0.0643", 0.0649")  nonzero_time=52
```

On this modern 2025 dataset, most observations are already reduced with Gaia catalogs, which have zero Eggl
catalog correction by design. Only 53 pre-Gaia catalog observations receive an Eggl bias. In contrast,
`ObservatoryDebiasPolicy` adjusts 531 of the 799 optical observations in position and 52 observations with timing offsets
(observatories without entries in `observatory_debias.json` remain at zero). Composing the 2 policies corrects 579 observations
in total without double-counting either layer.

## 2. Inspect per-observation corrections alongside `indices`

To trace specific corrections back to the original ADES file, index them using `obs.optical.indices`. Below we
display the first 5 observations that receive nonzero corrections from both the catalog-level and observatory-level policies:

```python
arc_eggl = np.rad2deg(eggl.bias(obs).optical_bias) * 3600.0
arc_obs = np.rad2deg(observatory.bias(obs).optical_bias) * 3600.0

both = np.where(np.any(np.abs(arc_eggl) > 0, axis=1) & np.any(np.abs(arc_obs) > 0, axis=1))[0][:5]

for idx in both:
    print(
        f"  id={int(obs.optical.indices[idx]):3d}  "
        f"obs={obs.optical.rx_codes[idx]:3s}  "
        f"cat={obs.optical.catalog_codes[idx]:6s}  "
        f"band={obs.optical.band_codes[idx] or '-':2s}  "
        f"eggl=({arc_eggl[idx, 0]:+.4f}\", {arc_eggl[idx, 1]:+.4f}\")  "
        f"obs_deb=({arc_obs[idx, 0]:+.4f}\", {arc_obs[idx, 1]:+.4f}\")"
    )
```

```text title="Output"
  id=779  obs=718  cat=UCAC2   band=UNK  eggl=(-0.0541", -0.1237")  obs_deb=(-0.0445", +0.1165")
  id=780  obs=718  cat=UCAC2   band=UNK  eggl=(-0.0542", -0.1237")  obs_deb=(-0.0474", +0.1158")
  id=781  obs=718  cat=UCAC2   band=UNK  eggl=(-0.1258", -0.0905")  obs_deb=(-0.0501", +0.1152")
  id=782  obs=718  cat=UCAC2   band=UNK  eggl=(-0.1258", -0.0905")  obs_deb=(-0.0529", +0.1145")
  id=783  obs=718  cat=UCAC2   band=UNK  eggl=(-0.0360", -0.1352")  obs_deb=(-0.0567", +0.1134")
```

For these UCAC2 measurements from observatory 718, `EgglDebiasPolicy` removes the global UCAC2 zonal offset while
`ObservatoryDebiasPolicy` adds the observatory-specific correction for observatory 718.

## 3. Toggle individual observatory-level components

`ObservatoryDebiasPolicy` allows each of its 4 calibration components to be enabled or disabled independently for
ablation tests and sensitivity studies.

### `ObservatoryDebiasPolicy` parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `filepath` | `None` | Optional path to a custom JSON debiasing table. `None` loads the bundled `observatory_debias.json`. |
| `enable_vsh` *(keyword-only)* | `True` | Enable first-order vector spherical harmonic (VSH) terms with linear time variation (for each observatory-catalog group). |
| `enable_dcr` *(keyword-only)* | `True` | Enable atmospheric differential chromatic refraction (DCR) corrections (for each observatory-filter group). |
| `enable_time_bias` *(keyword-only)* | `True` | Enable timing offsets (`optical_time_bias` in seconds, applied within calibrated rate and shift bounds). |
| `enable_offsets` *(keyword-only)* | `True` | Enable piecewise-constant offsets over time (for each observatory-catalog group). |

For example, disabling DCR and subtracting the 2 bias arrays isolates the exact DCR contribution over the dataset:

```python
obs_no_dcr = ObservatoryDebiasPolicy(enable_dcr=False)
dcr_only = np.rad2deg(observatory.bias(obs).optical_bias - obs_no_dcr.bias(obs).optical_bias) * 3600.0
dcr_nz = np.where(np.any(np.abs(dcr_only) > 1e-9, axis=1))[0]

print(f"Observations affected by DCR term: {len(dcr_nz)} / {obs.num_optical} (max |dDec| = {np.max(np.abs(dcr_only[:, 1])):.4f} arcsec)")
```

```text title="Output"
Observations affected by DCR term: 289 / 799 (max |dDec| = 0.0836 arcsec)
```

Pass the chosen policy directly into `OrbitEstimator(..., debias_policy=EgglDebiasPolicy() + ObservatoryDebiasPolicy())`
to apply both position and timestamp corrections during differential correction.

## See Also

- [Weighting and Debiasing Models](../concepts/weighting-and-debiasing-models.md): mathematical formulation of both
  debiasing layers.
- [Observation Weighting](choose-and-override-observation-weights.md): configuring uncertainties alongside debiasing.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): passing
  `EgglDebiasPolicy() + ObservatoryDebiasPolicy()` into `OrbitEstimator`.
- [Debiasing API](../api/debiasing.md): complete signatures of `EgglDebiasPolicy`, `ObservatoryDebiasPolicy`, and
  `CompositeDebiasPolicy`.
