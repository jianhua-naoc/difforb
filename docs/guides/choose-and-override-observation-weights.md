# Observation Weighting

Weighted least-squares orbit determination relies on realistic uncertainties for every optical and radar observation.
DiffOrb separates weight assignment from the solver through composable `WeightPolicy` classes (`VFCC17WeightPolicy`,
`ADESWeightPolicy`, `CometWeightPolicy`, and `InteractiveWeightPolicy`), demonstrated below on the **2025 BC10**
observation data.

!!! note
    The examples below reuse the loaded **2025 BC10** `ObservationData` (`obs`) from
    [Loading and Filtering Observations](load-observations.md).

## Built-In Weighting Policies

| Policy | Main use |
| --- | --- |
| `VFCC17WeightPolicy` | Default Vereš et al. (2017) statistical weighting for asteroid optical astrometry with $\sqrt{N/4}$ same-night deweighting. Radar observations use reported uncertainties. |
| `ADESWeightPolicy` | Uses formal uncertainties and RA/Dec correlations reported directly in the ADES file (`NaN` for optical observations without reported errors). |
| `CometWeightPolicy` | General rule table with a 1.0 arcsec optical default and $\sqrt{N/4}$ same-night deweighting suited to comet astrometry. |
| `UnitWeightPolicy` | Abstract base class for single-source deterministic weighting policies (inherited by `VFCC17WeightPolicy`, `ADESWeightPolicy`, and `CometWeightPolicy`, and used for custom policies). |
| `InteractiveWeightPolicy` | Wraps a default policy and adds per-observation manual uncertainties or alternate policy overrides keyed by `indices`. |

## 1. Inspect `WeightResult` and compare built-in policies

Calling `.weights(obs)` on any policy returns a `WeightResult` storing optical uncertainties in radians (shape
`(N_optical, 2)`), radar uncertainties in native units ($\mu\mathrm{s}$ or Hz, shape `(N_radar,)`), optional correlations,
timing uncertainties, and per-observation source labels:

```python
import numpy as np

from difforb.astrometry import (
    ADESWeightPolicy,
    CometWeightPolicy,
    VFCC17WeightPolicy,
)

vfcc = VFCC17WeightPolicy().weights(obs)
ades = ADESWeightPolicy().weights(obs)
comet = CometWeightPolicy().weights(obs)

print(f"Optical uncertainties shape: {vfcc.optical_uncertainties.shape}, radar shape: {vfcc.radar_uncertainties.shape}")
print("Sample optical sources:", vfcc.optical_sources[:3].tolist(), "| radar sources:", vfcc.radar_sources[:3].tolist())

for idx in [7, 8, 9]:
    print(
        f"  id={idx:2d}  "
        f"VFCC17={float(np.rad2deg(vfcc.optical_uncertainties[idx, 0]) * 3600.0):.3f}\"  "
        f"ADES={float(np.rad2deg(ades.optical_uncertainties[idx, 0]) * 3600.0):.3f}\"  "
        f"Comet={float(np.rad2deg(comet.optical_uncertainties[idx, 0]) * 3600.0):.3f}\""
    )
```

```text title="Output"
Optical uncertainties shape: (799, 2), radar shape: (8,)
Sample optical sources: ['VFCC17', 'VFCC17', 'VFCC17'] | radar sources: ['ADES', 'ADES', 'ADES']
  id= 7  VFCC17=0.500"  ADES=0.384"  Comet=1.000"
  id= 8  VFCC17=0.500"  ADES=0.765"  Comet=1.000"
  id= 9  VFCC17=0.500"  ADES=0.382"  Comet=1.000"
```

In the output above, `VFCC17WeightPolicy` assigns statistical weights (`'VFCC17'`) to optical observations while passing through
the reported radar uncertainties (`'ADES'`). For observations 7 through 9, the reported ADES uncertainties vary from exposure to
exposure (0.382 to 0.765 arcsec), while `VFCC17WeightPolicy` assigns 0.500 arcsec and `CometWeightPolicy` assigns
1.000 arcsec.

## 2. Apply targeted overrides with `InteractiveWeightPolicy`

If you want one baseline policy for the dataset together with selective adjustments for specific nights or
observatories, wrap the baseline policy in `InteractiveWeightPolicy`.

### `InteractiveWeightPolicy` constructor and methods

| Member | Role |
| --- | --- |
| `InteractiveWeightPolicy(default_policy, additional_policies=None)` | Register the default policy and any extra policies available to `select_scheme(...)`. |
| `set_manual_optical(indices, ra_unc, dec_unc, correlation=0.0)` | Override optical $1\sigma$ uncertainties (in radians) and optional RA/Dec correlation for the given `indices`. |
| `set_manual_radar(indices, unc)` | Override radar $1\sigma$ uncertainty (in native $\mu\mathrm{s}$ or Hz) for the given `indices`. |
| `select_scheme(indices, policy)` | Switch selected observations to one of the registered policy instances. |
| `get_all_policy_results(obs)` | Evaluate every registered policy on `obs` and return a `{policy: WeightResult}` mapping for side-by-side inspection. |
| `restore_default_policy(indices=None)` | Clear overrides for selected observations (or for all observations if omitted). |

Below we register `VFCC17WeightPolicy` as the default and `ADESWeightPolicy` as an additional policy, set an explicit
manual uncertainty on observation 10, and switch all observatory W74 observations from 2025 March 3 to reported ADES uncertainties
using `obs.select(...).indices`:

```python
from difforb.astrometry import InteractiveWeightPolicy

vfcc_policy = VFCC17WeightPolicy()
ades_policy = ADESWeightPolicy()
interactive = InteractiveWeightPolicy(
    default_policy=vfcc_policy,
    additional_policies=[ades_policy],
)

# 1. Manual uncertainty on one optical observation (in radians)
interactive.set_manual_optical(
    [10],
    ra_unc=np.deg2rad(1.0 / 3600.0),
    dec_unc=np.deg2rad(1.5 / 3600.0),
)
r_man = interactive.weights(obs)
for idx in [9, 10]:
    print(
        f"  id={idx:2d}  source={r_man.optical_sources[idx]:6s}  "
        f"sigma=({float(np.rad2deg(r_man.optical_uncertainties[idx, 0]) * 3600.0):.3f}\", "
        f"{float(np.rad2deg(r_man.optical_uncertainties[idx, 1]) * 3600.0):.3f}\")"
    )

# 2. Switch one observatory's night to reported ADES uncertainties
w74_ids = obs.select(observatory="W74", date="2025-03-03").indices
print("\nW74 on 2025-03-03 indices:", w74_ids.tolist())
interactive.select_scheme(w74_ids, ades_policy)
r_sel = interactive.weights(obs)
for idx in w74_ids:
    pos = int(np.flatnonzero(obs.optical.indices == idx)[0])
    print(
        f"  id={int(idx):2d}  source={r_sel.optical_sources[pos]:6s}  "
        f"sigma=({float(np.rad2deg(r_sel.optical_uncertainties[pos, 0]) * 3600.0):.3f}\", "
        f"{float(np.rad2deg(r_sel.optical_uncertainties[pos, 1]) * 3600.0):.3f}\")"
    )
```

```text title="Output"
  id= 9  source=VFCC17  sigma=(0.500", 0.500")
  id=10  source=MANUAL  sigma=(1.000", 1.500")

W74 on 2025-03-03 indices: [47, 48, 49, 50, 51]
  id=47  source=ADES    sigma=(0.037", 0.042")
  id=48  source=ADES    sigma=(0.038", 0.046")
  id=49  source=ADES    sigma=(0.035", 0.046")
  id=50  source=ADES    sigma=(0.034", 0.046")
  id=51  source=ADES    sigma=(0.036", 0.041")
```

In the output above, observation 10 switches from `VFCC17` (0.500 arcsec) to `MANUAL` (1.000 and 1.500 arcsec), while observation 9
remains on `VFCC17`. For observatory W74 on 2025 March 3, the 5 selected observations (`indices` 47 through 51) switch to
`ADES`, with reported $1\sigma$ uncertainties between 0.034 and 0.046 arcsec.

!!! warning
    `select_scheme(...)` checks object identity in `available_policies` (`default_policy` and `additional_policies`).
    Therefore, reuse the exact policy instance passed to `InteractiveWeightPolicy(...)`. `set_manual_optical(...)`
    expects uncertainties in radians, and all override methods expect stable `indices` rather than positional table
    indices.

## 3. Restore default weights

To revert selected overrides back to `default_policy`, call `restore_default_policy(indices)` (or call
`restore_default_policy()` with no argument to clear every override):

```python
interactive.restore_default_policy([10])
r_rest = interactive.weights(obs)
print(
    f"After restore([10]): id=10  source={r_rest.optical_sources[10]}  "
    f"sigma=({float(np.rad2deg(r_rest.optical_uncertainties[10, 0]) * 3600.0):.3f}\", "
    f"{float(np.rad2deg(r_rest.optical_uncertainties[10, 1]) * 3600.0):.3f}\")"
)
```

```text title="Output"
After restore([10]): id=10  source=VFCC17  sigma=(0.500", 0.500")
```

Observation 10 returns to `VFCC17` with 0.500 arcsec uncertainties in both coordinates. The observatory W74 overrides from
Section 2 remain active until cleared.

## See Also

- [Weighting and Debiasing Models](../concepts/weighting-and-debiasing-models.md): VFCC17 same-night deweighting and
  timing uncertainty models.
- [Optical Debiasing](inspect-optical-debias-corrections.md): pairing optical debiasing with weights.
- [Differential Correction](run-differential-correction-from-an-initial-orbit.md): passing a `WeightPolicy` into
  `OrbitEstimator`.
- [Weights API](../api/weights.md): complete signatures of all weight policies and `WeightResult`.
