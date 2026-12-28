# Force Models and Dynamic Systems

Numerical propagation and differential correction require a `ForceModel` that evaluates the total barycentric
acceleration on a small body. DiffOrb provides `DynamicSystem`, a builder for the standard and extended Solar System
presets as well as custom combinations of Newtonian, parameterized post-Newtonian (PPN), and non-gravitational force
terms.

!!! note
    Register `de441.bsp` and `sb441-n16.bsp` with `set_default_ephemeris(...)` before running the examples below (see
    [SPK Kernels and Major Bodies](load-spk-kernels-and-query-major-bodies.md)). If you construct an explicit
    `Ephemeris` instead, pass that same instance to `from_standard_system(eph)`, `from_extended_system(eph)`, or each
    `EphemerisBody`.

## `DynamicSystem` Builder Interface

| Method | Role |
| --- | --- |
| `DynamicSystem.from_standard_system(eph=None)` | Built-in PPN preset: Sun, 8 major planets, Pluto, and the Moon. |
| `DynamicSystem.from_extended_system(eph=None)` | Standard preset plus 16 large main-belt asteroids with Newtonian gravity. |
| `system.add_body(body, use_ppn=False)` | Add one `EphemerisBody` perturber using Newtonian (`False`) or PPN (`True`) gravity. |
| `system.add_non_grav_force(force)` | Attach a non-gravitational force term (such as `CometOutgassingEffect` or `EmpiricalYarkovskyEffect`). |
| `system.build_force_model()` | Compile all added terms into an immutable, JAX-compatible `ForceModel`. |

## 1. Build the standard and extended dynamical systems

For most routine propagations and orbit determinations, either built-in preset is the right starting choice:

- **Standard dynamical system (`from_standard_system`):** Includes the Sun, Mercury barycenter, Venus barycenter,
  Earth, Moon, Mars barycenter, Jupiter barycenter, Saturn barycenter, Uranus barycenter, Neptune barycenter, and Pluto
  barycenter, all modeled with the PPN perturbation model.
- **Extended dynamical system (`from_extended_system`):** Adds Newtonian perturbations from the 16 most massive
  main-belt asteroids (Camilla, Ceres, Cybele, Davida, Eunomia, Euphrosyne, Europa, Hygiea, Interamnia, Iris, Juno,
  Pallas, Psyche, Sylvia, Thisbe, and Vesta). This body set matches the JPL SB441-N16 perturber set.

```python
from difforb.dynamics import DynamicSystem

fm_standard = DynamicSystem.from_standard_system().build_force_model()
fm_extended = DynamicSystem.from_extended_system().build_force_model()

print("Standard:", fm_standard)
print("Extended:", fm_extended)
```

```text title="Output"
Standard: <ForceModel shape=() n_forces=1 forces=[PPNGravity] estimated_params=[]>
Extended: <ForceModel shape=() n_forces=2 forces=[NewtonianGravity, PPNGravity] estimated_params=[]>
```

In `build_force_model()`, all `use_ppn=True` bodies are grouped into one vectorized `PPNGravity` term, and all
Newtonian bodies are grouped into one `NewtonianGravity` term. This grouping keeps JAX compilation compact.

## 2. Assemble a custom dynamical system

If you need a reduced perturber set for fast tests, or want to attach non-gravitational accelerations alongside
body-by-body gravity choices, instantiate `DynamicSystem()` directly.

Below we combine PPN gravity for the Sun, Earth, and Moon, Newtonian gravity for Ceres, and a Marsden cometary
outgassing force:

```python
from difforb.body import EphemerisBody
from difforb.dynamics import CometOutgassingEffect, DynamicSystem

system = DynamicSystem()
system.add_body(EphemerisBody("sun"), use_ppn=True)
system.add_body(EphemerisBody("earth"), use_ppn=True)
system.add_body(EphemerisBody("moon"), use_ppn=True)
system.add_body(EphemerisBody("ceres"))

system.add_non_grav_force(
    CometOutgassingEffect(
        A1=1e-12,
        A2=2e-13,
        A3=0.0,
    )
)

fm_custom = system.build_force_model()

print("Custom:", fm_custom)
print("Estimated parameter names:", fm_custom.get_all_estimated_param_names())
print("Initial parameter values: ", fm_custom.get_all_estimated_params().tolist())
```

```text title="Output"
Custom: <ForceModel shape=() n_forces=3 forces=[CometOutgassingEffect, NewtonianGravity, PPNGravity] estimated_params=[Outgassing_A1, Outgassing_A2, Outgassing_A3]>
Estimated parameter names: ['Outgassing_A1', 'Outgassing_A2', 'Outgassing_A3']
Initial parameter values:  [1e-12, 2e-13, 0.0]
```

Each non-gravitational term stays as its own entry in `forces`, and its free parameters are exposed automatically in
`get_all_estimated_param_names()` for joint estimation during differential correction (see
[Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md)).

!!! note
    `DynamicSystem.add_body(...)` defaults to Newtonian gravity (`use_ppn=False`). Pass `use_ppn=True` explicitly for
    bodies that require relativistic PPN perturbations.

## See Also

- [Dynamical Models](../concepts/dynamical-models.md): Newtonian, PPN, and non-gravitational equations of motion.
- [Adaptive Gauss-Radau Integrator](configure-gauss-radau-integrator.md): choosing collocation order and precision.
- [Orbit Propagation and Dense Trajectories](propagate-a-smallbody-and-evaluate-dense-trajectories.md): propagating a
  `SmallBody` with a `ForceModel`.
- [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md): estimating
  non-gravitational parameters jointly with the orbit.
- [Dynamics API](../api/dynamics.md): complete signatures of `DynamicSystem` and `ForceModel`.
