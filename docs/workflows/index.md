# Workflows

Workflows connect data loading, dynamical modeling, numerical propagation, ephemeris generation, orbit determination,
and external validation into complete end-to-end runs.

Use [Guides](../guides/index.md) for individual tasks, [Concepts](../concepts/index.md) for the underlying physical
and statistical principles, and [API](../api/index.md) for exact class and method signatures.

## Available Workflows

- [Ephemeris Products Workflow](ephemeris-products-workflow.md): propagate **85472 Xizezong** once over a 10-year arc,
  generate optical, state vector, radar, osculating-element, apsides, and close-approach tables, and compare optical predictions
  with JPL Horizons for both a single target and a 100-asteroid main-belt sample.
- [Orbit Determination Workflow](orbit-determination-workflow.md): load optical and radar observation data for
  **2025 BC10**, run automatic initial orbit determination and differential correction, reweight observatory W74 with
  reported ADES uncertainties, compare solutions with `OrbitComparison`, and validate the orbit with JPL Horizons.

## Choosing the Right Section

- Read **Workflows** if you want to follow a complete multi-stage calculation from raw inputs to validated outputs.
- Read **Guides** if you want a focused tutorial on 1 API or task.
- Read **Concepts** if you want the physical, mathematical, or statistical formulation behind a model.
- Read the **API** reference for complete parameter lists and return fields.
