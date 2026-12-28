---
title: Overview
hide:
  - navigation
  - toc
---

<div class="difforb-landing" markdown>

<div class="difforb-hero" markdown>

<div class="difforb-hero__copy" markdown>

![DiffOrb](assets/brand/difforb-banner.png){ .difforb-hero__banner .only-light }
![DiffOrb](assets/brand/difforb-banner-white.png){ .difforb-hero__banner .only-dark }

<p class="difforb-hero__lead">
  DiffOrb is a differentiable, batchable Python framework built on JAX for small-body orbit propagation, orbit
  determination, and Horizons-like ephemeris products.
</p>

<div class="difforb-install">
  <div class="difforb-install__line"><span class="difforb-install__prompt">$</span><code>pip install difforb</code></div>
  <div class="difforb-install__line"><span class="difforb-install__prompt">$</span><code>python -m difforb.data install all</code></div>
</div>

</div>

<div class="difforb-hero__visual">
  <svg id="difforb-orbit-svg" class="difforb-orbit-svg" viewBox="0 0 380 208" role="img" aria-label="Keplerian orbit visualization">
    <defs>
      <marker id="vel-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M 0 0.8 L 5.5 3 L 0 5.2 z" fill="currentColor"></path>
      </marker>
    </defs>

    <!-- Subtle coordinate axes centered at Sun focus (228, 112) -->
    <line class="orbit-grid" x1="18" y1="112" x2="362" y2="112"></line>
    <line class="orbit-grid" x1="228" y1="14" x2="228" y2="206"></line>

    <!-- 1 au reference orbit (Earth) -->
    <circle class="orbit-ref" cx="228" cy="112" r="80"></circle>
    <text class="orbit-label" x="313" y="106">1 au</text>

    <!-- Eccentric NEA orbit (2025 BC10: a = 1.189 au, e = 0.552) -->
    <path id="orbit-ellipse" class="orbit-ellipse" d=""></path>
    <path id="orbit-trail" class="orbit-trail" d=""></path>

    <!-- Instantaneous heliocentric radius and curved on-orbit direction arrow -->
    <line id="orbit-radius" class="orbit-radius" x1="228" y1="112" x2="228" y2="112"></line>
    <path id="orbit-vel" class="orbit-vel" d="" marker-end="url(#vel-arrow)"></path>

    <!-- Perihelion and aphelion markers -->
    <circle id="orbit-peri" class="orbit-apsis" cx="268" cy="98" r="2.2"></circle>
    <circle id="orbit-aph" class="orbit-apsis" cx="89" cy="161" r="2.2"></circle>

    <!-- Sun at focus -->
    <circle class="orbit-sun-ring" cx="228" cy="112" r="7.5"></circle>
    <circle class="orbit-sun" cx="228" cy="112" r="3.2"></circle>

    <!-- Moving Earth on 1 au circle and moving small body -->
    <circle id="orbit-earth" class="orbit-earth" cx="275" cy="47" r="2.4"></circle>
    <circle id="orbit-body-halo" class="orbit-body-halo" cx="268" cy="98" r="7"></circle>
    <circle id="orbit-body" class="orbit-body" cx="268" cy="98" r="3.4"></circle>
  </svg>
</div>

</div>

## Capabilities

<div class="difforb-pillars">
<div class="difforb-pillar">
  <h3>Differentiable JAX Core</h3>
  <p>Supports end-to-end automatic differentiation, JIT compilation, and vectorization behind Python objects, and uses automatic differentiation for differential-correction Jacobians and radar Doppler shifts.</p>
</div>
<div class="difforb-pillar">
  <h3>High-Precision Gauss-Radau Integrator</h3>
  <p>Adaptive, arbitrary-odd-order Gauss-Radau integrator (15th, 19th, 23rd order, and higher) in double or 106-bit double-double precision, producing continuous dense trajectories.</p>
</div>
<div class="difforb-pillar">
  <h3>Automatic Batching and Grids</h3>
  <p>Evaluate many targets, epochs, observatories, or states in one call through aligned and Cartesian-product broadcasting without Python loops.</p>
</div>
<div class="difforb-pillar">
  <h3>Composable Orbit Determination</h3>
  <p>Double-r initial orbit determination, staged Levenberg-Marquardt differential correction, Carpino outlier rejection, non-gravitational parameters, photocenter offsets, Gaussian priors, and posterior sampling.</p>
</div>
<div class="difforb-pillar">
  <h3>Catalog and Observatory Debiasing</h3>
  <p>VFCC17 and ADES optical weighting paired with catalog-level (Eggl et al. 2020) and observatory-level debiasing, plus observatory and tracklet residual diagnostics.</p>
</div>
<div class="difforb-pillar">
  <h3>Horizons-Like Ephemeris Products</h3>
  <p>Optical, monostatic and bistatic radar, state-vector, osculating-element, apsis, and close-approach tables generated from one shared dense trajectory.</p>
</div>
</div>

## Quick Start

=== "Orbit Propagation"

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

    ```text title="Output"
    BCRS
    [ 1.8396007  -1.20465751 -0.14124085]
    [0.00809158 0.00763366 0.00411113]
    ```

=== "Orbit Determination"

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

    ```text title="Output"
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

## Documentation

<div class="difforb-doc-grid">
<div class="difforb-pillar">
  <h3><a href="concepts/">Concepts</a></h3>
  <p>Time scales, reference frames, PPN dynamics, Gauss-Radau integration, debiasing, and estimation theory.</p>
</div>
<div class="difforb-pillar">
  <h3><a href="guides/">Guides</a></h3>
  <p>Task-focused tutorials with runnable code and executed outputs from SPK kernels to orbit determination.</p>
</div>
<div class="difforb-pillar">
  <h3><a href="workflows/">Workflows</a></h3>
  <p>End-to-end validation pipelines for 10-year ephemeris products and small-body orbit determination.</p>
</div>
<div class="difforb-pillar">
  <h3><a href="api/">API Reference</a></h3>
  <p>Exact signatures, parameters, and return fields for all public DiffOrb modules.</p>
</div>
</div>

## License

DiffOrb source code, documentation, and DiffOrb-maintained bundled data files are licensed under the Apache License,
Version 2.0. Data files downloaded from external sources remain governed by the original providers' terms.

</div>
