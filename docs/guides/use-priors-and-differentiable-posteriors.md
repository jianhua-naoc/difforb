# Priors and Differentiable Posteriors

Gaussian priors allow orbit fits to regularize weakly constrained parameters and to incorporate information from
previous fits without re-integrating historical observations. After convergence, exporting the fitted model as a
differentiable `OrbitPosterior` enables gradient-based uncertainty analysis and Markov chain Monte Carlo (MCMC)
sampling. Continuing from the **2006 WB** solutions in
[Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md), the examples below demonstrate
`GaussianPrior`, `OrbitFit.prior(...)`, and `OrbitFit.posterior(...)`.

!!! note
    The examples below reuse the **2006 WB** dataset (`obs_wb`, `obs_2024`), full-arc solutions (`fit_yark`,
    `fit_opt`), and historical 2006 to 2014 solutions (`fit_pre_grav`, `fit_pre_yark_free`) from
    [Non-Gravitational Parameters](estimate-nongravitational-parameters-in-differential-correction.md) and
    [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md).

## 1. Regularize a weakly constrained parameter with `GaussianPrior`

`GaussianPrior` adds an independent diagonal prior or a correlated multivariate Gaussian prior over named parameters
or the full parameter vector.

### `GaussianPrior` constructors

| Constructor | Parameters | Role |
| --- | --- | --- |
| `GaussianPrior(parameters=...)` | `parameters: Mapping[str, tuple[float, float]]` *(keyword-only)* | Diagonal Gaussian prior mapping each parameter name to `(mean, sigma)`. |
| `GaussianPrior.from_covariance(...)` | `mean`, `covariance`, `*, names=None` | Multivariate Gaussian prior from a mean vector and symmetric positive-definite covariance matrix. |

In [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md#4-evaluate-solutions-on-a-held-out-apparition),
evaluating the 2006 to 2014 fits on the 2024 apparition showed 2 opposing problems. The gravity-only fit (`pre_grav`)
underestimated the 10-year prediction uncertainty (`max_chi2` = 20.94), while the unconstrained Yarkovsky fit
(`pre_yark_free`) overfitted the 8-year arc and increased the 2024 optical RMS to 69.21 arcsec.

Adding a zero-mean physical-scale prior with $\sigma_{A_2} = 10^{-13}\,\mathrm{au}\,\mathrm{day}^{-2}$ prevents
overfitting while keeping a realistic non-gravitational uncertainty in the propagated covariance:

```python
from difforb.od import GaussianPrior, OrbitComparison

a2_prior = GaussianPrior(parameters={"Yarkovsky_A2": (0.0, 1e-13)})
fit_pre_yark_prior = fit_pre_yark_free.refit(prior=a2_prior)

print(
    f"Pre-2024 free Yarkovsky A2:  {fit_pre_yark_free.parameters['Yarkovsky_A2']:+.3e} "
    f"+/- {fit_pre_yark_free.uncertainties['Yarkovsky_A2']:.3e} au/d^2"
)
print(
    f"Pre-2024 prior Yarkovsky A2: {fit_pre_yark_prior.parameters['Yarkovsky_A2']:+.3e} "
    f"+/- {fit_pre_yark_prior.uncertainties['Yarkovsky_A2']:.3e} au/d^2"
)

pre_comparison = OrbitComparison(
    {
        "pre_grav": fit_pre_grav,
        "pre_yark_free": fit_pre_yark_free,
        "pre_yark_prior": fit_pre_yark_prior,
    },
    reference="pre_grav",
)
print()
print(pre_comparison.evaluate(obs_2024).to_string(index=False))
```

```text title="Output"
Pre-2024 free Yarkovsky A2:  -2.694e-13 +/- 1.374e-12 au/d^2
Pre-2024 prior Yarkovsky A2: -1.419e-15 +/- 9.974e-14 au/d^2

         label  num_observations  num_inliers  num_force_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  max_chi2
      pre_grav               255          255                   0            0      179.533002           18.841942    693.443517       36.484637 20.937396
 pre_yark_free               255          255                   0            0      632.651716           69.210740   2484.919935      130.546734  1.039744
pre_yark_prior               255          255                   0            0      175.261348           18.379511    676.776365       35.605193  1.224581
```

Without a prior, the 2006 to 2014 fit gives $A_2 = -2.69 \pm 13.74 \times 10^{-13}\,\mathrm{au}\,\mathrm{day}^{-2}$
(SNR = 0.2), which is 3.6 times larger in magnitude than the full-arc value and has an uncertainty above
$10^{-12}\,\mathrm{au}\,\mathrm{day}^{-2}$. With the prior, the fitted value becomes
$-1.42 \times 10^{-15} \pm 9.97 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$. On the held-out 2024 apparition,
`pre_yark_prior` gives the smallest prediction residuals (18.38 arcsec optical RMS and 676.78 $\mu\mathrm{s}$ delay
RMS) together with a `max_chi2` of **1.22**.

## 2. Run a sequential update with `fit.prior(...)`

To update an existing optical orbit with newly arrived radar measurements without re-integrating the 321 optical
observations, convert the optical fit into a multivariate `GaussianPrior` with `fit_opt.prior(...)` and refit on the
14 radar observations alone.

### `OrbitFit.prior(...)` parameters

All parameters of `fit.prior(...)` are keyword-only:

| Parameter | Default | Role |
| --- | --- | --- |
| `names` | `None` (all fitted parameters) | Optional subset of parameter names marginalized into the prior. |
| `use_posterior_covariance` | `False` | `True` uses `fit.covariance_posterior`. `False` uses formal `fit.covariance`. |

```python
hist_prior = fit_opt.prior(use_posterior_covariance=True)
fit_seq = fit_opt.refit(
    observations=obs_wb.select(kind="radar"),
    prior=hist_prior,
    outlier_policy=None,
)

cmp_seq = OrbitComparison(
    {
        "yarkovsky": fit_yark,
        "optical_only": fit_opt,
        "sequential": fit_seq,
    },
    reference="yarkovsky",
)
print(cmp_seq.report())
```

```text title="Output"
OrbitComparison (reference='yarkovsky', epoch_tdb_jd=2461200.500000)
       label  converged  num_observations  num_inliers  num_force_inliers  num_force_outliers  num_auto_outliers  num_invalid  normalized_rms  optical_rms_arcsec  delay_rms_us  doppler_rms_hz  delta_r_km  delta_v_mm_s  Yarkovsky_A2  Yarkovsky_A2_sigma
   yarkovsky       True               335          330                  0                   0                  5            0        0.462533            0.544667      1.717216        0.098504    0.000000      0.000000 -7.409514e-14        4.319033e-15
optical_only       True               321          317                  0                   0                  4            0        0.454309            0.540967           NaN             NaN   80.187898     16.590599 -7.182110e-14        1.114626e-14
  sequential       True                14           14                  0                   0                  0            0        0.448929                 NaN      1.751998        0.098702   12.519394      2.630753 -7.468698e-14        4.312410e-15
```

Adding the 14 radar observations sequentially reduces the `Yarkovsky_A2` uncertainty from
$1.11 \times 10^{-14}$ to $4.31 \times 10^{-15}\,\mathrm{au}\,\mathrm{day}^{-2}$ and gives
$A_2 = -7.47 \pm 0.43 \times 10^{-14}\,\mathrm{au}\,\mathrm{day}^{-2}$, which agrees with the full 335-observation
joint fit within $0.14\sigma$. The 2026 epoch state differs from the full joint fit by **12.52 km** and
**2.63 $\mathrm{mm}\,\mathrm{s}^{-1}$**. This difference arises from orbital nonlinearity over the 18-year arc during
the 80.19 km shift from `optical_only` to the joint optical-and-radar orbit, together with 1 optical outlier
reclassified in the joint fit.

You can also restrict `fit.prior(names=...)` to a parameter subset or build a prior from an external catalog covariance
matrix with `GaussianPrior.from_covariance(mean, covariance, names=...)`.

!!! warning
    Never pass observations already used to build `fit.prior(...)` back into a sequential `fit.refit(...)` call, which
    would double-count their information. Since `fit.prior(...)` is a Gaussian approximation around the linearization
    point, run a full joint fit on the complete observation data for final publication solutions after large orbit
    shifts.

## 3. Export a differentiable `OrbitPosterior`

For nonlinear uncertainty sampling, Hamiltonian Monte Carlo, or gradient-based optimization (for example with BlackJAX
or Optax), call `fit.posterior(...)`. The returned `OrbitPosterior` combines the weighted observation log-likelihood
with any configured `GaussianPrior` and supports reverse-mode `jax.grad`.

### `OrbitFit.posterior(...)` parameters and `OrbitPosterior` methods

| Parameter / member | Default / role |
| --- | --- |
| `whitened` *(keyword-only)* | `True`. Preconditions local coordinates with the Cholesky factor of the formal covariance, centering `posterior.z0` at zero. |
| `freeze_time_weights` *(keyword-only)* | `True`. Freezes apparent optical rates at the fitted orbit for time-uncertainty inflation. |
| `posterior.z0` | Starting coordinate vector (zeros for `whitened=True`, fitted parameters otherwise). |
| `posterior.log_prob(z)` | Unnormalized log-posterior ($\log p_{\mathrm{like}} + \log p_{\mathrm{prior}}$), differentiable with `jax.grad`. |
| `posterior.to_parameters(z)` | Maps local coordinate vector `z` back to physical parameters. |
| `posterior.unpack(z)` | Unpacks a single sample or batch of samples into `(SmallBody, ForceModel)`. |

```python
import jax
import jax.numpy as jnp

posterior = fit_yark.posterior()
log_p = posterior.log_prob(posterior.z0)
grad_log_p = jax.grad(posterior.log_prob)(posterior.z0)

theta_sample = posterior.to_parameters(posterior.z0)
body_sample, force_model_sample = posterior.unpack(posterior.z0)

print(
    f"Posterior at MAP (dim={posterior.z0.size}): "
    f"log_prob={float(log_p):.4f}, |grad|={float(jnp.linalg.norm(grad_log_p)):.3e}"
)
```

```text title="Output"
Posterior at MAP (dim=7): log_prob=7593.7630, |grad|=1.040e-04
```

The small gradient norm ($1.040 \times 10^{-4}$) at `posterior.z0` confirms that the 7-parameter Levenberg-Marquardt
estimate (6 BCRS state coordinates plus `Yarkovsky_A2`) is at the stationary maximum a posteriori point of the full
nonlinear log-posterior.

## See Also

- [Differential Correction](../concepts/differential-correction.md): Gaussian priors and posterior probability density.
- [Refitting and Solution Comparison](refit-and-compare-orbit-solutions.md): computing alternative fits with
  `fit.refit(...)` and comparing solutions with `OrbitComparison`.
- [Orbit Determination API](../api/od.md): full signatures of `GaussianPrior`, `OrbitFit.prior`, `OrbitFit.posterior`,
  and `OrbitPosterior`.
