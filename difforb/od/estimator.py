"""High-level immutable OrbitEstimator shell wrapping the pure-JAX OD kernel."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from difforb.astrometry.data import ObservationData
from difforb.astrometry.debias import DebiasPolicy, EgglDebiasPolicy
from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
from difforb.astrometry.weight import VFCC17WeightPolicy, WeightPolicy
from difforb.body.ephbody import EphemerisBody
from difforb.body.smallbody import Orbit, SmallBody
from difforb.core.device import put_arrays
from difforb.core.state.frame import BCRS
from difforb.core.state.state import State
from difforb.core.time.timescale import TDBView, Time
from difforb.dynamics.force_model import ForceModel
from difforb.integrator.base import NumericalIntegrator
from difforb.integrator.gauss_radau import GaussRadauIntegrator
from difforb.od.block import ObservationBlock
from difforb.od.initial_orbit import DEFAULT_IOD_SEED, IODResult, determine_initial_orbit
from difforb.od.lm import EventCallback, LevenbergMarquardt
from difforb.od.params import OrbitRepresentation, ParameterSpec
from difforb.od.policies import CarpinoOutlierPolicy, GaussianPrior, OutlierPolicy
from difforb.od.predict import ObservationPredictor
from difforb.od.result import OrbitFit, OrbitPosterior, ResidualTable, _as_tdb_view
from difforb.report.text import build_repr

jax.config.update("jax_enable_x64", True)

EpochStrategy = Literal["keep", "arc_midpoint", "weighted_mean"]
_DEFAULT_STAGES: tuple[float, ...] = (60.0, 180.0, float("inf"))


class _FitRun(NamedTuple):
    outlier_policy: OutlierPolicy | None
    method: LevenbergMarquardt
    epoch: Time | TDBView | EpochStrategy
    verbose: bool | EventCallback
    device: jax.Device | None
    sun: EphemerisBody
    earth: EphemerisBody


class OrbitEstimator(eqx.Module):
    """Immutable orbit-estimation recipe combining dynamics, policies, and parameterization.

    Parameters
    ----------
    force_model : ForceModel
        Force model governing numerical propagation (and any free
        non-gravitational parameters).
    integrator : NumericalIntegrator, default=GaussRadauIntegrator()
        Numerical propagator used to generate dense trajectories.
    weight_policy : WeightPolicy, default=VFCC17WeightPolicy()
        Measurement weighting policy applied to optical and radar observations.
    debias_policy : DebiasPolicy or None, default=EgglDebiasPolicy()
        Optical debiasing policy (such as ``EgglDebiasPolicy()`` or
        ``EgglDebiasPolicy() + ObservatoryDebiasPolicy()``). Set to ``None`` to
        disable optical debiasing.
    outlier_policy : OutlierPolicy or None, default=CarpinoOutlierPolicy()
        Iterative outlier-rejection and manual ``force_inlier`` / ``force_outlier``
        override policy. Set to ``None`` to fit all valid observations without
        outlier rejection.
    photocenter : PhotocenterCorrection or None, default=None
        Optional comet photocenter offset model.
    orbit_representation : Frame or type[KepElement], default=BCRS
        State or orbital-element representation in which parameters and
        covariances are estimated.
    prior : GaussianPrior or None, default=None
        Optional Gaussian prior over named parameters or the full parameter
        vector.
    sun : EphemerisBody, optional
        Solar ephemeris body. Resolved from the default SPK ephemeris if
        omitted.
    earth : EphemerisBody, optional
        Earth ephemeris body. Resolved from the default SPK ephemeris if
        omitted.
    """

    force_model: ForceModel
    integrator: NumericalIntegrator = eqx.field(default_factory=GaussRadauIntegrator)
    weight_policy: WeightPolicy = eqx.field(static=True, default_factory=VFCC17WeightPolicy)
    debias_policy: DebiasPolicy | None = eqx.field(static=True, default_factory=EgglDebiasPolicy)
    outlier_policy: OutlierPolicy | None = eqx.field(default_factory=CarpinoOutlierPolicy)
    photocenter: PhotocenterCorrection | None = None
    orbit_representation: OrbitRepresentation = eqx.field(static=True, default=BCRS)
    prior: GaussianPrior | None = None
    sun: EphemerisBody | None = None
    earth: EphemerisBody | None = None

    def __check_init__(self) -> None:
        checks = (
            ("force_model", self.force_model, ForceModel, False),
            ("integrator", self.integrator, NumericalIntegrator, False),
            ("weight_policy", self.weight_policy, WeightPolicy, False),
            ("debias_policy", self.debias_policy, DebiasPolicy, True),
            ("outlier_policy", self.outlier_policy, OutlierPolicy, True),
            ("photocenter", self.photocenter, PhotocenterCorrection, True),
            ("prior", self.prior, GaussianPrior, True),
            ("sun", self.sun, EphemerisBody, True),
            ("earth", self.earth, EphemerisBody, True),
        )
        for name, val, expected, allow_none in checks:
            if (val is not None or not allow_none) and not isinstance(val, expected):
                raise TypeError(f"`{name}` must be a {expected.__name__}{' or None' if allow_none else ''}, got {type(val).__name__}.")
        if not ParameterSpec.is_valid_representation(self.orbit_representation):
            raise TypeError(f"`orbit_representation` must be a Frame or KepElement subclass, got {self.orbit_representation!r}.")

    def replace(self, **changes) -> OrbitEstimator:
        """Return a new :class:`OrbitEstimator` with selected fields replaced."""
        return dataclasses.replace(self, **changes)

    def _resolve_ephemeris_bodies(self) -> tuple[EphemerisBody, EphemerisBody]:
        return (
            self.sun if self.sun is not None else EphemerisBody("sun"),
            self.earth if self.earth is not None else EphemerisBody("earth"),
        )

    def _copy_for_fit(self, effective_outlier_policy: OutlierPolicy | None) -> OrbitEstimator:
        # Copy mutable weight_policy (e.g. InteractiveWeightPolicy) so later in-place edits
        # cannot silently alter an already-produced OrbitFit when `.refit()` is called.
        return dataclasses.replace(
            self, weight_policy=self.weight_policy.copy(), outlier_policy=effective_outlier_policy,
        )

    def _effective_outlier_policy(
        self,
        *,
        force_outliers: int | Iterable[int] | None = None,
        force_inliers: int | Iterable[int] | None = None,
    ) -> OutlierPolicy | None:
        if force_outliers is None and force_inliers is None:
            return self.outlier_policy
        base = self.outlier_policy if self.outlier_policy is not None else CarpinoOutlierPolicy(enable_auto=False)
        return base.with_overrides(force_outliers=force_outliers, force_inliers=force_inliers)

    @staticmethod
    def _snap_epoch_to_half_jd(tdb_jd: float) -> TDBView:
        snapped = float(np.round(tdb_jd * 2.0) / 2.0)
        jd1 = float(np.floor(snapped))
        return Time.from_tdb_jd(jd1, snapped - jd1).tdb()

    @staticmethod
    def _collect_tdb_jd_and_indices(observations: ObservationData) -> tuple[np.ndarray, np.ndarray]:
        opt_jd = np.asarray(observations.optical.t.tdb().jd, dtype=float) if observations.has_optical else np.empty(0)
        rad_jd = np.asarray(observations.radar.t.tdb().jd, dtype=float) if observations.has_radar else np.empty(0)
        opt_ids = np.asarray(observations.optical.indices, dtype=int) if observations.has_optical else np.empty(0, dtype=int)
        rad_ids = np.asarray(observations.radar.indices, dtype=int) if observations.has_radar else np.empty(0, dtype=int)
        return np.concatenate([opt_jd, rad_jd]), np.concatenate([opt_ids, rad_ids])

    def _resolve_target_epoch(
        self,
        observations: ObservationData,
        block: ObservationBlock,
        initial_orbit: Orbit,
        epoch: Time | TDBView | EpochStrategy,
        outlier_policy: OutlierPolicy | None = None,
    ) -> TDBView:
        if isinstance(epoch, (Time, TDBView)):
            return _as_tdb_view(epoch, "epoch")
        if epoch == "keep":
            return initial_orbit.tdb
        if epoch == "arc_midpoint":
            return self._snap_epoch_to_half_jd(0.5 * (float(observations.t_start.tdb().jd) + float(observations.t_end.tdb().jd)))
        if epoch == "weighted_mean":
            all_jd, _ = self._collect_tdb_jd_and_indices(observations)
            cov = np.asarray(block.base_covariance, dtype=float)
            is_opt = np.asarray(block.is_optical, dtype=bool)
            active = (
                np.asarray(outlier_policy.initial_inlier_mask(block), dtype=bool)
                if outlier_policy is not None
                else np.asarray(block.valid_mask, dtype=bool)
            )
            # Avoid mixing incompatible physical units (rad^-2 vs us^-2 / Hz^-2):
            # use optical weights whenever active optical observations exist.
            use_opt = is_opt & active
            if np.any(use_opt):
                inv_var = 1.0 / np.maximum(cov[:, 0, 0], 1e-300) + 1.0 / np.maximum(cov[:, 1, 1], 1e-300)
                weights = np.where(use_opt, inv_var, 0.0)
            else:
                inv_var = 1.0 / np.maximum(cov[:, 0, 0], 1e-300)
                weights = np.where(active, inv_var, 0.0)
            total_w = float(np.sum(weights))
            return self._snap_epoch_to_half_jd(float(np.sum(weights * all_jd) / total_w)) if total_w > 0.0 else initial_orbit.tdb
        raise ValueError(f"`epoch` must be Time, TDBView, or in {{'keep', 'arc_midpoint', 'weighted_mean'}}, got {epoch!r}.")

    def _recenter_orbit(self, orbit: Orbit, target_epoch: TDBView, sun: EphemerisBody, earth: EphemerisBody) -> State:
        body = SmallBody.create(orbit, sun=sun, earth=earth)
        state = body.orbit0
        delta = float((target_epoch.jd1 - state.tdb.jd1) + (target_epoch.jd2 - state.tdb.jd2))
        if abs(delta) <= 1e-9:
            return state
        t_start, t_end = (state.tdb, target_epoch) if delta >= 0.0 else (target_epoch, state.tdb)
        return body.propagate(t_start, t_end, self.force_model, self.integrator, grid=False).state(target_epoch)

    def iod(
        self,
        observations: ObservationData,
        *,
        arc_days: float = 1.0,
        max_candidates: int = 10,
        initial_rho: tuple[float, float] = (1.0, 1.0),
        max_iters: int = 30,
        tol: float = 1e-10,
        seed: int = DEFAULT_IOD_SEED,
    ) -> IODResult:
        """Run angle-only Double-r initial orbit determination on ``observations``.

        Parameters
        ----------
        observations : ObservationData
            Observation data containing at least three optical observations.
        arc_days : float, default=1.0
            Target time span (days) of the short optical sampling window.
        max_candidates : int, default=10
            Maximum number of sampled three-observation triplets evaluated.
        initial_rho : tuple[float, float], default=(1.0, 1.0)
            Initial topocentric distance guess pair ``(rho1, rho3)`` in au.
        max_iters : int, default=30
            Maximum Double-r iteration count per candidate triplet.
        tol : float, default=1e-10
            Convergence tolerance for Double-r iteration.
        seed : int, default=116
            Random seed for reproducible triplet sampling.

        Returns
        -------
        IODResult
            Best-scoring initial orbit and diagnostic metadata.
        """
        sun, earth = self._resolve_ephemeris_bodies()
        return determine_initial_orbit(
            observations, sun=sun, earth=earth, arc_days=arc_days, max_candidates=max_candidates,
            initial_rho=initial_rho, max_iters=max_iters, tol=tol, seed=seed,
        )

    def _fit_single_stage(
        self, observations: ObservationData, initial_orbit: Orbit, run: _FitRun, *, iod_result: IODResult | None = None,
    ) -> OrbitFit:
        block = ObservationBlock.from_weights(observations, self.weight_policy.weights(observations))
        target_epoch = self._resolve_target_epoch(observations, block, initial_orbit, run.epoch, run.outlier_policy)
        centered = self._recenter_orbit(initial_orbit, target_epoch, run.sun, run.earth)

        spec = ParameterSpec(
            self.orbit_representation, target_epoch, self.force_model, self.photocenter,
            sun=run.sun, earth=run.earth,
        )
        predictor = ObservationPredictor.build(
            observations, debias_policy=self.debias_policy, integrator=self.integrator,
            sun=run.sun, earth=run.earth,
        )
        bound_prior = self.prior.bind(spec) if self.prior is not None else None
        theta0 = spec.pack(centered)

        if run.device is not None:
            theta0, predictor, block, spec = (put_arrays(x, run.device) for x in (theta0, predictor, block, spec))
            if bound_prior is not None:
                bound_prior = put_arrays(bound_prior, run.device)

        solution = run.method.solve(
            theta0, predictor, block, spec,
            outlier_policy=run.outlier_policy, bound_prior=bound_prior, verbose=run.verbose,
        )
        force_outlier_mask, force_inlier_mask = (
            run.outlier_policy.manual_masks(block)
            if run.outlier_policy is not None
            else (jnp.zeros((block.num_observations,), dtype=bool), jnp.zeros((block.num_observations,), dtype=bool))
        )
        residuals = ResidualTable(
            observations=observations,
            block=block,
            residuals=solution.residuals,
            whitened_residuals=solution.whitened_residuals,
            chi2=solution.chi2,
            inlier_mask=solution.inlier_mask,
            force_outlier_mask=force_outlier_mask,
            force_inlier_mask=force_inlier_mask,
            optical_rates=solution.optical_rates,
        )
        return OrbitFit(
            estimator=self._copy_for_fit(run.outlier_policy),
            observations=observations,
            spec=spec,
            solution=solution,
            residuals=residuals,
            iod_result=iod_result,
        )

    def _fit_staged(
        self, observations: ObservationData, initial_orbit: Orbit, stage_spans: tuple[float, ...],
        run: _FitRun, *, iod_result: IODResult | None = None,
    ) -> OrbitFit:
        for span in stage_spans:
            if np.isnan(span) or span <= 0.0:
                raise ValueError(f"Stage arc spans must be positive (or inf), got {stage_spans}.")
        all_ids = frozenset(int(i) for i in observations.indices)
        combined_jd, combined_ids = self._collect_tdb_jd_and_indices(observations)
        spans = stage_spans if (stage_spans and np.isinf(stage_spans[-1])) else (*stage_spans, float("inf"))

        current_orbit, prev_ids, last_fit = initial_orbit, None, None
        for idx, span_days in enumerate(spans):
            is_final = idx == len(spans) - 1
            if np.isinf(span_days):
                stage_obs, stage_ids = observations, all_ids
            else:
                selected = combined_ids[np.abs(combined_jd - float(current_orbit.tdb.jd)) <= 0.5 * span_days]
                if selected.size < 3:
                    continue
                stage_ids = frozenset(int(i) for i in selected)
                stage_obs = observations if stage_ids == all_ids else observations.select(selected)

            if prev_ids == stage_ids:
                if is_final and last_fit is not None and run.epoch == "keep":
                    return dataclasses.replace(last_fit, iod_result=iod_result)
                if not is_final:
                    continue

            stage_run = run if is_final else run._replace(epoch="keep")
            last_fit = self._fit_single_stage(stage_obs, current_orbit, stage_run, iod_result=iod_result if is_final else None)
            current_orbit, prev_ids = last_fit.bcrs_state, stage_ids

        assert last_fit is not None
        return last_fit

    def fit(
        self,
        observations: ObservationData,
        initial_orbit: Orbit | None = None,
        *,
        force_outliers: int | Iterable[int] | None = None,
        force_inliers: int | Iterable[int] | None = None,
        method: LevenbergMarquardt | None = None,
        stages: Sequence[float] | None = None,
        epoch: Time | TDBView | EpochStrategy = "keep",
        verbose: bool | EventCallback = False,
        device: jax.Device | None = None,
        iod_arc_days: float = 1.0,
        iod_max_candidates: int = 10,
        iod_initial_rho: tuple[float, float] = (1.0, 1.0),
    ) -> OrbitFit:
        """Fit an orbit to ``observations`` via direct DC or automatic IOD plus staged DC.

        Parameters
        ----------
        observations : ObservationData
            Optical and/or planetary radar observation data for one target.
        initial_orbit : State or KepElement, optional
            Initial orbit for differential correction. If ``None``, runs
            Double-r IOD automatically followed by staged arc expansion.
        force_outliers : int or iterable of int, optional
            Observation ``indices`` forced out of the fit (``force_outlier``).
        force_inliers : int or iterable of int, optional
            Observation ``indices`` forced to remain in the fit (``force_inlier``).
        method : LevenbergMarquardt, optional
            Nonlinear least-squares solver configuration. Defaults to
            ``LevenbergMarquardt()``.
        stages : sequence of float, optional
            Arc-span progression in days for staged differential correction
            (defaults to ``(60.0, 180.0, float("inf"))`` in automatic mode).
        epoch : Time or TDBView or {"keep", "arc_midpoint", "weighted_mean"}, default="keep"
            Target TDB reference epoch for the fitted state and covariance.
            ``"keep"`` retains the epoch of ``initial_orbit`` (or the IOD
            epoch in automatic mode). ``"arc_midpoint"`` snaps to the nearest
            0.5 JD near the midpoint of the observation arc.
            ``"weighted_mean"`` snaps to the nearest 0.5 JD near the
            inverse-variance weighted mean epoch of the valid observations.
            Passing an explicit ``Time`` or ``TDBView`` propagates the initial
            orbit to that exact epoch before fitting.
        verbose : bool or callable, default=False
            If ``True``, prints step-by-step solver progress. May also be a
            custom event callback ``(event_name, payload) -> None``.
        device : jax.Device, optional
            Optional JAX device onto which solver inputs are placed.
        iod_arc_days : float, default=1.0
            IOD window span in days used if ``initial_orbit is None``.
        iod_max_candidates : int, default=10
            Maximum IOD triplets evaluated if ``initial_orbit is None``.
        iod_initial_rho : tuple[float, float], default=(1.0, 1.0)
            Initial topocentric distance guess pair ``(rho1, rho3)`` in au
            used if ``initial_orbit is None``.

        Returns
        -------
        OrbitFit
            Immutable orbit-determination result.
        """
        sun, earth = self._resolve_ephemeris_bodies()
        run = _FitRun(
            self._effective_outlier_policy(force_outliers=force_outliers, force_inliers=force_inliers),
            method if method is not None else LevenbergMarquardt(),
            epoch, verbose, device, sun, earth,
        )
        if initial_orbit is None:
            iod_obs = (
                observations.drop(run.outlier_policy.force_outliers)
                if (run.outlier_policy is not None and run.outlier_policy.force_outliers)
                else observations
            )
            iod_res = self.iod(iod_obs, arc_days=iod_arc_days, max_candidates=iod_max_candidates, initial_rho=iod_initial_rho)
            spans = tuple(float(s) for s in (_DEFAULT_STAGES if stages is None else stages))
            return self._fit_staged(observations, iod_res.orbit, spans, run, iod_result=iod_res)
        if stages is not None:
            return self._fit_staged(observations, initial_orbit, tuple(float(s) for s in stages), run)
        return self._fit_single_stage(observations, initial_orbit, run)

    def evaluate(
        self,
        observations: ObservationData,
        orbit: Orbit | OrbitFit,
        *,
        force_outliers: int | Iterable[int] | None = None,
    ) -> ResidualTable:
        """Evaluate out-of-sample residuals and Carpino ``chi2`` without refitting.

        Parameters
        ----------
        observations : ObservationData
            Observation data on which residuals are computed.
        orbit : State or KepElement or OrbitFit
            Fixed orbit or fitted solution (passing an ``OrbitFit`` propagates
            parameter covariance into exact out-of-sample Carpino ``chi2``).
        force_outliers : int or iterable of int, optional
            Observation ``indices`` marked ``force_outlier`` in the output table.

        Returns
        -------
        ResidualTable
            Per-observation residuals, whitened residuals, and ``chi2`` values.
        """
        sun, earth = self._resolve_ephemeris_bodies()
        block = ObservationBlock.from_weights(observations, self.weight_policy.weights(observations))
        predictor = ObservationPredictor.build(
            observations, debias_policy=self.debias_policy, integrator=self.integrator, sun=sun, earth=earth,
        )

        if isinstance(orbit, OrbitFit):
            jac, res, rates = predictor.jacobian_and_residuals(orbit.solution.parameters, orbit.spec)
            whitened_r, whitened_j, _ = block.whiten(res, jac, optical_rates=rates)
            chi2 = CarpinoOutlierPolicy.compute_chi2(
                block, whitened_r, whitened_j, orbit.covariance, jnp.zeros((block.num_observations,), dtype=bool),
            )
        else:
            spec = ParameterSpec(self.orbit_representation, orbit.tdb, self.force_model, self.photocenter, sun=sun, earth=earth)
            res, rates = predictor.residuals_and_rates(spec.pack(orbit), spec, include_optical_rates=True)
            whitened_r, _, _ = block.whiten(res, optical_rates=rates)
            chi2 = jnp.where(block.valid_mask, jnp.sum(whitened_r * whitened_r, axis=-1), jnp.nan)

        force_outlier_mask = (
            block.mask_from_indices(force_outliers)
            if force_outliers is not None
            else jnp.zeros((block.num_observations,), dtype=bool)
        )
        return ResidualTable(
            observations=observations,
            block=block,
            residuals=res,
            whitened_residuals=whitened_r,
            chi2=chi2,
            inlier_mask=(~force_outlier_mask) & block.valid_mask,
            force_outlier_mask=force_outlier_mask,
            force_inlier_mask=jnp.zeros((block.num_observations,), dtype=bool),
            optical_rates=rates,
        )

    def posterior(
        self,
        observations: ObservationData,
        epoch: Time | TDBView,
        *,
        force_outliers: int | Iterable[int] | None = None,
        reference: Orbit | OrbitFit | None = None,
        whitened: bool = False,
        freeze_time_weights_at: Orbit | OrbitFit | None = None,
    ) -> OrbitPosterior:
        """Build a pure-JAX differentiable :class:`OrbitPosterior` for MCMC or optimization.

        Parameters
        ----------
        observations : ObservationData
            Observation data entering the log-likelihood.
        epoch : Time or TDBView
            Reference epoch of the posterior parameter vector.
        force_outliers : int or iterable of int, optional
            Observation ``indices`` omitted from the log-likelihood as ``force_outlier``.
        reference : State or KepElement or OrbitFit, optional
            Reference solution defining the expansion point (and covariance
            for ``whitened=True``).
        whitened : bool, default=False
            If ``True``, parameterize the posterior in Cholesky-whitened
            coordinates centered on ``reference``.
        freeze_time_weights_at : State or KepElement or OrbitFit, optional
            Optional orbit at which apparent optical rates are frozen for
            timing-uncertainty covariance contributions.

        Returns
        -------
        OrbitPosterior
            Differentiable log-posterior object compatible with JAX samplers.
        """
        sun, earth = self._resolve_ephemeris_bodies()
        epoch_tdb = _as_tdb_view(epoch, "epoch")
        block = ObservationBlock.from_weights(observations, self.weight_policy.weights(observations))
        spec = ParameterSpec(self.orbit_representation, epoch_tdb, self.force_model, self.photocenter, sun=sun, earth=earth)
        predictor = ObservationPredictor.build(
            observations, debias_policy=self.debias_policy, integrator=self.integrator, sun=sun, earth=earth,
        )
        bound_prior = self.prior.bind(spec) if self.prior is not None else None
        effective_outlier = self._effective_outlier_policy(force_outliers=force_outliers)
        inlier_mask = effective_outlier.initial_inlier_mask(block) if effective_outlier is not None else block.valid_mask

        transform = jnp.eye(spec.num_parameters, dtype=jnp.float64)
        if isinstance(reference, OrbitFit):
            epoch_diff = abs(float((reference.spec.epoch.jd1 - epoch_tdb.jd1) + (reference.spec.epoch.jd2 - epoch_tdb.jd2)))
            if reference.spec.names != spec.names or reference.spec.orbit_representation != spec.orbit_representation or epoch_diff > 1e-9:
                raise ValueError("`reference` OrbitFit does not match the estimator's parameter spec.")
            ref_params = reference.solution.parameters
            if whitened:
                transform = jnp.linalg.cholesky(0.5 * (reference.covariance + reference.covariance.T))
                if not bool(jnp.all(jnp.isfinite(transform))):
                    raise ValueError("Cannot whiten posterior: `reference.covariance` is not symmetric positive definite.")
        else:
            if whitened:
                raise ValueError("`whitened=True` requires `reference` to be an OrbitFit with covariance.")
            ref_params = spec.pack(reference) if reference is not None else jnp.zeros((spec.num_parameters,), dtype=jnp.float64)

        frozen_rates = None
        if freeze_time_weights_at is not None:
            if isinstance(freeze_time_weights_at, OrbitFit) and freeze_time_weights_at.observations is observations:
                frozen_rates = freeze_time_weights_at.solution.optical_rates
            elif isinstance(freeze_time_weights_at, OrbitFit):
                _, frozen_rates = predictor.residuals_and_rates(
                    freeze_time_weights_at.solution.parameters,
                    freeze_time_weights_at.spec,
                    include_optical_rates=True,
                )
            else:
                theta_ref = spec.pack(freeze_time_weights_at)
                _, frozen_rates = predictor.residuals_and_rates(theta_ref, spec, include_optical_rates=True)

        return OrbitPosterior(
            predictor=predictor,
            block=block,
            spec=spec,
            inlier_mask=inlier_mask,
            bound_prior=bound_prior,
            reference_parameters=ref_params,
            transform_matrix=transform,
            whitened=whitened,
            frozen_optical_rates=frozen_rates,
        )

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("orbit_representation", ParameterSpec.format_representation_name(self.orbit_representation)),
                ("weight_policy", self.weight_policy.name),
                ("debias_policy", self.debias_policy.name if self.debias_policy is not None else "None"),
                ("outlier_policy", self.outlier_policy.__class__.__name__ if self.outlier_policy is not None else "None"),
                ("has_prior", str(self.prior is not None)),
            ],
        )
