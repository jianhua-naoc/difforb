"""Immutable result objects for orbit determination: ResidualTable, OrbitPosterior, OrbitFit."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array
from jaxtyping import Bool, Float

from difforb.astrometry.data import ObsMode, ObservationData, ObservationTable
from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
from difforb.body.smallbody import Orbit, SmallBody
from difforb.core.constants import RAD_TO_ARCSEC
from difforb.core.state.frame import BCRS, Frame
from difforb.core.state.state import State
from difforb.core.time.timescale import TDBView, Time
from difforb.core.validate import normalize_scalar_bool, normalize_scalar_float
from difforb.dynamics.force_model import ForceModel
from difforb.ephemeris.generator import EphemerisGenerator
from difforb.integrator.base import NumericalIntegrator
from difforb.od.block import ObservationBlock
from difforb.od.initial_orbit import IODResult
from difforb.od.lm import EventCallback, LMHistory, LMSolution, LevenbergMarquardt
from difforb.od.params import ParameterSpec
from difforb.od.policies import BoundGaussianPrior, CarpinoOutlierPolicy, GaussianPrior
from difforb.od.predict import ObservationPredictor
from difforb.report.text import build_repr, format_count, format_float_array

if TYPE_CHECKING:
    from difforb.od.estimator import EpochStrategy, OrbitEstimator

jax.config.update("jax_enable_x64", True)

_VALID_STATUSES: frozenset[str] = frozenset(
    {"auto_inlier", "force_inlier", "auto_outlier", "force_outlier", "invalid"}
)

_RESIDUAL_EXTRA_COLUMNS: frozenset[str] = frozenset(
    {
        "status",
        "inlier",
        "residual_ra_arcsec",
        "residual_dec_arcsec",
        "ra_uncertainty_arcsec",
        "dec_uncertainty_arcsec",
        "residual_radar",
        "radar_uncertainty",
        "whitened_1",
        "whitened_2",
        "chi2",
    }
)


def _as_tdb_view(epoch: Time | TDBView, name: str) -> TDBView:
    if isinstance(epoch, TDBView):
        return epoch
    if isinstance(epoch, Time):
        return epoch.tdb()
    raise TypeError(f"`{name}` must be a Time or TDBView, got {type(epoch).__name__}.")


def _rms(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite * finite))) if finite.size > 0 else float("nan")


def _mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size > 0 else float("nan")


class ResidualTable(eqx.Module, ObservationTable):
    """Observation-aligned residual and Carpino ``chi2`` table.

    Inherits :class:`~difforb.astrometry.data.ObservationTable` so metadata
    properties, :meth:`select`, :meth:`drop`, :meth:`group_by`, and
    :meth:`to_dataframe` follow the exact same interface as
    :class:`~difforb.astrometry.data.ObservationData`, extended with 2x2
    outlier-status filtering (``auto_inlier``, ``force_inlier``,
    ``auto_outlier``, ``force_outlier``, plus ``invalid``) and ``chi2`` bounds.
    """

    observations: ObservationData = eqx.field(static=True)
    block: ObservationBlock
    residuals: Float[Array, "N 2"]
    whitened_residuals: Float[Array, "N 2"]
    chi2: Float[Array, "N"]
    inlier_mask: Bool[Array, "N"]
    force_outlier_mask: Bool[Array, "N"]
    force_inlier_mask: Bool[Array, "N"]
    optical_rates: Float[Array, "N_optical 2"]

    @property
    def _source_observations(self) -> ObservationData:
        return self.observations

    def _slice_by_indices(self, indices: np.ndarray) -> ResidualTable:
        opt_mask = np.isin(self.observations.optical.indices, indices)
        rad_mask = np.isin(self.observations.radar.indices, indices)
        block_mask = jnp.asarray(np.concatenate([opt_mask, rad_mask], axis=0), dtype=bool)
        sub_obs = ObservationData(
            name=self.observations.name,
            optical=self.observations.optical[opt_mask],
            radar=self.observations.radar[rad_mask],
        )
        return ResidualTable(
            observations=sub_obs,
            block=self.block.slice(opt_mask, rad_mask),
            residuals=self.residuals[block_mask],
            whitened_residuals=self.whitened_residuals[block_mask],
            chi2=self.chi2[block_mask],
            inlier_mask=self.inlier_mask[block_mask],
            force_outlier_mask=self.force_outlier_mask[block_mask],
            force_inlier_mask=self.force_inlier_mask[block_mask],
            optical_rates=self.optical_rates[jnp.asarray(opt_mask, dtype=bool)],
        )

    def _block_statuses(self) -> np.ndarray:
        """Return per-observation status labels in block (optical-then-radar) order."""
        valid = np.asarray(self.block.valid_mask, dtype=bool)
        inlier = np.asarray(self.inlier_mask, dtype=bool)
        force_out = np.asarray(self.force_outlier_mask, dtype=bool)
        force_in = np.asarray(self.force_inlier_mask, dtype=bool)
        statuses = np.full(self.block.num_observations, "auto_outlier", dtype=object)
        statuses[inlier] = "auto_inlier"
        statuses[inlier & force_in] = "force_inlier"
        statuses[force_out] = "force_outlier"
        statuses[~valid] = "invalid"
        return statuses

    @property
    def statuses(self) -> np.ndarray:
        """Return per-observation status labels aligned 1-to-1 with :attr:`indices`."""
        block_statuses = self._block_statuses()
        if block_statuses.size == 0:
            return block_statuses
        order = np.argsort(np.asarray(self.block.indices, dtype=int), kind="stable")
        return block_statuses[order]

    @property
    def inliers(self) -> ResidualTable:
        """Return observations used in the fit (``auto_inlier`` and ``force_inlier``)."""
        return self.select(inlier=True)

    @property
    def outliers(self) -> ResidualTable:
        """Return observations rejected automatically or manually (``auto_outlier`` and ``force_outlier``)."""
        return self.select(status=("auto_outlier", "force_outlier"))

    @property
    def auto_inliers(self) -> ResidualTable:
        """Return automatically kept observations (``status == "auto_inlier"``)."""
        return self.select(status="auto_inlier")

    @property
    def force_inliers(self) -> ResidualTable:
        """Return observations manually forced to remain in the fit (``status == "force_inlier"``)."""
        return self.select(status="force_inlier")

    @property
    def auto_outliers(self) -> ResidualTable:
        """Return automatically rejected observations (``status == "auto_outlier"``)."""
        return self.select(status="auto_outlier")

    @property
    def force_outliers(self) -> ResidualTable:
        """Return observations manually forced out of the fit (``status == "force_outlier"``)."""
        return self.select(status="force_outlier")

    @property
    def invalid(self) -> ResidualTable:
        """Return invalid observations lacking usable weights (``status == "invalid"``)."""
        return self.select(status="invalid")

    def _filter_extra_indices(
        self,
        indices: np.ndarray,
        *,
        status: str | Iterable[str] | None = None,
        inlier: bool | None = None,
        chi2_min: float | None = None,
        chi2_max: float | None = None,
    ) -> np.ndarray:
        """Filter ``indices`` further using residual-specific ``status``, ``inlier``, and ``chi2`` criteria."""
        allowed_statuses: tuple[str, ...] | None = None
        if status is not None:
            allowed_statuses = (status,) if isinstance(status, str) else tuple(str(s) for s in status)
            unknown_statuses = set(allowed_statuses) - _VALID_STATUSES
            if unknown_statuses:
                raise ValueError(
                    f"Unknown residual status {sorted(unknown_statuses)}; valid: {sorted(_VALID_STATUSES)}."
                )

        inlier_flag = normalize_scalar_bool("inlier", inlier) if inlier is not None else None
        lo = normalize_scalar_float("chi2_min", chi2_min) if chi2_min is not None else None
        hi = normalize_scalar_float("chi2_max", chi2_max) if chi2_max is not None else None
        if lo is not None and not math.isfinite(lo):
            raise ValueError(f"`chi2_min` must be finite, got {chi2_min!r}.")
        if hi is not None and not math.isfinite(hi):
            raise ValueError(f"`chi2_max` must be finite, got {chi2_max!r}.")

        if indices.size == 0 or (
            allowed_statuses is None and inlier_flag is None and lo is None and hi is None
        ):
            return indices

        block_ids = np.asarray(self.block.indices, dtype=int)
        mask = np.isin(block_ids, indices)
        if allowed_statuses is not None:
            mask &= np.isin(self._block_statuses(), allowed_statuses)
        if inlier_flag is not None:
            mask &= np.asarray(self.inlier_mask, dtype=bool) == inlier_flag
        if lo is not None or hi is not None:
            chi2_vals = np.asarray(self.chi2, dtype=float)
            mask &= np.isfinite(chi2_vals)
            if lo is not None:
                mask &= chi2_vals >= lo
            if hi is not None:
                mask &= chi2_vals <= hi
        return np.sort(block_ids[mask])

    def select(
        self,
        indices: int | Iterable[int] | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
        status: str | Iterable[str] | None = None,
        inlier: bool | None = None,
        chi2_min: float | None = None,
        chi2_max: float | None = None,
    ) -> ResidualTable:
        """Return a filtered :class:`ResidualTable` keeping observations matching all criteria (AND).

        Parameters
        ----------
        indices, kind, observatory, tx_observatory, date, before, after, catalog, mode
            Metadata selectors inherited from
            :meth:`~difforb.astrometry.data.ObservationTable.select`.
        status : str or iterable of str, optional
            One or more residual status labels from ``{"auto_inlier",
            "force_inlier", "auto_outlier", "force_outlier", "invalid"}``.
        inlier : bool, optional
            If ``True``, keep inliers (``auto_inlier`` and ``force_inlier``);
            if ``False``, keep non-inliers.
        chi2_min : float, optional
            Inclusive lower Carpino ``chi2`` bound (excludes non-finite values).
        chi2_max : float, optional
            Inclusive upper Carpino ``chi2`` bound (excludes non-finite values).

        Returns
        -------
        ResidualTable
            Filtered residual table preserving stable observation ``indices``.

        Raises
        ------
        ValueError
            If no selector is provided or any filter value is invalid.
        """
        return self._apply_filter(
            indices,
            invert=False,
            kind=kind,
            observatory=observatory,
            tx_observatory=tx_observatory,
            date=date,
            before=before,
            after=after,
            catalog=catalog,
            mode=mode,
            status=status,
            inlier=inlier,
            chi2_min=chi2_min,
            chi2_max=chi2_max,
        )

    def drop(
        self,
        indices: int | Iterable[int] | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
        status: str | Iterable[str] | None = None,
        inlier: bool | None = None,
        chi2_min: float | None = None,
        chi2_max: float | None = None,
    ) -> ResidualTable:
        """Return a :class:`ResidualTable` removing observations matching all criteria (AND).

        Accepts the exact same filter parameters as :meth:`select`.

        Returns
        -------
        ResidualTable
            Complement residual table preserving stable observation ``indices``.

        Raises
        ------
        ValueError
            If no selector is provided or any filter value is invalid.
        """
        return self._apply_filter(
            indices,
            invert=True,
            kind=kind,
            observatory=observatory,
            tx_observatory=tx_observatory,
            date=date,
            before=before,
            after=after,
            catalog=catalog,
            mode=mode,
            status=status,
            inlier=inlier,
            chi2_min=chi2_min,
            chi2_max=chi2_max,
        )

    def _available_group_columns(self) -> set[str]:
        return super()._available_group_columns() | _RESIDUAL_EXTRA_COLUMNS

    def to_dataframe(self, sort_by: str = "index") -> pd.DataFrame:
        """Convert this residual table to an observation-aligned pandas DataFrame.

        Parameters
        ----------
        sort_by : {"index", "time", "chi2", "group"}, default="index"
            Sort order of the returned DataFrame: ``"index"`` sorts by stable
            observation ``index``, ``"time"`` sorts chronologically by UT JD,
            ``"chi2"`` sorts descending by Carpino ``chi2``, and ``"group"``
            preserves optical-then-radar storage order.

        Returns
        -------
        pandas.DataFrame
            Observation metadata combined with ``status``, ``inlier``, raw and
            whitened residuals, effective sigmas, and Carpino ``chi2``.

        Raises
        ------
        ValueError
            If ``sort_by`` is not one of ``{"index", "time", "chi2", "group"}``.
        """
        frame = self.observations.to_dataframe(sort_by="group").copy()
        res = np.asarray(self.residuals, dtype=float)
        white = np.asarray(self.whitened_residuals, dtype=float)
        eff_cov = np.asarray(self.block.effective_covariance(self.optical_rates), dtype=float)
        sigmas = np.sqrt(np.maximum(np.diagonal(eff_cov, axis1=-2, axis2=-1), 0.0))
        is_opt = np.asarray(self.block.is_optical, dtype=bool)
        valid = np.asarray(self.block.valid_mask, dtype=bool)
        scale = float(RAD_TO_ARCSEC)

        frame["status"] = self._block_statuses()
        frame["inlier"] = np.asarray(self.inlier_mask, dtype=bool)
        frame["residual_ra_arcsec"] = np.where(is_opt, res[:, 0] * scale, np.nan)
        frame["residual_dec_arcsec"] = np.where(is_opt, res[:, 1] * scale, np.nan)
        frame["ra_uncertainty_arcsec"] = np.where(is_opt & valid, sigmas[:, 0] * scale, np.nan)
        frame["dec_uncertainty_arcsec"] = np.where(is_opt & valid, sigmas[:, 1] * scale, np.nan)
        frame["residual_radar"] = np.where(~is_opt, res[:, 0], np.nan)
        frame["radar_uncertainty"] = np.where((~is_opt) & valid, sigmas[:, 0], np.nan)
        frame["whitened_1"] = np.where(valid, white[:, 0], np.nan)
        frame["whitened_2"] = np.where(is_opt & valid, white[:, 1], np.nan)
        frame["chi2"] = np.asarray(self.chi2, dtype=float)

        if sort_by == "group":
            return frame.reset_index(drop=True)
        sort_cols = {"index": ("index", True), "time": ("t_ut_jd", True), "chi2": ("chi2", False)}
        if sort_by not in sort_cols:
            raise ValueError("`sort_by` must be one of {'index', 'time', 'chi2', 'group'}.")
        col, asc = sort_cols[sort_by]
        return frame.sort_values(col, ascending=asc, na_position="last", kind="stable").reset_index(drop=True)

    def _group_metric_columns(self, *, layout: str = "default") -> list[str]:
        base = [
            "num_observations",
            "num_inliers",
            "num_force_inliers",
            "num_force_outliers",
            "num_auto_outliers",
            "num_invalid",
        ]
        if layout == "tracklet":
            return [*base, "rms_ra_arcsec", "rms_dec_arcsec", "normalized_rms"]
        return [
            *base,
            "rms_ra_arcsec",
            "rms_dec_arcsec",
            "mean_ra_arcsec",
            "mean_dec_arcsec",
            "rms_delay_us",
            "mean_delay_us",
            "rms_doppler_hz",
            "mean_doppler_hz",
            "normalized_rms",
        ]

    def _aggregate_group(self, group_df: pd.DataFrame, *, layout: str = "default") -> dict[str, object]:
        used = group_df[group_df["inlier"]]
        w_vals = (
            np.concatenate([used["whitened_1"].to_numpy(), used["whitened_2"].dropna().to_numpy()])
            if len(used)
            else np.empty(0)
        )
        statuses = group_df["status"]
        base: dict[str, object] = {
            "num_observations": int(len(group_df)),
            "num_inliers": int(group_df["inlier"].sum()),
            "num_force_inliers": int((statuses == "force_inlier").sum()),
            "num_force_outliers": int((statuses == "force_outlier").sum()),
            "num_auto_outliers": int((statuses == "auto_outlier").sum()),
            "num_invalid": int((statuses == "invalid").sum()),
        }
        if layout == "tracklet":
            base.update(
                {
                    "rms_ra_arcsec": _rms(used["residual_ra_arcsec"].to_numpy(dtype=float)),
                    "rms_dec_arcsec": _rms(used["residual_dec_arcsec"].to_numpy(dtype=float)),
                    "normalized_rms": _rms(w_vals),
                }
            )
            return base

        is_opt = used["obs_type"] == "optical"
        ra = used.loc[is_opt, "residual_ra_arcsec"].to_numpy(dtype=float)
        dec = used.loc[is_opt, "residual_dec_arcsec"].to_numpy(dtype=float)
        has_radar_unit = "radar_unit" in used.columns
        rad_used = used.loc[~is_opt]
        delay = (
            rad_used.loc[rad_used["radar_unit"] == "us", "residual_radar"].to_numpy(dtype=float)
            if has_radar_unit
            else np.empty(0)
        )
        doppler = (
            rad_used.loc[rad_used["radar_unit"] == "Hz", "residual_radar"].to_numpy(dtype=float)
            if has_radar_unit
            else np.empty(0)
        )
        base.update(
            {
                "rms_ra_arcsec": _rms(ra),
                "rms_dec_arcsec": _rms(dec),
                "mean_ra_arcsec": _mean(ra),
                "mean_dec_arcsec": _mean(dec),
                "rms_delay_us": _rms(delay),
                "mean_delay_us": _mean(delay),
                "rms_doppler_hz": _rms(doppler),
                "mean_doppler_hz": _mean(doppler),
                "normalized_rms": _rms(w_vals),
            }
        )
        return base

    def summary_metrics(self) -> dict[str, int | float]:
        """Return headline RMS and mutually exclusive count metrics for this residual table."""
        is_opt = np.asarray(self.block.is_optical, dtype=bool)
        inlier = np.asarray(self.inlier_mask, dtype=bool)
        statuses = self._block_statuses()
        res = np.asarray(self.residuals, dtype=float)
        white = np.asarray(self.whitened_residuals, dtype=float)
        slot_mask = np.asarray(self.block.slot_mask, dtype=bool)

        opt_used = is_opt & inlier
        opt_arcsec = res[opt_used] * float(RAD_TO_ARCSEC) if np.any(opt_used) else np.empty((0, 2))
        delay_rms = doppler_rms = float("nan")
        if self.has_radar:
            rad = self.observations.radar
            rad_res = res[self.block.num_optical :, 0]
            rad_inlier = inlier[self.block.num_optical :]
            delay_rms = _rms(rad_res[rad_inlier & rad.is_delay])
            doppler_rms = _rms(rad_res[rad_inlier & rad.is_doppler])

        return {
            "num_observations": self.num_observations,
            "num_inliers": int(np.sum(inlier)),
            "num_auto_inliers": int(np.sum(statuses == "auto_inlier")),
            "num_force_inliers": int(np.sum(statuses == "force_inlier")),
            "num_auto_outliers": int(np.sum(statuses == "auto_outlier")),
            "num_force_outliers": int(np.sum(statuses == "force_outlier")),
            "num_invalid": int(np.sum(statuses == "invalid")),
            "normalized_rms": _rms(white[slot_mask & inlier[:, None]]),
            "optical_rms_arcsec": _rms(opt_arcsec),
            "optical_ra_rms_arcsec": _rms(opt_arcsec[:, 0]),
            "optical_dec_rms_arcsec": _rms(opt_arcsec[:, 1]),
            "delay_rms_us": delay_rms,
            "doppler_rms_hz": doppler_rms,
        }

    def __str__(self) -> str:
        df = self.to_dataframe(sort_by="index")
        if df.empty:
            return "(empty ResidualTable)"
        display_cols = (
            "index",
            "t_iso",
            "observatory",
            "obs_type",
            "status",
            "residual_ra_arcsec",
            "residual_dec_arcsec",
            "residual_radar",
            "chi2",
        )
        return df[[c for c in display_cols if c in df.columns]].to_string(index=False)

    def __repr__(self) -> str:
        m = self.summary_metrics()
        return build_repr(
            self.__class__.__name__,
            [
                ("inliers", format_count(m["num_inliers"], m["num_observations"])),
                ("force_inliers", str(m["num_force_inliers"]) if m["num_force_inliers"] else None),
                ("force_outliers", str(m["num_force_outliers"])),
                ("auto_outliers", str(m["num_auto_outliers"])),
                ("normalized_rms", format_float_array(m["normalized_rms"], precision=4, scientific=False, signed=False)),
            ],
        )


class OrbitPosterior(eqx.Module):
    """Pure-JAX differentiable log-posterior ready for BlackJAX, Optax, or ``vmap``."""

    predictor: ObservationPredictor
    block: ObservationBlock
    spec: ParameterSpec
    inlier_mask: Bool[Array, "N"]
    bound_prior: BoundGaussianPrior | None
    reference_parameters: Float[Array, "P"]
    transform_matrix: Float[Array, "P P"]
    whitened: bool = eqx.field(static=True)
    frozen_optical_rates: Float[Array, "N_optical 2"] | None

    @property
    def z0(self) -> Float[Array, "P"]:
        """Return starting coordinate vector (zeros when whitened, reference parameters otherwise)."""
        return jnp.zeros_like(self.reference_parameters) if self.whitened else self.reference_parameters

    @property
    def identity_mass_matrix(self) -> Float[Array, "P"]:
        """Return a unit diagonal inverse mass matrix aligned with ``z0``."""
        return jnp.ones_like(self.reference_parameters)

    def to_parameters(self, z: Float[Array, "... P"]) -> Float[Array, "... P"]:
        """Map coordinate vector ``z`` back to physical parameter space."""
        return self.reference_parameters + jnp.einsum("ij,...j->...i", self.transform_matrix, z) if self.whitened else z

    def log_likelihood(self, z: Float[Array, "P"]) -> Float[Array, ""]:
        """Evaluate the Gaussian observation log-likelihood at ``z``."""
        parameters = self.to_parameters(z)
        if self.frozen_optical_rates is not None:
            residuals, rates = self.predictor.residuals(parameters, self.spec), self.frozen_optical_rates
        else:
            residuals, rates = self.predictor.residuals_and_rates(parameters, self.spec, include_optical_rates=True)
        whitened_r, _, log_det = self.block.whiten(residuals, optical_rates=rates)
        active_r = jnp.where(self.inlier_mask[:, None], whitened_r, 0.0)
        return -0.5 * jnp.sum(active_r * active_r) - jnp.sum(jnp.where(self.inlier_mask, log_det, 0.0))

    def log_prior(self, z: Float[Array, "P"]) -> Float[Array, ""]:
        """Evaluate the Gaussian log-prior at ``z`` (``0.0`` if no prior is bound)."""
        return jnp.asarray(0.0, dtype=z.dtype) if self.bound_prior is None else self.bound_prior.log_prior(self.to_parameters(z))

    def _log_prob_primal(self, z: Float[Array, "P"]) -> Float[Array, ""]:
        return self.log_likelihood(z) + self.log_prior(z)

    def log_prob(self, z: Float[Array, "P"]) -> Float[Array, ""]:
        """Evaluate the unnormalized log-posterior with ``custom_vjp`` backed by ``jacfwd``."""
        @jax.custom_vjp
        def _eval(z_in: Float[Array, "P"]) -> Float[Array, ""]:
            return self._log_prob_primal(z_in)

        def _fwd(z_in: Float[Array, "P"]):
            def _primal_aux(x):
                val = self._log_prob_primal(x)
                return val, val
            grad_z, val = jax.jacfwd(_primal_aux, has_aux=True)(z_in)
            return val, grad_z

        _eval.defvjp(_fwd, lambda grad_z, cotangent: (cotangent * grad_z,))
        return _eval(z)

    def unpack(self, z_samples: Float[Array, "... P"]) -> tuple[SmallBody, ForceModel]:
        """Unpack a single sample ``(P,)`` or arbitrary batch ``(*B, P)`` into ``(SmallBody, ForceModel)``."""
        params = self.to_parameters(jnp.asarray(z_samples, dtype=jnp.float64))
        if params.ndim == 1:
            bcrs_state, force_model, _ = self.spec.unpack(params)
            return SmallBody.create(bcrs_state), force_model
        fn_state, fn_force = self.spec.unpack_bcrs_state, self.spec.unpack_force_model
        for _ in range(params.ndim - 1):
            fn_state, fn_force = jax.vmap(fn_state), jax.vmap(fn_force)
        return SmallBody.create(fn_state(params)), fn_force(params)

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("num_parameters", str(self.spec.num_parameters)),
                ("whitened", str(self.whitened)),
                ("has_prior", str(self.bound_prior is not None)),
            ],
        )


class OrbitFit(eqx.Module):
    """Immutable orbit-determination result.

    Stores the fitted orbital parameters, formal and posterior-scaled
    covariances, residual table, solver diagnostics, and the exact
    :class:`OrbitEstimator` configuration used to produce the fit.

    Attributes
    ----------
    estimator : OrbitEstimator
        Frozen copy of the estimator configuration used for this fit.
    observations : ObservationData
        Observation data supplied to the fit.
    spec : ParameterSpec
        Parameter layout mapping between packed vectors and physical objects.
    solution : LMSolution
        Raw Levenberg-Marquardt solver output.
    residuals : ResidualTable
        Per-observation residuals, status flags, and Carpino ``chi2`` values.
    iod_result : IODResult or None
        Initial orbit determination result if automatic IOD was invoked.
    """

    estimator: OrbitEstimator = eqx.field(static=True)
    observations: ObservationData = eqx.field(static=True)
    spec: ParameterSpec
    solution: LMSolution
    residuals: ResidualTable
    iod_result: IODResult | None = None

    @property
    def orbit(self) -> Orbit:
        """Return fitted orbit in ``spec.orbit_representation``."""
        return self.spec.unpack_orbit(self.solution.parameters)

    @property
    def bcrs_state(self) -> State:
        """Return fitted orbit in canonical ``BCRS`` coordinates."""
        return self.spec.unpack_bcrs_state(self.solution.parameters)

    @property
    def force_model(self) -> ForceModel:
        """Return ``ForceModel`` updated with all fitted non-gravitational parameters."""
        return self.spec.unpack_force_model(self.solution.parameters)

    @property
    def photocenter(self) -> PhotocenterCorrection:
        """Return ``PhotocenterCorrection`` updated with any fitted ``s0``."""
        return self.spec.unpack_photocenter(self.solution.parameters)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return ordered parameter names."""
        return self.spec.names

    @property
    def parameters(self) -> dict[str, float]:
        """Return fitted parameter values keyed by name."""
        return self.spec.to_dict(self.solution.parameters)

    @property
    def covariance(self) -> Float[Array, "P P"]:
        """Return formal (prior-weight) parameter covariance matrix."""
        return self.solution.covariance_prior

    @property
    def covariance_posterior(self) -> Float[Array, "P P"]:
        """Return posterior-scaled parameter covariance matrix."""
        return self.solution.covariance_posterior

    @property
    def uncertainties(self) -> dict[str, float]:
        """Return 1-sigma formal parameter uncertainties keyed by name."""
        return self.spec.to_dict(jnp.sqrt(jnp.maximum(jnp.diag(self.covariance), 0.0)))

    @property
    def normalized_rms(self) -> float:
        """Return normalized (whitened) residual RMS over active observations."""
        return float(self.solution.normalized_rms)

    @property
    def converged(self) -> bool:
        """Return ``True`` if Levenberg-Marquardt converged."""
        return bool(self.solution.history.converged)

    @property
    def history(self) -> LMHistory:
        """Return convergence and rank diagnostics."""
        return self.solution.history

    @property
    def force_outliers(self) -> frozenset[int]:
        """Return observation ``indices`` configured as ``force_outlier`` on the policy."""
        return frozenset() if self.estimator.outlier_policy is None else self.estimator.outlier_policy.force_outliers

    @property
    def force_inliers(self) -> frozenset[int]:
        """Return observation ``indices`` configured as ``force_inlier`` on the policy."""
        return frozenset() if self.estimator.outlier_policy is None else self.estimator.outlier_policy.force_inliers

    def small_body(self) -> SmallBody:
        """Build an unpropagated :class:`SmallBody` at the fitted canonical ``BCRS`` state."""
        return SmallBody.create(self.bcrs_state)

    def propagate(
        self, t_start: TDBView | Time, t_end: TDBView | Time, *, integrator: NumericalIntegrator | None = None,
    ) -> SmallBody:
        """Propagate the fitted orbit using the fitted ``force_model``.

        Parameters
        ----------
        t_start : Time or TDBView
            Start epoch of the propagation span.
        t_end : Time or TDBView
            End epoch of the propagation span.
        integrator : NumericalIntegrator, optional
            Optional numerical integrator override. Defaults to
            ``self.estimator.integrator``.

        Returns
        -------
        SmallBody
            Propagated small-body trajectory covering ``[t_start, t_end]``.
        """
        return self.small_body().propagate(
            _as_tdb_view(t_start, "t_start"),
            _as_tdb_view(t_end, "t_end"),
            self.force_model,
            integrator if integrator is not None else self.estimator.integrator,
            grid=False,
        )

    def state(
        self,
        tdb: Time | TDBView,
        frame: Frame = BCRS,
        *,
        integrator: NumericalIntegrator | None = None,
    ) -> State:
        """Return the fitted state propagated to ``tdb`` in ``frame``.

        Parameters
        ----------
        tdb : Time or TDBView
            Scalar or batched target epoch(s) (converted to ``TDB`` if a
            :class:`Time` is given).
        frame : Frame, default=``BCRS``
            Target output reference frame.
        integrator : NumericalIntegrator, optional
            Optional numerical integrator override. Defaults to
            ``self.estimator.integrator``.

        Returns
        -------
        State
            Propagated state evaluated at ``tdb`` in ``frame``.
        """
        target = _as_tdb_view(tdb, "tdb")
        state0 = self.bcrs_state
        if target.shape == ():
            delta = float((target.jd1 - state0.tdb.jd1) + (target.jd2 - state0.tdb.jd2))
            if abs(delta) <= 1e-9:
                return state0 if frame == BCRS else state0.to(frame, sun=self.spec.sun, earth=self.spec.earth)
            t_start, t_end = (state0.tdb, target) if delta >= 0.0 else (target, state0.tdb)
            return self.propagate(t_start, t_end, integrator=integrator).state(
                target, frame=frame, sun=self.spec.sun, earth=self.spec.earth,
            )

        target_jds = np.asarray(target.jd, dtype=float).reshape(-1)
        if target_jds.size == 0:
            return State(
                tdb=target,
                pos=jnp.empty((*target.shape, 3), dtype=jnp.float64),
                vel=jnp.empty((*target.shape, 3), dtype=jnp.float64),
                frame=frame,
            )
        fit_jd = float(state0.tdb.jd)
        jd_min = min(fit_jd, float(np.min(target_jds)))
        jd_max = max(fit_jd, float(np.max(target_jds)))
        if jd_max - jd_min <= 1e-9:
            jd_min -= 1e-6
            jd_max += 1e-6
        t_start = Time.from_tdb_jd(jd_min, 0.0).tdb()
        t_end = Time.from_tdb_jd(jd_max, 0.0).tdb()
        return self.propagate(t_start, t_end, integrator=integrator).state(
            target, frame=frame, sun=self.spec.sun, earth=self.spec.earth,
        )

    def ephemeris_generator(
        self, t_start: TDBView | Time, t_end: TDBView | Time, *, integrator: NumericalIntegrator | None = None,
    ) -> EphemerisGenerator:
        """Propagate the fitted orbit and return an :class:`EphemerisGenerator`.

        Parameters
        ----------
        t_start : Time or TDBView
            Start epoch of the dense ephemeris span.
        t_end : Time or TDBView
            End epoch of the dense ephemeris span.
        integrator : NumericalIntegrator, optional
            Optional numerical integrator override.

        Returns
        -------
        EphemerisGenerator
            Ephemeris generator backed by the fitted orbit and force model.
        """
        return EphemerisGenerator(
            self.propagate(t_start, t_end, integrator=integrator),
            sun=self.spec.sun,
            earth=self.spec.earth,
        )

    def prior(self, *, names: Iterable[str] | None = None, use_posterior_covariance: bool = False) -> GaussianPrior:
        """Convert this fitted solution (or a named parameter subset) into a :class:`GaussianPrior`.

        Parameters
        ----------
        names : iterable of str, optional
            Subset of fitted parameter names to marginalize into the prior.
            Defaults to all fitted parameters.
        use_posterior_covariance : bool, default=False
            If ``True``, use ``covariance_posterior`` instead of formal
            ``covariance``.

        Returns
        -------
        GaussianPrior
            Multivariate Gaussian prior centered on the fitted parameters.
        """
        cov = self.covariance_posterior if use_posterior_covariance else self.covariance
        if names is None:
            return GaussianPrior.from_covariance(self.solution.parameters, cov, names=self.spec.names)
        selected = tuple(names)
        idx = jnp.asarray([self.spec.index_of(name) for name in selected], dtype=jnp.int64)
        return GaussianPrior.from_covariance(self.solution.parameters[idx], cov[jnp.ix_(idx, idx)], names=selected)

    def posterior(self, *, whitened: bool = True, freeze_time_weights: bool = True) -> OrbitPosterior:
        """Export a pure-JAX differentiable :class:`OrbitPosterior` matching this fit.

        Parameters
        ----------
        whitened : bool, default=True
            If ``True``, parameterize the posterior in Cholesky-whitened
            coordinates centered on this fit.
        freeze_time_weights : bool, default=True
            If ``True``, freeze apparent optical rates at this fit when
            computing time-uncertainty covariance inflation.

        Returns
        -------
        OrbitPosterior
            Differentiable log-posterior compatible with JAX samplers.
        """
        return self.estimator.posterior(
            self.observations,
            self.spec.epoch,
            inlier_mask=self.residuals.inlier_mask,
            reference=self,
            whitened=whitened,
            freeze_time_weights_at=self if freeze_time_weights else None,
        )

    def evaluate(self, observations: ObservationData) -> ResidualTable:
        """Evaluate out-of-sample residuals and Carpino ``chi2`` on another dataset.

        Parameters
        ----------
        observations : ObservationData
            Observation dataset on which residuals are computed.

        Returns
        -------
        ResidualTable
            Per-observation residuals, whitened residuals, and Carpino ``chi2``.
        """
        block, predictor = self.estimator._build_inputs(
            observations, sun=self.spec.sun, earth=self.spec.earth,
        )
        jac, res, rates = predictor.jacobian_and_residuals(self.solution.parameters, self.spec)
        whitened_r, whitened_j, _ = block.whiten(res, jac, optical_rates=rates)
        zeros = jnp.zeros((block.num_observations,), dtype=bool)
        chi2 = CarpinoOutlierPolicy.compute_chi2(
            block, whitened_r, whitened_j, self.covariance, zeros,
        )
        return ResidualTable(
            observations=observations,
            block=block,
            residuals=res,
            whitened_residuals=whitened_r,
            chi2=chi2,
            inlier_mask=block.valid_mask,
            force_outlier_mask=zeros,
            force_inlier_mask=zeros,
            optical_rates=rates,
        )

    def refit(
        self,
        *,
        observations: ObservationData | None = None,
        initial_orbit: Orbit | None = None,
        method: LevenbergMarquardt | None = None,
        epoch: Time | TDBView | EpochStrategy = "keep",
        verbose: bool | EventCallback = False,
        device: jax.Device | None = None,
        **estimator_changes,
    ) -> OrbitFit:
        """Derive a new :class:`OrbitFit` by changing selected settings or observations.

        Warm-starts from the current fitted orbit, force model, and photocenter
        model unless overridden. Any keyword arguments matching fields of
        :class:`OrbitEstimator` are forwarded via ``estimator.replace(...)``.

        Parameters
        ----------
        observations : ObservationData, optional
            Replacement observation data. Defaults to ``self.observations``.
        initial_orbit : State or KepElement, optional
            Replacement initial orbit. Defaults to ``self.orbit``.
        method : LevenbergMarquardt, optional
            Optional nonlinear least-squares solver override.
        epoch : Time or TDBView or {"keep", "arc_midpoint", "weighted_mean"}, default="keep"
            Target TDB reference epoch for the refitted state and covariance.
        verbose : bool or callable, default=False
            Progress logging flag or custom event callback.
        device : jax.Device, optional
            Optional JAX device for solver execution.
        **estimator_changes
            Field overrides applied to ``self.estimator`` (e.g.,
            ``force_model=...``, ``debias_policy=...``, ``outlier_policy=...``,
            ``prior=...``).

        Returns
        -------
        OrbitFit
            Newly fitted solution.
        """
        warm: dict[str, object] = {}
        if "force_model" not in estimator_changes:
            warm["force_model"] = self.force_model
        if "photocenter" not in estimator_changes and self.estimator.photocenter is not None:
            warm["photocenter"] = self.photocenter
        merged = {**warm, **estimator_changes}
        updated_est = self.estimator.replace(**merged) if merged else self.estimator
        return updated_est.fit(
            observations if observations is not None else self.observations,
            initial_orbit if initial_orbit is not None else self.orbit,
            method=method,
            epoch=epoch,
            verbose=verbose,
            device=device,
        )

    def report(self) -> str:
        """Return a readable plain-text summary of the orbit fit."""
        m = self.residuals.summary_metrics()
        detail_parts = [
            f"{m['num_force_inliers']} force_inliers",
            f"{m['num_force_outliers']} force_outliers",
            f"{m['num_auto_outliers']} auto_outliers",
        ]
        if m["num_invalid"] > 0:
            detail_parts.append(f"{m['num_invalid']} invalid")
        lines = [
            f"OrbitFit ({self.observations.name or 'unnamed'})",
            (
                f"  Status:         {'CONVERGED' if self.converged else 'NOT CONVERGED'} "
                f"({self.history.termination_reason}, {int(self.history.steps)} LM steps, "
                f"{int(self.history.outlier_iterations)} outlier iters)"
            ),
            f"  Epoch (TDB JD): {float(self.spec.epoch.jd):.6f}  |  Representation: {self.spec.representation_name}",
            f"  Observations:   {m['num_inliers']}/{m['num_observations']} inliers ({', '.join(detail_parts)})",
            f"  Normalized RMS: {m['normalized_rms']:.4f}",
        ]
        if np.isfinite(m["optical_rms_arcsec"]):
            lines.append(
                f"  Optical RMS:    {m['optical_rms_arcsec']:.3f}\" "
                f"(RA*cosd={m['optical_ra_rms_arcsec']:.3f}\", Dec={m['optical_dec_rms_arcsec']:.3f}\")"
            )
        rad_parts = []
        if np.isfinite(m["delay_rms_us"]):
            rad_parts.append(f"delay={m['delay_rms_us']:.3f} us")
        if np.isfinite(m["doppler_rms_hz"]):
            rad_parts.append(f"Doppler={m['doppler_rms_hz']:.3f} Hz")
        if rad_parts:
            lines.append(f"  Radar RMS:      {', '.join(rad_parts)}")

        lines.append("  Parameters (value +/- 1-sigma):")
        values, sigmas, extra_set = self.parameters, self.uncertainties, set(self.spec.extra_names)
        for name in self.parameter_names:
            val, sig = values[name], sigmas[name]
            has_snr = name in extra_set and np.isfinite(val) and np.isfinite(sig) and sig > 0.0
            snr = f"  (SNR={abs(val) / sig:.1f})" if has_snr else ""
            lines.append(f"    {name:<16s} = {val:+.12e} +/- {sig:.4e}{snr}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()

    def __repr__(self) -> str:
        m = self.residuals.summary_metrics()
        return build_repr(
            self.__class__.__name__,
            [
                ("name", repr(self.observations.name) if self.observations.name else None),
                ("converged", str(self.converged)),
                ("inliers", format_count(m["num_inliers"], m["num_observations"])),
                ("normalized_rms", format_float_array(self.normalized_rms, precision=4, scientific=False, signed=False)),
            ],
        )
