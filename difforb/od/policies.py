"""Immutable outlier policies and Gaussian priors for orbit determination."""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from functools import partial
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import ArrayLike, Bool, Float

from difforb.core.validate import (
    normalize_index_tuple,
    normalize_scalar_bool,
    normalize_scalar_float,
    normalize_scalar_int,
)
from difforb.od.block import ObservationBlock
from difforb.od.params import ParameterSpec
from difforb.report.text import build_repr, format_float_array

jax.config.update("jax_enable_x64", True)


def _index_set(name: str, indices: int | Iterable[int]) -> frozenset[int]:
    return frozenset(normalize_index_tuple(name, indices))


class OutlierPolicy(eqx.Module, ABC):
    """Protocol for immutable observation outlier-handling policies."""

    force_outliers: frozenset[int] = eqx.field(static=True)
    force_inliers: frozenset[int] = eqx.field(static=True)
    max_iters: int = eqx.field(static=True)
    enable_auto: bool = eqx.field(static=True)

    def _with_manual(self, force_outliers: frozenset[int], force_inliers: frozenset[int]) -> Self:
        return dataclasses.replace(self, force_outliers=force_outliers, force_inliers=force_inliers)

    def force_outlier(self, indices: int | Iterable[int]) -> Self:
        """Return a new policy forcing ``indices`` out of the fit as ``force_outlier``.

        Any overlapping indices currently in ``force_inliers`` are moved to
        ``force_outliers``.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to mark as ``force_outlier``.

        Returns
        -------
        Self
            Updated immutable policy.
        """
        target = _index_set("indices", indices)
        return self._with_manual(self.force_outliers | target, self.force_inliers - target)

    def force_inlier(self, indices: int | Iterable[int]) -> Self:
        """Return a new policy protecting ``indices`` in the fit as ``force_inlier``.

        Any overlapping indices currently in ``force_outliers`` are moved to
        ``force_inliers``.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to mark as ``force_inlier``.

        Returns
        -------
        Self
            Updated immutable policy.
        """
        target = _index_set("indices", indices)
        return self._with_manual(self.force_outliers - target, self.force_inliers | target)

    def restore(self, indices: int | Iterable[int]) -> Self:
        """Return a new policy returning ``indices`` to automatic outlier handling.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices whose manual override should be cleared.

        Returns
        -------
        Self
            Updated immutable policy.
        """
        target = _index_set("indices", indices)
        return self._with_manual(self.force_outliers - target, self.force_inliers - target)

    def clear(self) -> Self:
        """Return a new policy with all manual overrides cleared."""
        return self._with_manual(frozenset(), frozenset())

    def with_overrides(
        self,
        *,
        force_outliers: int | Iterable[int] | None = None,
        force_inliers: int | Iterable[int] | None = None,
    ) -> Self:
        """Apply optional one-shot ``force_outliers`` / ``force_inliers`` overrides.

        Parameters
        ----------
        force_outliers : int or iterable of int, optional
            Observation indices to add to ``force_outliers``.
        force_inliers : int or iterable of int, optional
            Observation indices to add to ``force_inliers``.

        Returns
        -------
        Self
            Updated immutable policy.

        Raises
        ------
        ValueError
            If the same index appears in both ``force_outliers`` and
            ``force_inliers`` within this call.
        """
        out_set = _index_set("force_outliers", force_outliers) if force_outliers is not None else frozenset()
        in_set = _index_set("force_inliers", force_inliers) if force_inliers is not None else frozenset()
        if out_set & in_set:
            raise ValueError(
                f"Observation indices cannot be in both `force_outliers` and `force_inliers`: {sorted(out_set & in_set)}."
            )
        policy = self
        if out_set:
            policy = policy.force_outlier(out_set)
        if in_set:
            policy = policy.force_inlier(in_set)
        return policy

    def manual_masks(self, block: ObservationBlock) -> tuple[Bool[Array, "N"], Bool[Array, "N"]]:
        """Return ``(force_outlier_mask, force_inlier_mask)`` aligned with ``block``."""
        return block.mask_from_indices(self.force_outliers), block.mask_from_indices(self.force_inliers)

    def initial_inlier_mask(self, block: ObservationBlock) -> Bool[Array, "N"]:
        """Return initial inlier mask honoring manual overrides and observation validity."""
        force_outlier_mask, _ = self.manual_masks(block)
        return (~force_outlier_mask) & block.valid_mask

    @abstractmethod
    def update_inlier_mask(
        self,
        block: ObservationBlock,
        current_inlier_mask: Bool[Array, "N"],
        whitened_residuals: Float[Array, "N 2"],
        whitened_jacobian: Float[Array, "N 2 P"],
        parameter_covariance: Float[Array, "P P"],
        *,
        chi2: Float[Array, "N"] | None = None,
    ) -> Bool[Array, "N"]:
        """Return the updated observation-level inlier mask for one outer iteration."""


class CarpinoOutlierPolicy(OutlierPolicy):
    """Immutable Carpino et al. (2003) ``chi2`` hysteretic outlier rejection policy.

    Applies separate rejection and recovery thresholds to 2D optical and 1D
    radar observations, with progressive rejection scaling and optional manual
    ``force_outliers`` and ``force_inliers`` overrides.

    Parameters
    ----------
    chi2_reject_2d : float, default=8.0
        Base rejection threshold for 2D optical observations.
    chi2_recover_2d : float, default=7.0
        Recovery threshold for previously rejected 2D optical observations.
    chi2_reject_1d : float, default=6.0
        Base rejection threshold for 1D radar observations.
    chi2_recover_1d : float, default=5.0
        Recovery threshold for previously rejected 1D radar observations.
    progressive_alpha : float, default=0.25
        Fraction of the current maximum inlier ``chi2`` used as a progressive
        rejection floor in ``[0, 1]``.
    max_iters : int, default=10
        Maximum number of outer outlier-rejection iterations.
    enable_auto : bool, default=True
        Enable automatic Carpino rejection and recovery. If ``False``, only
        manual ``force_outliers`` and ``force_inliers`` are applied.
    force_outliers : int or iterable of int, default=()
        Observation ``indices`` forced out of the fit (``force_outlier``).
    force_inliers : int or iterable of int, default=()
        Observation ``indices`` forced to remain in the fit (``force_inlier``,
        disjoint from ``force_outliers``).
    """

    chi2_reject_2d: Float[Array, ""]
    chi2_recover_2d: Float[Array, ""]
    chi2_reject_1d: Float[Array, ""]
    chi2_recover_1d: Float[Array, ""]
    progressive_alpha: Float[Array, ""]

    def __init__(
        self,
        chi2_reject_2d: Float[ArrayLike, ""] = 8.0,
        chi2_recover_2d: Float[ArrayLike, ""] = 7.0,
        chi2_reject_1d: Float[ArrayLike, ""] = 6.0,
        chi2_recover_1d: Float[ArrayLike, ""] = 5.0,
        progressive_alpha: Float[ArrayLike, ""] = 0.25,
        *,
        max_iters: int = 10,
        enable_auto: bool = True,
        force_outliers: int | Iterable[int] = (),
        force_inliers: int | Iterable[int] = (),
    ) -> None:
        vals = {
            "chi2_reject_2d": normalize_scalar_float("chi2_reject_2d", chi2_reject_2d),
            "chi2_recover_2d": normalize_scalar_float("chi2_recover_2d", chi2_recover_2d),
            "chi2_reject_1d": normalize_scalar_float("chi2_reject_1d", chi2_reject_1d),
            "chi2_recover_1d": normalize_scalar_float("chi2_recover_1d", chi2_recover_1d),
            "progressive_alpha": normalize_scalar_float("progressive_alpha", progressive_alpha),
        }
        for label, v in vals.items():
            if not math.isfinite(v):
                raise ValueError(f"`{label}` must be finite, got {v}.")
        if vals["chi2_recover_2d"] < 0.0 or vals["chi2_reject_2d"] < vals["chi2_recover_2d"]:
            raise ValueError("Expected chi2_reject_2d >= chi2_recover_2d >= 0.")
        if vals["chi2_recover_1d"] < 0.0 or vals["chi2_reject_1d"] < vals["chi2_recover_1d"]:
            raise ValueError("Expected chi2_reject_1d >= chi2_recover_1d >= 0.")
        if not (0.0 <= vals["progressive_alpha"] <= 1.0):
            raise ValueError(f"`progressive_alpha` must be in [0, 1], got {vals['progressive_alpha']}.")

        resolved_max_iters = normalize_scalar_int("max_iters", max_iters)
        if resolved_max_iters < 0:
            raise ValueError(f"`max_iters` must be non-negative, got {resolved_max_iters}.")
        out_set = _index_set("force_outliers", force_outliers)
        in_set = _index_set("force_inliers", force_inliers)
        if out_set & in_set:
            raise ValueError(
                f"`force_outliers` and `force_inliers` must be disjoint: {sorted(out_set & in_set)}."
            )

        self.chi2_reject_2d = jnp.asarray(vals["chi2_reject_2d"], dtype=jnp.float64)
        self.chi2_recover_2d = jnp.asarray(vals["chi2_recover_2d"], dtype=jnp.float64)
        self.chi2_reject_1d = jnp.asarray(vals["chi2_reject_1d"], dtype=jnp.float64)
        self.chi2_recover_1d = jnp.asarray(vals["chi2_recover_1d"], dtype=jnp.float64)
        self.progressive_alpha = jnp.asarray(vals["progressive_alpha"], dtype=jnp.float64)
        self.max_iters = resolved_max_iters
        self.enable_auto = normalize_scalar_bool("enable_auto", enable_auto)
        self.force_outliers = out_set
        self.force_inliers = in_set

    @staticmethod
    def compute_chi2(
        block: ObservationBlock,
        whitened_residuals: Float[Array, "N 2"],
        whitened_jacobian: Float[Array, "N 2 P"],
        parameter_covariance: Float[Array, "P P"],
        inlier_mask: Bool[Array, "N"],
    ) -> Float[Array, "N"]:
        """Compute exact Carpino et al. (2003) per-observation ``chi2`` for all observations."""
        hat = jnp.einsum("nip,pq,njq->nij", whitened_jacobian, parameter_covariance, whitened_jacobian)
        sign = jnp.where(inlier_mask, 1.0, -1.0)
        mat = jnp.eye(2, dtype=whitened_residuals.dtype) - sign[:, None, None] * hat
        m00, m01, m10, m11 = mat[:, 0, 0], mat[:, 0, 1], mat[:, 1, 0], mat[:, 1, 1]
        det = m00 * m11 - m01 * m10
        positive_def = (m00 > 0.0) & (det > 0.0)
        safe_det = jnp.where(positive_def, det, 1.0)
        e0, e1 = whitened_residuals[:, 0], whitened_residuals[:, 1]
        chi2 = (e0 * (m11 * e0 - m01 * e1) + e1 * (-m10 * e0 + m00 * e1)) / safe_det
        return jnp.where(block.valid_mask & positive_def, chi2, jnp.nan)

    @staticmethod
    def _update_group(
        group_mask: Bool[Array, "N"],
        current_inlier_mask: Bool[Array, "N"],
        chi2: Float[Array, "N"],
        chi2_reject: Float[Array, ""],
        chi2_recover: Float[Array, ""],
        progressive_alpha: Float[Array, ""],
    ) -> Bool[Array, "N"]:
        in_group = group_mask & current_inlier_mask
        finite = jnp.isfinite(chi2)
        n_selected = jnp.sum(in_group, dtype=jnp.float64)
        # Overflow-safe form of 400 / 1.2^n_selected (avoids inf for n >= 3894)
        fudge = 400.0 * jnp.exp(-n_selected * jnp.log(1.2))
        chi2_max = jnp.max(jnp.where(in_group & finite, chi2, -jnp.inf), initial=0.0)
        threshold = jnp.maximum(chi2_reject + fudge, progressive_alpha * chi2_max)
        reject = in_group & finite & (chi2 >= threshold)
        recover = group_mask & (~current_inlier_mask) & finite & (chi2 < chi2_recover)
        return (current_inlier_mask & (~reject)) | recover

    def update_inlier_mask(
        self,
        block: ObservationBlock,
        current_inlier_mask: Bool[Array, "N"],
        whitened_residuals: Float[Array, "N 2"],
        whitened_jacobian: Float[Array, "N 2 P"],
        parameter_covariance: Float[Array, "P P"],
        *,
        chi2: Float[Array, "N"] | None = None,
    ) -> Bool[Array, "N"]:
        """Apply one vectorized Carpino 2D/1D hysteretic rejection-recovery update."""
        force_outlier_mask, force_inlier_mask = self.manual_masks(block)
        if not self.enable_auto:
            return (current_inlier_mask | force_inlier_mask) & (~force_outlier_mask) & block.valid_mask

        resolved_chi2 = (
            chi2
            if chi2 is not None
            else self.compute_chi2(block, whitened_residuals, whitened_jacobian, parameter_covariance, current_inlier_mask)
        )
        opt_mask = block.is_optical
        upd_opt = self._update_group(
            opt_mask, current_inlier_mask, resolved_chi2, self.chi2_reject_2d, self.chi2_recover_2d, self.progressive_alpha,
        )
        upd_rad = self._update_group(
            ~opt_mask, current_inlier_mask, resolved_chi2, self.chi2_reject_1d, self.chi2_recover_1d, self.progressive_alpha,
        )
        return (jnp.where(opt_mask, upd_opt, upd_rad) | force_inlier_mask) & (~force_outlier_mask) & block.valid_mask

    def __repr__(self) -> str:
        fmt = partial(format_float_array, precision=2, scientific=False, signed=False)
        return build_repr(
            self.__class__.__name__,
            [
                ("chi2_reject_2d", fmt(self.chi2_reject_2d)),
                ("chi2_recover_2d", fmt(self.chi2_recover_2d)),
                ("chi2_reject_1d", fmt(self.chi2_reject_1d)),
                ("chi2_recover_1d", fmt(self.chi2_recover_1d)),
                ("enable_auto", str(self.enable_auto)),
                ("num_force_outliers", str(len(self.force_outliers)) if self.force_outliers else None),
                ("num_force_inliers", str(len(self.force_inliers)) if self.force_inliers else None),
            ],
        )


class BoundGaussianPrior(eqx.Module):
    """Parameter-spec-bound Gaussian prior ready for JAX LM and log-posterior evaluation."""

    indices: tuple[int, ...] = eqx.field(static=True)
    mean: Float[Array, "M"]
    inv_cholesky: Float[Array, "M M"]
    num_parameters: int = eqx.field(static=True)

    @property
    def num_constraints(self) -> int:
        """Return number of scalar prior constraint rows."""
        return len(self.indices)

    def whitened_residual_and_jacobian(
        self, parameters: Float[Array, "P"],
    ) -> tuple[Float[Array, "M"], Float[Array, "M P"]]:
        """Return whitened prior residual ``L^{-1}(mean - theta_sub)`` and Jacobian ``-L^{-1}``."""
        idx = jnp.asarray(self.indices, dtype=jnp.int64)
        residual = self.inv_cholesky @ (self.mean - parameters[idx])
        jacobian = jnp.zeros((self.num_constraints, self.num_parameters), dtype=parameters.dtype)
        jacobian = jacobian.at[:, idx].set(-self.inv_cholesky)
        return residual, jacobian

    def log_prior(self, parameters: Float[Array, "P"]) -> Float[Array, ""]:
        """Evaluate Gaussian log-prior up to an additive constant."""
        whitened = self.inv_cholesky @ (parameters[jnp.asarray(self.indices, dtype=jnp.int64)] - self.mean)
        return -0.5 * jnp.sum(whitened * whitened)

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_constraints", str(self.num_constraints)), ("indices", repr(self.indices))],
        )


class GaussianPrior(eqx.Module):
    """Gaussian prior over named parameters or a full parameter vector.

    Construct either an independent diagonal prior via
    ``GaussianPrior(parameters={name: (mean, sigma), ...})`` or a correlated
    multivariate prior via ``GaussianPrior(mean=..., covariance=..., names=...)``
    or :meth:`from_covariance`.

    Parameters
    ----------
    parameters : Mapping[str, tuple[float, float]], optional
        Mapping from parameter names to ``(mean, sigma)`` pairs for an
        independent diagonal Gaussian prior. Mutually exclusive with ``mean``
        and ``covariance``.
    mean : array-like, shape (M,), optional
        Prior mean vector for a multivariate Gaussian prior.
    covariance : array-like, shape (M, M), optional
        Symmetric positive-definite prior covariance matrix.
    names : iterable of str, optional
        Parameter names corresponding to ``mean`` and ``covariance``. If
        omitted, the prior applies to the full parameter vector in order.
    """

    mean: Float[Array, "M"]
    covariance: Float[Array, "M M"]
    names: tuple[str, ...] | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        parameters: Mapping[str, tuple[float, float]] | None = None,
        mean: Float[ArrayLike, "M"] | None = None,
        covariance: Float[ArrayLike, "M M"] | None = None,
        names: Iterable[str] | None = None,
    ) -> None:
        if parameters is not None:
            if mean is not None or covariance is not None or names is not None:
                raise ValueError("Pass either `parameters={name: (mean, sigma)}` or `mean`/`covariance`, not both.")
            if not parameters:
                raise ValueError("`parameters` must not be empty.")
            means, variances = [], []
            for name, pair in parameters.items():
                pair_t = tuple(pair)
                if len(pair_t) != 2:
                    raise ValueError(f"Prior for {name!r} must be a (mean, sigma) pair.")
                mu, sigma = float(pair_t[0]), float(pair_t[1])
                if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0.0:
                    raise ValueError(f"Prior for {name!r} requires finite mean and positive finite sigma.")
                means.append(mu)
                variances.append(sigma * sigma)
            self.mean = jnp.asarray(means, dtype=jnp.float64)
            self.covariance = jnp.diag(jnp.asarray(variances, dtype=jnp.float64))
            self.names = tuple(parameters.keys())
            return

        if mean is None or covariance is None:
            raise ValueError("Provide either `parameters` or both `mean` and `covariance`.")
        mean_arr = np.asarray(mean, dtype=np.float64)
        cov_arr = np.asarray(covariance, dtype=np.float64)
        if mean_arr.ndim != 1 or mean_arr.shape[0] == 0:
            raise ValueError(f"`mean` must be a non-empty 1D array, got shape {mean_arr.shape}.")
        if cov_arr.shape != (mean_arr.shape[0], mean_arr.shape[0]):
            raise ValueError(f"`covariance` must have shape {(mean_arr.shape[0], mean_arr.shape[0])}, got {cov_arr.shape}.")
        if not (np.all(np.isfinite(mean_arr)) and np.all(np.isfinite(cov_arr))):
            raise ValueError("`mean` and `covariance` must contain only finite values.")
        if not np.allclose(cov_arr, cov_arr.T, rtol=1e-10, atol=1e-15):
            raise ValueError("`covariance` must be symmetric.")

        resolved_names = tuple(names) if names is not None else None
        if resolved_names is not None and (
            len(resolved_names) != mean_arr.shape[0] or len(set(resolved_names)) != len(resolved_names)
        ):
            raise ValueError("`names` must contain unique names matching `mean` length.")

        self.mean = jnp.asarray(mean_arr, dtype=jnp.float64)
        self.covariance = jnp.asarray(0.5 * (cov_arr + cov_arr.T), dtype=jnp.float64)
        self.names = resolved_names

    @classmethod
    def from_covariance(
        cls, mean: Float[ArrayLike, "M"], covariance: Float[ArrayLike, "M M"], *, names: Iterable[str] | None = None,
    ) -> "GaussianPrior":
        """Build a multivariate Gaussian prior from mean and covariance."""
        return cls(mean=mean, covariance=covariance, names=names)

    def bind(self, spec: ParameterSpec) -> BoundGaussianPrior:
        """Bind this prior to a concrete :class:`ParameterSpec`."""
        if self.names is None:
            if self.mean.shape[0] != spec.num_parameters:
                raise ValueError(f"Unnamed GaussianPrior has dimension {self.mean.shape[0]}, expected {spec.num_parameters}.")
            indices = tuple(range(spec.num_parameters))
        else:
            indices = tuple(spec.index_of(name) for name in self.names)

        lower = jnp.linalg.cholesky(self.covariance)
        if not bool(jnp.all(jnp.isfinite(lower))):
            raise ValueError("`GaussianPrior.covariance` must be strictly symmetric positive definite.")
        inv_cholesky = jax.scipy.linalg.solve_triangular(
            lower, jnp.eye(self.mean.shape[0], dtype=jnp.float64), lower=True,
        )
        return BoundGaussianPrior(
            indices=indices, mean=self.mean, inv_cholesky=inv_cholesky, num_parameters=spec.num_parameters,
        )

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_constraints", str(self.mean.shape[0])), ("names", repr(self.names) if self.names is not None else None)],
        )
