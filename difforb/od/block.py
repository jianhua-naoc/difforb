"""Unified (N, 2) Block-Cholesky observation representation."""

from __future__ import annotations

from collections.abc import Iterable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from difforb.astrometry.data import ObservationData
from difforb.astrometry.weight import WeightResult
from difforb.core.constants import DAY_S
from difforb.core.validate import normalize_index_tuple
from difforb.report.text import build_repr

jax.config.update("jax_enable_x64", True)


class ObservationBlock(eqx.Module):
    """Unified 2-slot Cholesky representation for mixed optical and radar observations."""

    indices: Int[Array, "N"]
    is_optical: Bool[Array, "N"]
    slot_mask: Bool[Array, "N 2"]
    base_covariance: Float[Array, "N 2 2"]
    time_sigma_days: Float[Array, "N"]
    valid_mask: Bool[Array, "N"]
    num_optical: int = eqx.field(static=True)
    num_radar: int = eqx.field(static=True)

    @property
    def num_observations(self) -> int:
        """Return total number of observations in the block."""
        return self.num_optical + self.num_radar

    def active_component_count(self, inlier_mask: Bool[Array, "N"]) -> Float[Array, ""]:
        """Return the number of active scalar residual components under ``inlier_mask``."""
        return jnp.sum(self.slot_mask & inlier_mask[:, None], dtype=jnp.float64)

    @classmethod
    def from_weights(cls, observations: ObservationData, weight_result: WeightResult) -> ObservationBlock:
        """Build an :class:`ObservationBlock` from observations and resolved weights."""
        num_opt, num_rad = observations.num_optical, observations.num_radar
        num_obs = num_opt + num_rad

        indices = np.concatenate(
            [np.asarray(observations.optical.indices, dtype=int), np.asarray(observations.radar.indices, dtype=int)]
        )
        is_optical = np.arange(num_obs) < num_opt
        slot_mask = np.column_stack([np.ones(num_obs, dtype=bool), is_optical])
        base_cov = np.broadcast_to(np.eye(2, dtype=np.float64), (num_obs, 2, 2)).copy()
        valid_mask = np.ones(num_obs, dtype=bool)
        time_sigma_days = np.zeros(num_obs, dtype=np.float64)

        if num_opt > 0:
            sig = np.asarray(weight_result.optical_uncertainties, dtype=np.float64)
            corr = np.asarray(weight_result.optical_correlations, dtype=np.float64)
            val = np.asarray(observations.optical.values, dtype=np.float64)
            opt_valid = (
                np.all(np.isfinite(sig) & (sig > 0.0), axis=1)
                & np.isfinite(corr)
                & (np.abs(corr) < 1.0)
                & np.all(np.isfinite(val), axis=1)
            )
            valid_mask[:num_opt] = opt_valid
            sx = np.where(opt_valid, sig[:, 0], 1.0)
            sy = np.where(opt_valid, sig[:, 1], 1.0)
            cxy = np.where(opt_valid, corr, 0.0) * sx * sy
            base_cov[:num_opt, 0, 0], base_cov[:num_opt, 1, 1] = sx * sx, sy * sy
            base_cov[:num_opt, 0, 1] = base_cov[:num_opt, 1, 0] = cxy

            raw_time = np.asarray(weight_result.optical_time_uncertainties, dtype=np.float64)
            time_sigma_days[:num_opt] = np.where(
                np.isfinite(raw_time) & (raw_time > 0.0) & opt_valid, raw_time / float(DAY_S), 0.0,
            )

        if num_rad > 0:
            rad_sig = np.asarray(weight_result.radar_uncertainties, dtype=np.float64)
            rad_valid = np.isfinite(rad_sig) & (rad_sig > 0.0) & np.isfinite(np.asarray(observations.radar.values, dtype=np.float64))
            valid_mask[num_opt:] = rad_valid
            safe_rad = np.where(rad_valid, rad_sig, 1.0)
            base_cov[num_opt:, 0, 0] = safe_rad * safe_rad

        return cls(
            indices=jnp.asarray(indices, dtype=jnp.int64),
            is_optical=jnp.asarray(is_optical, dtype=bool),
            slot_mask=jnp.asarray(slot_mask, dtype=bool),
            base_covariance=jnp.asarray(base_cov, dtype=jnp.float64),
            time_sigma_days=jnp.asarray(time_sigma_days, dtype=jnp.float64),
            valid_mask=jnp.asarray(valid_mask, dtype=bool),
            num_optical=num_opt,
            num_radar=num_rad,
        )

    def slice(
        self,
        optical_mask: Bool[np.ndarray, "N_optical"],
        radar_mask: Bool[np.ndarray, "N_radar"],
    ) -> ObservationBlock:
        """Return a sliced block keeping optical and radar entries selected by boolean masks."""
        opt_m = np.asarray(optical_mask, dtype=bool)
        rad_m = np.asarray(radar_mask, dtype=bool)
        if opt_m.shape != (self.num_optical,) or rad_m.shape != (self.num_radar,):
            raise ValueError(
                f"Masks must match (num_optical={self.num_optical}, num_radar={self.num_radar}), "
                f"got ({opt_m.shape}, {rad_m.shape})."
            )
        block_mask = jnp.asarray(np.concatenate([opt_m, rad_m], axis=0), dtype=bool)
        return ObservationBlock(
            indices=self.indices[block_mask],
            is_optical=self.is_optical[block_mask],
            slot_mask=self.slot_mask[block_mask],
            base_covariance=self.base_covariance[block_mask],
            time_sigma_days=self.time_sigma_days[block_mask],
            valid_mask=self.valid_mask[block_mask],
            num_optical=int(np.sum(opt_m)),
            num_radar=int(np.sum(rad_m)),
        )

    def mask_from_indices(self, indices: int | Iterable[int]) -> Bool[Array, "N"]:
        """Convert scalar or iterable observation ``indices`` to a block-aligned boolean mask."""
        index_tuple = normalize_index_tuple("indices", indices)
        if not index_tuple:
            return jnp.zeros((self.num_observations,), dtype=bool)
        return jnp.isin(self.indices, jnp.asarray(index_tuple, dtype=self.indices.dtype))

    def effective_covariance(
        self,
        optical_rates: Float[Array, "N_optical 2"] | None = None,
    ) -> Float[Array, "N 2 2"]:
        """Return per-observation ``2 x 2`` covariance blocks including optical time inflation."""
        if optical_rates is None or self.num_optical == 0:
            return self.base_covariance
        full_rates = jnp.zeros((self.num_observations, 2), dtype=self.base_covariance.dtype)
        full_rates = full_rates.at[:self.num_optical].set(optical_rates)
        return self.base_covariance + jnp.einsum(
            "ni,nj,n->nij", full_rates, full_rates, self.time_sigma_days * self.time_sigma_days,
        )

    def cholesky_factors(
        self,
        optical_rates: Float[Array, "N_optical 2"] | None = None,
    ) -> tuple[Float[Array, "N 2 2"], Float[Array, "N 2 2"], Float[Array, "N"]]:
        """Compute closed-form 2x2 lower Cholesky ``L``, masked ``L^{-1}``, and ``log|L|``."""
        cov = self.effective_covariance(optical_rates)
        l00 = jnp.sqrt(cov[:, 0, 0])
        l10 = cov[:, 1, 0] / l00
        l11 = jnp.sqrt(jnp.maximum(cov[:, 1, 1] - l10 * l10, 1e-300))

        inv_l00, inv_l11 = 1.0 / l00, 1.0 / l11
        inv_l10 = -l10 * inv_l00 * inv_l11
        zero = jnp.zeros_like(l00)

        lower = jnp.stack([jnp.stack([l00, zero], axis=-1), jnp.stack([l10, l11], axis=-1)], axis=-2)
        inv_lower = jnp.stack([jnp.stack([inv_l00, zero], axis=-1), jnp.stack([inv_l10, inv_l11], axis=-1)], axis=-2)
        masked_inv_lower = inv_lower * self.slot_mask.astype(cov.dtype)[:, :, None]
        log_det = jnp.sum(jnp.where(self.slot_mask, jnp.stack([jnp.log(l00), jnp.log(l11)], axis=-1), 0.0), axis=-1)
        return lower, masked_inv_lower, log_det

    def whiten_with_factor(
        self,
        residuals: Float[Array, "N 2"],
        jacobian: Float[Array, "N 2 P"] | None = None,
        *,
        optical_rates: Float[Array, "N_optical 2"] | None = None,
    ) -> tuple[Float[Array, "N 2"], Float[Array, "N 2 P"] | None, Float[Array, "N 2 2"], Float[Array, "N"]]:
        """Whiten residuals and optional Jacobian, also returning masked ``L^{-1}`` and ``log|L|``."""
        _, inv_lower, log_det = self.cholesky_factors(optical_rates)
        whitened_r = jnp.einsum("nij,nj->ni", inv_lower, residuals)
        whitened_j = None if jacobian is None else jnp.einsum("nij,njp->nip", inv_lower, jacobian)
        return whitened_r, whitened_j, inv_lower, log_det

    def whiten(
        self,
        residuals: Float[Array, "N 2"],
        jacobian: Float[Array, "N 2 P"] | None = None,
        *,
        optical_rates: Float[Array, "N_optical 2"] | None = None,
    ) -> tuple[Float[Array, "N 2"], Float[Array, "N 2 P"] | None, Float[Array, "N"]]:
        """Whiten residuals and optional Jacobian using the block Cholesky factor ``L^{-1}``."""
        whitened_r, whitened_j, _, log_det = self.whiten_with_factor(residuals, jacobian, optical_rates=optical_rates)
        return whitened_r, whitened_j, log_det

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("num_observations", str(self.num_observations)),
                ("num_optical", str(self.num_optical)),
                ("num_radar", str(self.num_radar)),
            ],
        )
