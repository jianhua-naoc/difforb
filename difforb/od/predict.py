"""Pure-JAX forward optical and radar observation residual kernel."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float

from difforb.astrometry.data import ObservationData
from difforb.astrometry.debias import DebiasPolicy, NoDebiasPolicy
from difforb.astrometry.reduction.lt import LightTimeContext
from difforb.astrometry.reduction.optical import compute_astrometric_vector, correct_light_bending
from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
from difforb.astrometry.reduction.radar import compute_radar_obs
from difforb.body.ephbody import EphemerisBody
from difforb.body.smallbody import SmallBody
from difforb.core.time.timescale import TDBView
from difforb.integrator.base import NumericalIntegrator
from difforb.od._cache import SiteCache
from difforb.od.params import ParameterSpec
from difforb.report.text import build_repr
from difforb.utils import car2sph

jax.config.update("jax_enable_x64", True)

# ±2 days covers one-way light-time to the target bounce/emission epoch out to ~346 au.
_PROPAGATION_MARGIN_DAYS = 2.0


class ObservationPredictor(eqx.Module):
    """Differentiable forward predictor returning unified ``(N, 2)`` physical residuals."""

    site_cache: SiteCache
    optical_values: Float[Array, "N_optical 2"]
    radar_values: Float[Array, "N_radar"]
    integrator: NumericalIntegrator
    shapiro_bodies: tuple[EphemerisBody, ...]

    @staticmethod
    def _sky_plane_rates(pos: Float[Array, "... 3"], vel: Float[Array, "... 3"]) -> Float[Array, "... 2"]:
        """Return tangent-plane angular rates ``(ra_dot * cos(dec), dec_dot)`` in rad / day."""
        x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
        vx, vy, vz = vel[..., 0], vel[..., 1], vel[..., 2]
        rho2 = x * x + y * y
        rho = jnp.maximum(jnp.sqrt(rho2), 1e-30)
        r = jnp.maximum(jnp.sqrt(rho2 + z * z), 1e-30)
        ra_dot_cos_dec = (x * vy - y * vx) / (rho * r)
        dec_dot = (rho * vz - z * (x * vx + y * vy) / rho) / (r * r)
        return jnp.stack([ra_dot_cos_dec, dec_dot], axis=-1)

    @classmethod
    def build(
        cls,
        observations: ObservationData,
        *,
        debias_policy: DebiasPolicy | None,
        integrator: NumericalIntegrator,
        sun: EphemerisBody,
        earth: EphemerisBody,
    ) -> ObservationPredictor:
        """Build a predictor using cached BCRS site states and applied optical debiasing."""
        debias_result = (debias_policy if debias_policy is not None else NoDebiasPolicy()).bias(observations)
        site_cache = SiteCache.get_or_build(
            observations, sun=sun, earth=earth, optical_time_bias=debias_result.optical_time_bias,
        )
        return cls(
            site_cache=site_cache,
            optical_values=jnp.asarray(observations.optical.values - debias_result.optical_bias, dtype=jnp.float64),
            radar_values=jnp.asarray(observations.radar.values, dtype=jnp.float64),
            integrator=integrator,
            shapiro_bodies=(sun,),
        )

    @staticmethod
    def _propagation_bounds(t_start: TDBView, t_end: TDBView, epoch: TDBView) -> tuple[TDBView, TDBView]:
        lo_jd2 = t_start.jd2 - _PROPAGATION_MARGIN_DAYS
        hi_jd2 = t_end.jd2 + _PROPAGATION_MARGIN_DAYS
        epoch_before = ((epoch.jd1 - t_start.jd1) + (epoch.jd2 - lo_jd2)) < 0.0
        epoch_after = ((epoch.jd1 - t_end.jd1) + (epoch.jd2 - hi_jd2)) > 0.0
        lo = TDBView(
            jnp.where(epoch_before, epoch.jd1, t_start.jd1),
            jnp.where(epoch_before, epoch.jd2, lo_jd2),
            t_start.time,
        )
        hi = TDBView(
            jnp.where(epoch_after, epoch.jd1, t_end.jd1),
            jnp.where(epoch_after, epoch.jd2, hi_jd2),
            t_end.time,
        )
        return lo, hi

    def _propagate_target(
        self, parameters: Float[Array, "P"], spec: ParameterSpec,
    ) -> tuple[SmallBody, PhotocenterCorrection]:
        bcrs_state, force_model, photocenter = spec.unpack(parameters)
        t_start, t_end = self._propagation_bounds(self.site_cache.t_start, self.site_cache.t_end, spec.epoch)
        target = SmallBody.create(bcrs_state).propagate(
            t_start, t_end, force_model, self.integrator, grid=False,
        )
        return target, photocenter

    def residuals_and_rates(
        self,
        parameters: Float[Array, "P"],
        spec: ParameterSpec,
        *,
        include_optical_rates: bool = True,
    ) -> tuple[Float[Array, "N 2"], Float[Array, "N_optical 2"] | None]:
        """Evaluate unified ``(N, 2)`` physical residuals and optional sky-plane rates."""
        cache = self.site_cache
        target, photocenter = self._propagate_target(parameters, spec)

        optical_rates: Float[Array, "N_optical 2"] | None = None
        if self.optical_values.shape[0] > 0:
            ctx = LightTimeContext(sun=cache.sun, earth=cache.earth, shapiro_bodies=self.shapiro_bodies)
            path = compute_astrometric_vector(cache.optical_t, cache.optical_rx, target, ctx)
            path = photocenter.apply(cache.sun, path, cache.optical_photocenter_mask)
            bent_pos = correct_light_bending(cache.sun, path)
            opt_pred = jnp.stack(car2sph(bent_pos), axis=1)
            raw_opt = self.optical_values - opt_pred
            ra_res = (jnp.mod(raw_opt[..., 0] + jnp.pi, 2.0 * jnp.pi) - jnp.pi) * jnp.cos(self.optical_values[..., 1])
            opt_residuals = jnp.stack([ra_res, raw_opt[..., 1]], axis=1)
            if include_optical_rates:
                optical_rates = self._sky_plane_rates(
                    jax.lax.stop_gradient(bent_pos), jax.lax.stop_gradient(path.vel),
                )
        else:
            opt_residuals = jnp.empty((0, 2), dtype=parameters.dtype)
            if include_optical_rates:
                optical_rates = jnp.empty((0, 2), dtype=parameters.dtype)

        if self.radar_values.shape[0] > 0:
            rad_ctx = LightTimeContext(
                sun=cache.sun, earth=cache.earth, atmos_cor_enable=True, corona_cor_enable=True,
                shapiro_bodies=self.shapiro_bodies,
            )
            rad_obs = compute_radar_obs(
                cache.radar_t, target, cache.radar_rx, cache.radar_tx, cache.radar_tx_freq, rad_ctx,
            )
            rad_res = self.radar_values - jnp.where(cache.radar_types == 0, rad_obs.delay, rad_obs.doppler_shift)
            rad_residuals = jnp.stack([rad_res, jnp.zeros_like(rad_res)], axis=1)
        else:
            rad_residuals = jnp.empty((0, 2), dtype=parameters.dtype)

        return jnp.concatenate([opt_residuals, rad_residuals], axis=0), optical_rates

    def residuals(self, parameters: Float[Array, "P"], spec: ParameterSpec) -> Float[Array, "N 2"]:
        """Evaluate unified ``(N, 2)`` physical residuals."""
        res, _ = self.residuals_and_rates(parameters, spec, include_optical_rates=False)
        return res

    def jacobian_and_residuals(
        self, parameters: Float[Array, "P"], spec: ParameterSpec,
    ) -> tuple[Float[Array, "N 2 P"], Float[Array, "N 2"], Float[Array, "N_optical 2"]]:
        """Return forward-mode Jacobian ``(N, 2, P)``, residuals ``(N, 2)``, and optical rates."""
        def _eval(theta: Float[Array, "P"]):
            res, rates = self.residuals_and_rates(theta, spec, include_optical_rates=True)
            return res, (res, rates)

        jacobian, (residuals, optical_rates) = jax.jacfwd(_eval, has_aux=True)(parameters)
        return jacobian, residuals, optical_rates

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_optical", str(self.optical_values.shape[0])), ("num_radar", str(self.radar_values.shape[0]))],
        )
