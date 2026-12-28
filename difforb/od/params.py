"""Structured PyTree parameter layout for orbit determination."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float

from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
from difforb.body.ephbody import EphemerisBody
from difforb.body.smallbody import Orbit
from difforb.core.element import KepElement
from difforb.core.state.frame import BCRS, Frame
from difforb.core.state.origins import Origin
from difforb.core.state.state import State
from difforb.core.time.timescale import TDBView
from difforb.core.validate import validate_timeview
from difforb.dynamics.force_model import ForceModel
from difforb.report.text import build_repr

jax.config.update("jax_enable_x64", True)

OrbitRepresentation = Frame | type[KepElement]

_CARTESIAN_NAMES: tuple[str, ...] = ("x", "y", "z", "vx", "vy", "vz")
_KEPLERIAN_NAMES: tuple[str, ...] = ("p", "e", "inc", "node", "peri", "m")


class ParameterSpec(eqx.Module):
    """Parameter vector layout linking orbit representation, forces, and photocenter."""

    orbit_representation: OrbitRepresentation = eqx.field(static=True)
    epoch: TDBView
    force_model: ForceModel
    photocenter: PhotocenterCorrection
    sun: EphemerisBody
    earth: EphemerisBody
    names: tuple[str, ...] = eqx.field(static=True)
    orbit_slice: slice = eqx.field(static=True)
    force_slice: slice = eqx.field(static=True)
    photocenter_slice: slice = eqx.field(static=True)

    def __init__(
        self,
        orbit_representation: OrbitRepresentation,
        epoch: TDBView,
        force_model: ForceModel,
        photocenter: PhotocenterCorrection | None,
        *,
        sun: EphemerisBody,
        earth: EphemerisBody,
    ) -> None:
        if not self.is_valid_representation(orbit_representation):
            raise TypeError(
                f"`orbit_representation` must be a `Frame` or `KepElement` subclass, got {orbit_representation!r}."
            )
        validate_timeview(epoch, TDBView, "epoch")
        if epoch.shape != ():
            raise ValueError(f"`epoch` must be a scalar TDBView, got shape {epoch.shape}.")

        resolved_photo = photocenter if photocenter is not None else PhotocenterCorrection()
        orbit_names = (
            _CARTESIAN_NAMES
            if isinstance(orbit_representation, Frame)
            else getattr(orbit_representation, "PARAMETER_NAMES", _KEPLERIAN_NAMES)
        )
        force_names = tuple(force_model.get_all_estimated_param_names())
        photo_names = tuple(resolved_photo.get_all_estimated_param_names())
        all_names = orbit_names + force_names + photo_names
        if len(set(all_names)) != len(all_names):
            raise ValueError(f"Duplicate estimated parameter names are not allowed: {all_names}.")

        n_orb, n_frc, n_pho = len(orbit_names), len(force_names), len(photo_names)
        self.orbit_representation = orbit_representation
        self.epoch = epoch
        self.force_model = force_model
        self.photocenter = resolved_photo
        self.sun = sun
        self.earth = earth
        self.names = all_names
        self.orbit_slice = slice(0, n_orb)
        self.force_slice = slice(n_orb, n_orb + n_frc)
        self.photocenter_slice = slice(n_orb + n_frc, n_orb + n_frc + n_pho)

    @staticmethod
    def is_valid_representation(orbit_representation: object) -> bool:
        """Return ``True`` when ``orbit_representation`` is a ``Frame`` or ``KepElement`` subclass."""
        return isinstance(orbit_representation, Frame) or (
            isinstance(orbit_representation, type) and issubclass(orbit_representation, KepElement)
        )

    @staticmethod
    def format_representation_name(orbit_representation: OrbitRepresentation) -> str:
        """Return a readable name for a ``Frame`` or ``KepElement`` subclass."""
        return orbit_representation.name if isinstance(orbit_representation, Frame) else orbit_representation.__name__

    @property
    def num_parameters(self) -> int:
        """Return total number of estimated parameters."""
        return len(self.names)

    @property
    def orbit_names(self) -> tuple[str, ...]:
        """Return the six orbital parameter names."""
        return self.names[self.orbit_slice]

    @property
    def extra_names(self) -> tuple[str, ...]:
        """Return non-orbital (force and photocenter) parameter names."""
        return self.names[self.orbit_slice.stop:]

    @property
    def representation_name(self) -> str:
        """Return a readable name for ``self.orbit_representation``."""
        return self.format_representation_name(self.orbit_representation)

    def index_of(self, name: str) -> int:
        """Return the vector index of a named parameter."""
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown parameter name {name!r}; available: {self.names}.") from exc

    def _orbit_to_representation_array(self, orbit: Orbit) -> Float[Array, "6"]:
        if isinstance(orbit, KepElement):
            state = orbit.state()
        elif isinstance(orbit, State):
            state = orbit
        else:
            raise TypeError(f"`orbit` must be a `State` or `KepElement`, got {type(orbit).__name__}.")

        if abs(float((orbit.tdb.jd1 - self.epoch.jd1) + (orbit.tdb.jd2 - self.epoch.jd2))) > 1e-9:
            raise ValueError(
                f"Orbit epoch JD {float(orbit.tdb.jd):.9f} does not match ParameterSpec epoch JD {float(self.epoch.jd):.9f}."
            )
        if isinstance(self.orbit_representation, Frame):
            converted = (
                state
                if state.frame == self.orbit_representation
                else state.to(self.orbit_representation, sun=self.sun, earth=self.earth)
            )
            return jnp.asarray(converted.array, dtype=jnp.float64)
        if isinstance(orbit, self.orbit_representation):
            return jnp.asarray(orbit.array, dtype=jnp.float64)
        return jnp.asarray(self.orbit_representation.from_state(state, sun=self.sun, earth=self.earth).array, dtype=jnp.float64)

    def pack(self, orbit: Orbit) -> Float[Array, "P"]:
        """Pack an orbit and current force/photocenter values into a flat parameter vector."""
        return jnp.concatenate(
            [
                self._orbit_to_representation_array(orbit),
                jnp.asarray(self.force_model.get_all_estimated_params(), dtype=jnp.float64),
                jnp.asarray(self.photocenter.get_all_estimated_params(), dtype=jnp.float64),
            ],
            axis=0,
        )

    def unpack_orbit(self, parameters: Float[Array, "P"]) -> Orbit:
        """Unpack the six orbital parameters into ``self.orbit_representation``."""
        orbit_vec = parameters[self.orbit_slice]
        if isinstance(self.orbit_representation, Frame):
            return State.from_array(self.epoch, orbit_vec, self.orbit_representation)
        return self.orbit_representation.from_array(self.epoch, orbit_vec)

    def unpack_bcrs_state(self, parameters: Float[Array, "P"]) -> State:
        """Differentiably unpack the six orbital parameters into a canonical ``BCRS`` state."""
        orbit = self.unpack_orbit(parameters)
        state = orbit.state() if isinstance(orbit, KepElement) else orbit
        if state.frame == BCRS:
            return state
        return state.to(
            BCRS,
            sun=self.sun if state.frame.origin is Origin.SUN else None,
            earth=self.earth if state.frame.origin is Origin.EARTH else None,
        )

    def unpack_force_model(self, parameters: Float[Array, "P"]) -> ForceModel:
        """Return ``force_model`` updated with the estimated force parameters."""
        return self.force_model.update_estimated_params(parameters[self.force_slice])

    def unpack_photocenter(self, parameters: Float[Array, "P"]) -> PhotocenterCorrection:
        """Return ``photocenter`` updated with the estimated photocenter parameters."""
        return self.photocenter.update_estimated_params(parameters[self.photocenter_slice])

    def unpack(self, parameters: Float[Array, "P"]) -> tuple[State, ForceModel, PhotocenterCorrection]:
        """Unpack a flat parameter vector into canonical ``BCRS`` state, force model, and photocenter."""
        return (
            self.unpack_bcrs_state(parameters),
            self.unpack_force_model(parameters),
            self.unpack_photocenter(parameters),
        )

    def to_dict(self, vector: Float[Array, "P"]) -> dict[str, float]:
        """Map a parameter-aligned vector to a ``{name: float}`` dictionary."""
        return {name: float(vector[i]) for i, name in enumerate(self.names)}

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("orbit_representation", self.representation_name),
                ("num_parameters", str(self.num_parameters)),
                ("names", repr(self.names)),
            ],
        )
