"""Base force interfaces used by the propagation and estimation stack."""

from abc import abstractmethod
from typing import Any, List, Tuple

from jax import Array
from jaxtyping import Float

from difforb.core.batch import BatchableObject


class Force(BatchableObject):
    """Base class for force terms used by :class:`ForceModel`."""

    @abstractmethod
    def __call__(self, tdb_jd1: Float[Array, ""], tdb_jd2: Float[Array, ""], state: Tuple[Float[Array, "3"], Float[Array,
    "3"]], args: Any) -> Float[Array,
    "3"]:
        """Evaluate the acceleration.

        Parameters
        ----------
        tdb_jd1, tdb_jd2 : Float[Array, ""]
            Split Julian date of the ``TDB`` epoch.
        state : tuple[Float[Array, "3"], Float[Array, "3"]]
            Cartesian state ``(pos, vel)`` in ``BCRS``.
        args : Any
            Extra runtime data passed by the propagator.

        Returns
        -------
        Float[Array, "3"]
            Acceleration in ``au / day^2``.
        """
        pass

    def _prepare(self, tdb_jd1, tdb_jd2):
        """Return epoch-only background data reused across corrector sweeps, or ``None``."""
        return None

    def _evaluate_prepared(self, state, background):
        """Evaluate acceleration using the background returned by :meth:`_prepare`."""
        raise NotImplementedError

    @property
    def _is_preparable(self) -> bool:
        """Whether this force supports epoch-background reuse across corrector sweeps."""
        cls = type(self)
        if cls._prepare is Force._prepare:
            return False
        # Fall back to ``__call__`` when a subclass overrides ``__call__`` without
        # also overriding ``_evaluate_prepared``.
        for base in cls.__mro__:
            if "__call__" in base.__dict__ or "_evaluate_prepared" in base.__dict__:
                return "_evaluate_prepared" in base.__dict__
        return False


class ParametrizedForce(Force):
    """Base class for force terms with estimable parameters used by :class:`ForceModel`."""

    @property
    @abstractmethod
    def num_estimated_params(self) -> int:
        """Number of estimable parameters."""
        pass

    @abstractmethod
    def get_all_estimated_params(self) -> Float[Array, "N_estimated"]:
        """Return the current estimated parameters."""
        pass

    @abstractmethod
    def update_estimated_params(self, new_params: Float[Array, "N_estimated"]) -> 'ParametrizedForce':
        """Return a new ``ParametrizedForce`` instance with updated estimated parameters."""
        pass

    @abstractmethod
    def get_all_estimated_param_names(self) -> List[str]:
        """Return the names of the estimated parameters."""
        pass
