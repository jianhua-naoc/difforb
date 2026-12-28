"""User-facing orbit-determination objects."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from difforb.od.compare import OrbitComparison
    from difforb.od.estimator import OrbitEstimator
    from difforb.od.initial_orbit import IODResult
    from difforb.od.lm import LevenbergMarquardt
    from difforb.od.policies import CarpinoOutlierPolicy, GaussianPrior
    from difforb.od.result import OrbitFit

_EXPORTS = {
    "CarpinoOutlierPolicy": ("difforb.od.policies", "CarpinoOutlierPolicy"),
    "GaussianPrior": ("difforb.od.policies", "GaussianPrior"),
    "IODResult": ("difforb.od.initial_orbit", "IODResult"),
    "LevenbergMarquardt": ("difforb.od.lm", "LevenbergMarquardt"),
    "OrbitComparison": ("difforb.od.compare", "OrbitComparison"),
    "OrbitEstimator": ("difforb.od.estimator", "OrbitEstimator"),
    "OrbitFit": ("difforb.od.result", "OrbitFit"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
