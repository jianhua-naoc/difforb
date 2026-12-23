"""User-facing numerical integration objects."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from difforb.integrator.base import BiDirectionalInterpolator, NumericalIntegrator
    from difforb.integrator.gauss_radau import (
        GaussRadauDenseSolution,
        GaussRadauIntegrator,
        GaussRadauStepSizeController,
    )
    from difforb.integrator.runge_kutta import RungeKuttaIntegrator

_EXPORTS = {
    "BiDirectionalInterpolator": ("difforb.integrator.base", "BiDirectionalInterpolator"),
    "GaussRadauDenseSolution": ("difforb.integrator.gauss_radau", "GaussRadauDenseSolution"),
    "GaussRadauIntegrator": ("difforb.integrator.gauss_radau", "GaussRadauIntegrator"),
    "GaussRadauStepSizeController": ("difforb.integrator.gauss_radau", "GaussRadauStepSizeController"),
    "NumericalIntegrator": ("difforb.integrator.base", "NumericalIntegrator"),
    "RungeKuttaIntegrator": ("difforb.integrator.runge_kutta", "RungeKuttaIntegrator"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
