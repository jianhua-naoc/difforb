"""User-facing orbit-determination solvers, strategies, outlier policies, and analysis."""

from importlib import import_module
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from difforb.od.analysis import ODAnalysis
    from difforb.od.dc.solver import DCSolver
    from difforb.od.iod.solver import IODSolver
    from difforb.od.od import DCStrategy, IODStrategy, ODSolver
    from difforb.od.outlier.chi2 import Chi2OutlierRejecter
    from difforb.od.outlier.policy import InteractiveOutlierPolicy

_EXPORTS = {
    "Chi2OutlierRejecter": ("difforb.od.outlier", "Chi2OutlierRejecter"),
    "DCSolver": ("difforb.od.dc", "DCSolver"),
    "DCStrategy": ("difforb.od.od", "DCStrategy"),
    "IODSolver": ("difforb.od.iod", "IODSolver"),
    "IODStrategy": ("difforb.od.od", "IODStrategy"),
    "InteractiveOutlierPolicy": ("difforb.od.outlier", "InteractiveOutlierPolicy"),
    "ODAnalysis": ("difforb.od.analysis", "ODAnalysis"),
    "ODSolver": ("difforb.od.od", "ODSolver"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
