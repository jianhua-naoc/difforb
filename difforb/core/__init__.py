"""User-facing core time, state, element, and reference-frame objects."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from difforb.core.element import KepElement
    from difforb.core.state import (
        BCRS,
        GCRS,
        HELIO_ECLIP_J2000,
        HELIO_ICRS,
        HELIO_J2000,
        State,
    )
    from difforb.core.time.timedelta import TimeDelta
    from difforb.core.time.timescale import Time

_EXPORTS = {
    "BCRS": ("difforb.core.state", "BCRS"),
    "GCRS": ("difforb.core.state", "GCRS"),
    "HELIO_ECLIP_J2000": ("difforb.core.state", "HELIO_ECLIP_J2000"),
    "HELIO_ICRS": ("difforb.core.state", "HELIO_ICRS"),
    "HELIO_J2000": ("difforb.core.state", "HELIO_J2000"),
    "KepElement": ("difforb.core.element", "KepElement"),
    "State": ("difforb.core.state", "State"),
    "Time": ("difforb.core.time", "Time"),
    "TimeDelta": ("difforb.core.time", "TimeDelta"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
