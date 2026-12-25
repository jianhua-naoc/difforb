"""User-facing astrometry data, loading, debiasing, and weighting objects."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from difforb.astrometry.data import ObservationData
    from difforb.astrometry.debias import (
        CompositeDebiasPolicy,
        EgglDebiasPolicy,
        NoDebiasPolicy,
        ObservatoryDebiasPolicy,
    )
    from difforb.astrometry.io import load_local_observations, load_online_observations
    from difforb.astrometry.reduction.photocenter import PhotocenterCorrection
    from difforb.astrometry.weight import (
        ADESWeightPolicy,
        CometWeightPolicy,
        InteractiveWeightPolicy,
        UnitWeightPolicy,
        VFCC17WeightPolicy,
    )

_EXPORTS = {
    "ADESWeightPolicy": ("difforb.astrometry.weight", "ADESWeightPolicy"),
    "CometWeightPolicy": ("difforb.astrometry.weight", "CometWeightPolicy"),
    "CompositeDebiasPolicy": ("difforb.astrometry.debias", "CompositeDebiasPolicy"),
    "EgglDebiasPolicy": ("difforb.astrometry.debias", "EgglDebiasPolicy"),
    "InteractiveWeightPolicy": ("difforb.astrometry.weight", "InteractiveWeightPolicy"),
    "NoDebiasPolicy": ("difforb.astrometry.debias", "NoDebiasPolicy"),
    "ObservationData": ("difforb.astrometry.data", "ObservationData"),
    "ObservatoryDebiasPolicy": ("difforb.astrometry.debias", "ObservatoryDebiasPolicy"),
    "PhotocenterCorrection": ("difforb.astrometry.reduction.photocenter", "PhotocenterCorrection"),
    "UnitWeightPolicy": ("difforb.astrometry.weight", "UnitWeightPolicy"),
    "VFCC17WeightPolicy": ("difforb.astrometry.weight", "VFCC17WeightPolicy"),
    "load_local_observations": ("difforb.astrometry.io", "load_local_observations"),
    "load_online_observations": ("difforb.astrometry.io", "load_online_observations"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
