"""Observation containers for single-target astrometry.

This module provides two complementary layers:

- :class:`TypedObservationData` (:class:`OpticalObservationData` and
  :class:`RadarObservationData`): immutable, single-type structure-of-arrays
  tables consumed directly by internal weighting, debiasing, IOD, and JAX
  orbit-determination pipelines.
- :class:`ObservationTable` (:class:`ObservationData` and
  :class:`~difforb.od.result.ResidualTable`): mixed optical-and-radar table
  views sharing one consistent ``select``, ``drop``, ``group_by``,
  ``to_dataframe``, and ``indices`` interface.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from enum import Enum, unique
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Self

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Bool, Float, Int, Shaped

from difforb.body.site import SiteKeyBatch, parse_site_keys
from difforb.core.time.timescale import Time
from difforb.core.validate import normalize_index_tuple
from difforb.report.text import build_repr, format_float_array, format_optional_shape

if TYPE_CHECKING:
    import pandas as pd

jax.config.update("jax_enable_x64", True)

_VALID_KINDS: frozenset[str] = frozenset({"optical", "radar", "delay", "doppler"})

_GROUP_KEY_ALIASES: dict[str, str] = {
    "observatory": "observatory",
    "obs_type": "obs_type",
    "tracklet": "trk_id",
    "catalog": "catalog_code",
    "mode": "obs_mode",
    "tx_observatory": "tx_code",
    "status": "status",
    "date": "date",
}

_OPTICAL_ONLY_COLUMNS: frozenset[str] = frozenset(
    {
        "trk_id",
        "ra_deg",
        "dec_deg",
        "ra_uncertainty_arcsec",
        "dec_uncertainty_arcsec",
        "ra_dec_correlation",
        "time_uncertainty_s",
        "program_code",
        "catalog_code",
        "note_code",
        "notes",
        "magnitude",
        "mag_band_code",
        "sub_frame",
        "observer_type",
    }
)

_RADAR_ONLY_COLUMNS: frozenset[str] = frozenset(
    {
        "radar_measurement",
        "radar_uncertainty",
        "radar_unit",
        "tx_code",
        "tx_freq_hz",
    }
)

_CORE_DATAFRAME_COLUMNS: tuple[str, ...] = (
    "index",
    "t_ut_jd",
    "t_iso",
    "obs_type",
    "obs_mode",
    "rx_code",
    "observatory_key",
    "observatory",
)


@dataclass(frozen=True)
class _GroupSpec:
    """Resolved grouping specification for :meth:`ObservationTable.group_by`."""

    key_cols: tuple[str, ...]
    modality: str | None
    sort_groups: bool
    sort_df: str
    layout: str


def _format_time_bound(jd: np.ndarray, bound: str) -> str | None:
    values = np.asarray(jd)
    if values.size == 0:
        return None
    scalar = values.min() if bound == "min" else values.max()
    return format_float_array(scalar, precision=9, scientific=False, signed=False)


def _normalize_indices(indices: int | Iterable[int]) -> np.ndarray:
    """Normalize scalar or iterable observation indices to a 1D integer array."""
    return np.asarray(normalize_index_tuple("indices", indices), dtype=int)


def _normalize_str_set(values: str | Iterable[str]) -> set[str]:
    if isinstance(values, str):
        return {values}
    return {str(v) for v in values}


def _normalize_str_1d(name: str, values, n: int) -> np.ndarray:
    """Normalize an array-like string field to a contiguous 1D ``str`` array of length ``n``."""
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"`{name}` must have shape ({n},), got {arr.shape}.")
    if arr.dtype.kind == "U":
        return arr
    return np.asarray(["" if v is None else str(v) for v in arr.tolist()], dtype=str)


def _time_bound_to_ut_jd(bound: Time | str | float) -> float:
    """Convert a ``Time``, ISO UTC/UT string, or scalar JD to a finite scalar UT JD."""
    if isinstance(bound, Time):
        arr = np.asarray(bound.ut.jd, dtype=float).reshape(-1)
        if arr.size != 1:
            raise ValueError(f"Time bound must be scalar, got shape {bound.shape}.")
        jd = float(arr[0])
    elif isinstance(bound, str):
        cleaned = bound.strip()
        if cleaned.endswith(("Z", "z")):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        t = Time.from_ut_date(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second + dt.microsecond * 1e-6,
        )
        jd = float(np.asarray(t.ut.jd, dtype=float).reshape(-1)[0])
    else:
        jd = float(bound)
    if not math.isfinite(jd):
        raise ValueError(f"Time bound must be finite, got {bound!r}.")
    return jd


def _concat_times(times: Sequence[Time]) -> Time:
    """Concatenate a non-empty sequence of 1D ``Time`` containers."""
    non_empty = [t for t in times if t.shape[0] > 0]
    if not non_empty:
        return times[0]
    if len(non_empty) == 1:
        return non_empty[0]
    ref = non_empty[0]
    return Time(
        jnp.concatenate([t._tt_jd1 for t in non_empty], axis=0),
        jnp.concatenate([t._tt_jd2 for t in non_empty], axis=0),
        eop=ref.eop,
        gregorian_start=ref.gregorian_start,
    )


def _observatory_mask(
    rx_codes: np.ndarray,
    observatory: str | Iterable[str],
    *,
    parsed: SiteKeyBatch | None = None,
) -> Bool[np.ndarray, "N"]:
    """Match receiver keys to raw keys, observatory codes, or identity keys."""
    if len(rx_codes) == 0:
        return np.zeros(0, dtype=bool)
    raw_targets = _normalize_str_set(observatory)
    upper_targets = list(raw_targets | {s.strip().upper() for s in raw_targets})
    raw = np.asarray(rx_codes, dtype=str)
    site_keys = parsed if parsed is not None else parse_site_keys(raw)
    return (
        np.isin(raw, list(raw_targets))
        | np.isin(np.asarray(site_keys.codes, dtype=str), upper_targets)
        | np.isin(np.asarray(site_keys.identity_keys, dtype=str), upper_targets)
    )


def _epoch_mask(
    t: Time,
    *,
    date: str | None = None,
    before: Time | str | float | None = None,
    after: Time | str | float | None = None,
) -> Bool[np.ndarray, "N"]:
    """Filter observation epochs by UTC date prefix and/or UT JD bounds."""
    jd_before = _time_bound_to_ut_jd(before) if before is not None else None
    jd_after = _time_bound_to_ut_jd(after) if after is not None else None
    n = int(t.shape[0])
    mask = np.ones(n, dtype=bool)
    if n == 0:
        return mask
    if date is not None:
        prefix = date.strip()
        iso = np.asarray(t.ut.iso_string, dtype=str)
        mask &= np.char.startswith(iso, prefix)
    if jd_before is not None:
        mask &= np.asarray(t.ut.jd, dtype=float) < jd_before
    if jd_after is not None:
        mask &= np.asarray(t.ut.jd, dtype=float) >= jd_after
    return mask


def add_observatory_identity_columns(
    frame: pd.DataFrame,
    *,
    observatory_column: str = "rx_code",
    parsed_site_keys: SiteKeyBatch | None = None,
) -> pd.DataFrame:
    """Add observatory identity and display columns to an observation DataFrame.

    Parameters
    ----------
    frame : pandas.DataFrame
        Observation DataFrame with one row per observation.
    observatory_column : str, default="rx_code"
        Column that stores observer keys.
    parsed_site_keys : SiteKeyBatch, optional
        Pre-parsed site key batch aligned with ``frame``. If omitted,
        ``frame[observatory_column]`` is parsed once.

    Returns
    -------
    pandas.DataFrame
        Copy of ``frame`` with ``observatory_key`` and ``observatory`` columns.
    """
    keyed = frame.copy()
    parsed = (
        parsed_site_keys
        if parsed_site_keys is not None
        else parse_site_keys(keyed[observatory_column].to_numpy(dtype=str))
    )
    keyed["observatory_key"] = np.asarray(parsed.identity_keys, dtype=str)
    keyed["observatory"] = np.asarray(parsed.display_labels, dtype=str)
    return keyed


class ObsType(Enum):
    OPTICAL = (1, "optical")
    OCCULATION = (2, "occulation")
    RADAR = (3, "radar")

    __id_lookup = {}

    def __init__(self, id: int, label: str):
        self.id = id
        self.label = label

    @classmethod
    def from_ids(cls, ids) -> list[ObsType]:
        if not cls.__id_lookup:
            cls.__id_lookup = {t.id: t for t in cls}
        try:
            return [cls.__id_lookup[int(val)] for val in np.asarray(ids)]
        except KeyError as e:
            raise ValueError(f"Unknown observation type: {e}")


@unique
class ObsMode(Enum):
    """Observation mode enumeration mapping internal IDs, ADES modes, and labels."""

    CCD = (101, "CCD", "CCD")
    CMOS = (102, "CMO", "CMOS")
    VIDEO = (103, "VID", "Mini-normal place from Video frames")
    PHOTO = (104, "PHO", "Photographic")
    ENCODER = (105, "ENC", "Encoder")
    PMT = (106, "PMT", "Photo-Multiplier Tube")
    MICRO = (107, "MIC", "Micrometer")
    MERIDIAN = (108, "MER", "Meridian/Transit circle")
    TDI = (109, "TDI", "Time-delay Integration CCD")
    OCCULTATION = (210, "OCC", "Occultation")
    DELAY_CENTER = (301, None, "Radar Delay (Center)")
    DELAY_BOUNCE = (302, None, "Radar Delay")
    DOPPLER_CENTER = (303, None, "Radar Doppler (Center)")
    DOPPLER_BOUNCE = (304, None, "Radar Doppler")
    UNKNOWN = (401, "UNK", "Unknown mode")

    __id_lookup = {}

    def __init__(self, id: int, ades_mode: str | None, desc: str):
        self.id = id
        self.ades_mode = ades_mode
        self.desc = desc

    @classmethod
    def from_ids(cls, ids) -> list[ObsMode]:
        if not cls.__id_lookup:
            cls.__id_lookup = {mode.id: mode for mode in cls}
        try:
            return [cls.__id_lookup[int(val)] for val in np.asarray(ids)]
        except KeyError as e:
            raise ValueError(f"Unknown observation mode: {e}")

    @classmethod
    def from_ades_mode(cls, ades_mode: str | float | None, is_delay: bool | None = None, com: int | None = None):
        if ades_mode is None or (isinstance(ades_mode, float) and math.isnan(ades_mode)):
            if com is None:
                raise ValueError(
                    f"``com`` must be specified if ``ades_mode`` is ``{cls.DELAY_CENTER.ades_mode}`` or ``{cls.DOPPLER_CENTER.ades_mode}``"
                )
            if com not in (1, 2):
                raise ValueError(f"``com`` must be 1 or 2, not {com}``")
            if is_delay is None:
                raise ValueError(
                    f"``is_delay`` must be specified if ``ades_mode`` is ``{cls.DELAY_CENTER.ades_mode}`` or ``{cls.DOPPLER_CENTER.ades_mode}``"
                )
            if is_delay:
                return cls.DELAY_CENTER if com == 1 else cls.DELAY_BOUNCE
            return cls.DOPPLER_CENTER if com == 1 else cls.DOPPLER_BOUNCE

        for candidate in cls:
            if ades_mode == candidate.ades_mode:
                return candidate
        raise ValueError(f"Unknown ADES observation mode: {ades_mode}")

    @classmethod
    def resolve_ids(cls, mode: ObsMode | str | Iterable[ObsMode | str]) -> list[int]:
        """Resolve one or more mode enums, names, ADES codes, or descriptions to integer IDs."""
        items = [mode] if isinstance(mode, (cls, str)) else list(mode)
        target_ids: set[int] = set()
        for item in items:
            if isinstance(item, cls):
                target_ids.add(item.id)
                continue
            key = str(item)
            matched = False
            for candidate in cls:
                if key == candidate.name or key == candidate.ades_mode or key == candidate.desc:
                    target_ids.add(candidate.id)
                    matched = True
            if not matched:
                raise ValueError(f"Unknown observation mode selector: {item!r}.")
        return sorted(target_ids)


class ObserverType(Enum):
    GROUND_FIXED = (1, "fixed-ground")
    GROUND_ROVING = (2, "roving-ground")
    SPACE_BASED = (3, "space")

    __id_lookup = {}

    def __init__(self, id: int, label: str):
        self.id = id
        self.label = label

    @classmethod
    def from_ades_sys(cls, sys: str | float | None) -> ObserverType:
        if (isinstance(sys, float) and math.isnan(sys)) or (sys is None):
            return cls.GROUND_FIXED
        if sys == "WGS84":
            return cls.GROUND_ROVING
        if sys in ("ICRFAU", "ICRFKM", "ICRF_AU", "ICRF_KM"):
            return cls.SPACE_BASED
        raise ValueError(f"Unknown observer type: {sys}")

    @classmethod
    def from_ids(cls, ids) -> list[ObserverType]:
        if not cls.__id_lookup:
            cls.__id_lookup = {t.id: t for t in cls}
        try:
            return [cls.__id_lookup[int(val)] for val in np.asarray(ids)]
        except KeyError as e:
            raise ValueError(f"Unknown observer type: {e}")


ADES_OBS_NOTE_INFO = {
    "A": "Earlier approximate position inferior",
    "a": "Sense of motion ambiguous",
    "B": "Bright sky/black or dark plate",
    "b": "Bad seeing",
    "c": "Crowded star field",
    "D": "Declination uncertain",
    "d": "Diffuse image",
    "E": "At or near edge of plate/frame",
    "e": "Extrapolation to zero aperture technique used",
    "F": "Faint image",
    "f": "Involved with emulsion, plate or CCD flaw",
    "G": "Poor guiding",
    "g": "No guiding",
    "H": "Hand measurement of CCD image",
    "h": "Observed through cloud/haze",
    "I": "Involved with star",
    "i": "Inkdot measured",
    "L": "Color corrected observations",
    "K": "Stacked image",
    "k": "Stare-mode observation by scanning system",
    "M": "Measurement difficult",
    "m": "Image tracked on object motion",
    "N": "Near edge of plate, measurement uncertain",
    "n": "Normal place",
    "O": "Image out of focus",
    "o": "Plate measured in one direction only",
    "P": "Position uncertain",
    "p": "Poor image",
    "R": "Right ascension uncertain",
    "r": "Poor distribution of reference stars",
    "S": "Poor sky",
    "s": "Streaked image",
    "T": "Time uncertain",
    "t": "Trailed image",
    "U": "Uncertain image",
    "u": "Unconfirmed image",
    "V": "Very faint image",
    "W": "Weak image",
    "w": "Weak solution",
    "Z": "astrometry from F51, F52, G96, I41, 703 (large surveys without program codes) reported by a non-survey measurerer/pipeline",
}


class TypedObservationData(ABC):
    """Abstract base for immutable single-type observation tables.

    Subclasses (:class:`OpticalObservationData` and :class:`RadarObservationData`)
    declare ``_OBS_TYPE``, ``_ARRAY_FIELDS``, and ``_STR_FIELDS`` to inherit
    unified length, validation, cached site-key parsing, slicing, concatenation,
    common metadata filtering, index reassignment, and formatting.
    """

    _OBS_TYPE: ClassVar[ObsType]
    _ARRAY_FIELDS: ClassVar[tuple[str, ...]]
    _STR_FIELDS: ClassVar[tuple[str, ...]] = ()

    t: Time
    obs_mode_ids: Int[np.ndarray, "N"]
    values: np.ndarray
    uncertainties: np.ndarray
    rx_codes: Shaped[np.ndarray, "N"]
    indices: Int[np.ndarray, "N"]

    def _validate_aligned_fields(self, n: int) -> None:
        """Coerce and verify ``t``, ``indices``, ``obs_mode_ids``, and all array fields."""
        if len(self.t.shape) != 1 or int(self.t.shape[0]) != n:
            raise ValueError(f"`t` must have shape ({n},), got {self.t.shape}.")
        idx_arr = np.asarray(self.indices, dtype=int)
        if idx_arr.ndim != 1 or idx_arr.shape[0] != n:
            raise ValueError(f"`indices` must have shape ({n},), got {idx_arr.shape}.")
        mode_arr = np.asarray(self.obs_mode_ids, dtype=int)
        if mode_arr.ndim != 1 or mode_arr.shape[0] != n:
            raise ValueError(f"`obs_mode_ids` must have shape ({n},), got {mode_arr.shape}.")
        object.__setattr__(self, "indices", idx_arr)
        object.__setattr__(self, "obs_mode_ids", mode_arr)

        str_fields = set(self._STR_FIELDS)
        for field_name in self._ARRAY_FIELDS:
            if field_name == "obs_mode_ids":
                continue
            raw_val = getattr(self, field_name)
            if field_name in str_fields:
                object.__setattr__(self, field_name, _normalize_str_1d(field_name, raw_val, n))
            else:
                arr = np.asarray(raw_val)
                if arr.ndim < 1 or arr.shape[0] != n:
                    raise ValueError(
                        f"`{field_name}` must have leading dimension {n}, got shape {arr.shape}."
                    )

    @cached_property
    def parsed_site_keys(self) -> SiteKeyBatch:
        """Return cached parsed observer keys derived once from ``rx_codes``."""
        return parse_site_keys(self.rx_codes)

    @property
    def shape(self) -> tuple[int]:
        """Return the table shape ``(N,)``."""
        return (len(self),)

    @property
    def obs_type_ids(self) -> Int[np.ndarray, "N"]:
        """Return the constant :class:`ObsType` ID array aligned with this table."""
        return np.full(len(self), self._OBS_TYPE.id, dtype=int)

    @property
    def obs_types(self) -> list[ObsType]:
        """Return the resolved :class:`ObsType` list aligned with this table."""
        return [self._OBS_TYPE] * len(self)

    @property
    def obs_modes(self) -> list[ObsMode]:
        """Return the resolved :class:`ObsMode` list aligned with this table."""
        return ObsMode.from_ids(self.obs_mode_ids)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def with_indices(self, indices: Int[np.ndarray, "N"]) -> Self:
        """Return a shallow copy with updated ``indices``."""
        new_indices = np.asarray(indices, dtype=int)
        if new_indices.shape != (len(self),):
            raise ValueError(f"`indices` must have shape ({len(self)},), got {new_indices.shape}.")
        return dataclass_replace(self, indices=new_indices)

    def __getitem__(self, idx) -> Self:
        if isinstance(idx, (bool, np.bool_)):
            raise TypeError(f"Boolean scalar indexing is not supported on {self.__class__.__name__}.")
        if isinstance(idx, (int, np.integer)):
            n = len(self)
            pos = int(idx)
            if pos < 0:
                pos += n
            if not (0 <= pos < n):
                raise IndexError(f"Index {int(idx)} is out of bounds for {self.__class__.__name__} of length {n}.")
            idx = slice(pos, pos + 1)
        kwargs: dict[str, object] = {
            "t": self.t[idx],
            "indices": self.indices[idx],
        }
        for field_name in self._ARRAY_FIELDS:
            kwargs[field_name] = getattr(self, field_name)[idx]
        return self.__class__(**kwargs)

    @classmethod
    def concat(cls, tables: Sequence[Self]) -> Self:
        """Concatenate one or more tables of the same type in sequence order."""
        if not tables:
            raise ValueError(f"`tables` must contain at least one {cls.__name__}.")
        for tbl in tables:
            if not isinstance(tbl, cls):
                raise TypeError(f"All tables must be {cls.__name__}, got {type(tbl).__name__}.")
        non_empty = [tbl for tbl in tables if len(tbl) > 0]
        if not non_empty:
            return tables[0]
        if len(non_empty) == 1:
            return non_empty[0]
        kwargs: dict[str, object] = {
            "t": _concat_times([tbl.t for tbl in non_empty]),
            "indices": np.concatenate([tbl.indices for tbl in non_empty], axis=0),
        }
        for field_name in cls._ARRAY_FIELDS:
            kwargs[field_name] = np.concatenate([getattr(tbl, field_name) for tbl in non_empty], axis=0)
        return cls(**kwargs)

    def _common_filter_mask(
        self,
        *,
        observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> Bool[np.ndarray, "N"]:
        """Build a boolean mask for metadata selectors shared by all observation types."""
        mask = _epoch_mask(self.t, date=date, before=before, after=after)
        if observatory is not None:
            mask &= _observatory_mask(self.rx_codes, observatory, parsed=self.parsed_site_keys)
        if mode is not None:
            mask &= np.isin(self.obs_mode_ids, ObsMode.resolve_ids(mode))
        return mask

    @abstractmethod
    def to_dataframe(self) -> pd.DataFrame:
        """Convert this single-type table to a pandas DataFrame."""

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [
                ("num_observations", str(len(self))),
                ("ut_start_jd", _format_time_bound(self.t.ut.jd, "min")),
                ("ut_end_jd", _format_time_bound(self.t.ut.jd, "max")),
            ],
        )


@dataclass(frozen=True, eq=False)
class OpticalObservationData(TypedObservationData):
    """Immutable single-target optical observation table.

    Parameters
    ----------
    t : Time
        Observation epochs with shape ``(N,)``.
    trk_ids : array-like of str
        Tracklet identifiers aligned with ``t``.
    obs_mode_ids : Int[np.ndarray, "N"]
        Internal :class:`ObsMode` identifiers.
    values : Float[np.ndarray, "N 2"]
        Angular observations ``(ra, dec)`` in radians.
    uncertainties : Float[np.ndarray, "N 2"]
        Reported angular uncertainties ``(sigma_ra, sigma_dec)`` in radians.
    correlations : Float[np.ndarray, "N"]
        RA/Dec correlation coefficients strictly in ``(-1, 1)``.
    time_uncertainties : Float[np.ndarray, "N"]
        Reported timestamp uncertainties in seconds (``NaN`` if absent).
    rx_codes : array-like of str
        Canonical observer keys (observatory codes, roving ``code @ lon, lat, alt``,
        or space ``code # x, y, z``).
    program_codes : array-like of str
        ADES program codes.
    catalog_codes : array-like of str
        Reference star catalog codes.
    note_codes : array-like of str
        ADES note code strings.
    magnitudes : Float[np.ndarray, "N"]
        Reported apparent magnitudes (``NaN`` if absent).
    band_codes : array-like of str
        Photometric filter/band codes.
    sub_frames : array-like of str
        ADES ``subFrm`` submission frame labels.
    indices : Int[np.ndarray, "N"]
        Stable integer observation indices in the parent dataset.
    """

    _OBS_TYPE: ClassVar[ObsType] = ObsType.OPTICAL
    _ARRAY_FIELDS: ClassVar[tuple[str, ...]] = (
        "trk_ids",
        "obs_mode_ids",
        "values",
        "uncertainties",
        "correlations",
        "time_uncertainties",
        "rx_codes",
        "program_codes",
        "catalog_codes",
        "note_codes",
        "magnitudes",
        "band_codes",
        "sub_frames",
    )
    _STR_FIELDS: ClassVar[tuple[str, ...]] = (
        "trk_ids",
        "rx_codes",
        "program_codes",
        "catalog_codes",
        "note_codes",
        "band_codes",
        "sub_frames",
    )

    t: Time
    trk_ids: Shaped[np.ndarray, "N"]
    obs_mode_ids: Int[np.ndarray, "N"]
    values: Float[np.ndarray, "N 2"]
    uncertainties: Float[np.ndarray, "N 2"]
    correlations: Float[np.ndarray, "N"]
    time_uncertainties: Float[np.ndarray, "N"]
    rx_codes: Shaped[np.ndarray, "N"]
    program_codes: Shaped[np.ndarray, "N"]
    catalog_codes: Shaped[np.ndarray, "N"]
    note_codes: Shaped[np.ndarray, "N"]
    magnitudes: Float[np.ndarray, "N"]
    band_codes: Shaped[np.ndarray, "N"]
    sub_frames: Shaped[np.ndarray, "N"]
    indices: Int[np.ndarray, "N"]

    def __post_init__(self) -> None:
        values_arr = np.asarray(self.values, dtype=float)
        if values_arr.ndim != 2 or values_arr.shape[1] != 2:
            raise ValueError(f"`values` must have shape (N, 2), got {values_arr.shape}.")
        n = int(values_arr.shape[0])

        uncertainties_arr = np.asarray(self.uncertainties, dtype=float)
        if uncertainties_arr.shape != values_arr.shape:
            raise ValueError(f"`uncertainties` must have shape {values_arr.shape}, got {uncertainties_arr.shape}.")

        correlations_arr = np.asarray(self.correlations, dtype=float)
        if correlations_arr.ndim == 0 and n == 1:
            correlations_arr = correlations_arr.reshape(1)
        if correlations_arr.shape != (n,):
            raise ValueError(f"`correlations` must have shape ({n},), got {correlations_arr.shape}.")
        if not np.all(np.isfinite(correlations_arr)):
            raise ValueError("`correlations` must contain finite values.")
        if np.any(np.abs(correlations_arr) >= 1.0):
            raise ValueError("`correlations` must be strictly between -1 and 1.")

        time_unc_arr = np.asarray(self.time_uncertainties, dtype=float)
        if time_unc_arr.ndim == 0 and n == 1:
            time_unc_arr = time_unc_arr.reshape(1)
        if time_unc_arr.shape != (n,):
            raise ValueError(f"`time_uncertainties` must have shape ({n},), got {time_unc_arr.shape}.")
        if np.any(time_unc_arr[np.isfinite(time_unc_arr)] < 0.0):
            raise ValueError("`time_uncertainties` must be non-negative where finite.")

        mag_arr = np.asarray(self.magnitudes, dtype=float)
        if mag_arr.ndim == 0 and n == 1:
            mag_arr = mag_arr.reshape(1)
        if mag_arr.shape != (n,):
            raise ValueError(f"`magnitudes` must have shape ({n},), got {mag_arr.shape}.")

        object.__setattr__(self, "values", values_arr)
        object.__setattr__(self, "uncertainties", uncertainties_arr)
        object.__setattr__(self, "correlations", correlations_arr)
        object.__setattr__(self, "time_uncertainties", time_unc_arr)
        object.__setattr__(self, "magnitudes", mag_arr)
        self._validate_aligned_fields(n)

    @cached_property
    def observer_type_ids(self) -> Int[np.ndarray, "N"]:
        """Return cached :class:`ObserverType` integer IDs derived from ``parsed_site_keys``."""
        kind_ids = self.parsed_site_keys.kind_ids
        ids = np.empty(len(kind_ids), dtype=int)
        ids[kind_ids == 0] = ObserverType.GROUND_FIXED.id
        ids[kind_ids == 1] = ObserverType.GROUND_ROVING.id
        ids[kind_ids == 2] = ObserverType.SPACE_BASED.id
        return ids

    @property
    def observer_types(self) -> list[ObserverType]:
        """Return resolved :class:`ObserverType` entries."""
        return ObserverType.from_ids(self.observer_type_ids)

    @property
    def notes(self) -> list[str]:
        """Return expanded human-readable ADES note descriptions."""
        resolved: list[str] = []
        for code_str in self.note_codes:
            if not code_str:
                resolved.append("")
                continue
            resolved.append(
                "; ".join(ADES_OBS_NOTE_INFO.get(ch, f"Unknown note code: {ch}") for ch in code_str)
            )
        return resolved

    @property
    def is_roving(self) -> Bool[np.ndarray, "N"]:
        """Mask roving-observer optical observations."""
        return self.observer_type_ids == ObserverType.GROUND_ROVING.id

    @property
    def is_space(self) -> Bool[np.ndarray, "N"]:
        """Mask space-based optical observations."""
        return self.observer_type_ids == ObserverType.SPACE_BASED.id

    def _filter_indices(
        self,
        *,
        observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> Int[np.ndarray, "K"]:
        mask = self._common_filter_mask(
            observatory=observatory,
            date=date,
            before=before,
            after=after,
            mode=mode,
        )
        if catalog is not None:
            mask &= np.isin(self.catalog_codes, list(_normalize_str_set(catalog)))
        return np.asarray(self.indices[mask], dtype=int)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert this optical table to a pandas DataFrame."""
        import pandas as pd

        frame = pd.DataFrame(
            {
                "index": self.indices,
                "t_ut_jd": np.asarray(self.t.ut.jd),
                "t_iso": np.asarray(self.t.ut.iso_string),
                "trk_id": self.trk_ids,
                "obs_type": [self._OBS_TYPE.label] * len(self),
                "obs_mode": [mode.ades_mode for mode in self.obs_modes],
                "ra_deg": np.rad2deg(self.values[:, 0]),
                "dec_deg": np.rad2deg(self.values[:, 1]),
                "ra_uncertainty_arcsec": np.rad2deg(self.uncertainties[:, 0]) * 3600.0,
                "dec_uncertainty_arcsec": np.rad2deg(self.uncertainties[:, 1]) * 3600.0,
                "ra_dec_correlation": self.correlations,
                "time_uncertainty_s": self.time_uncertainties,
                "rx_code": self.rx_codes,
                "program_code": self.program_codes,
                "catalog_code": self.catalog_codes,
                "note_code": self.note_codes,
                "notes": self.notes,
                "magnitude": self.magnitudes,
                "mag_band_code": self.band_codes,
                "sub_frame": self.sub_frames,
                "observer_type": [obs_t.label for obs_t in self.observer_types],
            }
        )
        return add_observatory_identity_columns(frame, parsed_site_keys=self.parsed_site_keys)


@dataclass(frozen=True, eq=False)
class RadarObservationData(TypedObservationData):
    """Immutable single-target planetary radar observation table.

    Parameters
    ----------
    t : Time
        Observation receive epochs with shape ``(N,)``.
    obs_mode_ids : Int[np.ndarray, "N"]
        Internal radar :class:`ObsMode` identifiers.
    values : Float[np.ndarray, "N"]
        Scalar radar measurements in native units (``us`` for delay, ``Hz`` for Doppler).
    uncertainties : Float[np.ndarray, "N"]
        Reported radar uncertainties aligned with ``values``.
    rx_codes : array-like of str
        Receiver observatory codes.
    tx_codes : array-like of str
        Transmitter observatory codes.
    tx_freq : Float[np.ndarray, "N"]
        Transmitter carrier frequencies in ``Hz``.
    indices : Int[np.ndarray, "N"]
        Stable integer observation indices in the parent dataset.
    """

    _OBS_TYPE: ClassVar[ObsType] = ObsType.RADAR
    _ARRAY_FIELDS: ClassVar[tuple[str, ...]] = (
        "obs_mode_ids",
        "values",
        "uncertainties",
        "rx_codes",
        "tx_codes",
        "tx_freq",
    )
    _STR_FIELDS: ClassVar[tuple[str, ...]] = ("rx_codes", "tx_codes")

    t: Time
    obs_mode_ids: Int[np.ndarray, "N"]
    values: Float[np.ndarray, "N"]
    uncertainties: Float[np.ndarray, "N"]
    rx_codes: Shaped[np.ndarray, "N"]
    tx_codes: Shaped[np.ndarray, "N"]
    tx_freq: Float[np.ndarray, "N"]
    indices: Int[np.ndarray, "N"]

    def __post_init__(self) -> None:
        values_arr = np.asarray(self.values, dtype=float)
        if values_arr.ndim == 0:
            values_arr = values_arr.reshape(1)
        if values_arr.ndim != 1:
            raise ValueError(f"`values` must have shape (N,), got {values_arr.shape}.")
        n = int(values_arr.shape[0])

        unc_arr = np.asarray(self.uncertainties, dtype=float)
        if unc_arr.ndim == 0 and n == 1:
            unc_arr = unc_arr.reshape(1)
        if unc_arr.shape != (n,):
            raise ValueError(f"`uncertainties` must have shape ({n},), got {unc_arr.shape}.")

        freq_arr = np.asarray(self.tx_freq, dtype=float)
        if freq_arr.ndim == 0 and n == 1:
            freq_arr = freq_arr.reshape(1)
        if freq_arr.shape != (n,):
            raise ValueError(f"`tx_freq` must have shape ({n},), got {freq_arr.shape}.")

        object.__setattr__(self, "values", values_arr)
        object.__setattr__(self, "uncertainties", unc_arr)
        object.__setattr__(self, "tx_freq", freq_arr)
        self._validate_aligned_fields(n)

    @property
    def is_delay(self) -> Bool[np.ndarray, "N"]:
        """Mask radar delay observations."""
        return (self.obs_mode_ids == ObsMode.DELAY_CENTER.id) | (self.obs_mode_ids == ObsMode.DELAY_BOUNCE.id)

    @property
    def is_doppler(self) -> Bool[np.ndarray, "N"]:
        """Mask radar Doppler observations."""
        return (self.obs_mode_ids == ObsMode.DOPPLER_CENTER.id) | (self.obs_mode_ids == ObsMode.DOPPLER_BOUNCE.id)

    def _filter_indices(
        self,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> Int[np.ndarray, "K"]:
        mask = self._common_filter_mask(
            observatory=observatory,
            date=date,
            before=before,
            after=after,
            mode=mode,
        )
        if kind is not None:
            if kind == "delay":
                mask &= self.is_delay
            elif kind == "doppler":
                mask &= self.is_doppler
            elif kind != "radar":
                raise ValueError(f"Unsupported radar `kind`: {kind!r}.")
        if tx_observatory is not None:
            mask &= _observatory_mask(self.tx_codes, tx_observatory)
        return np.asarray(self.indices[mask], dtype=int)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert this radar table to a pandas DataFrame."""
        import pandas as pd

        frame = pd.DataFrame(
            {
                "index": self.indices,
                "t_ut_jd": np.asarray(self.t.ut.jd),
                "t_iso": np.asarray(self.t.ut.iso_string),
                "obs_type": [self._OBS_TYPE.label] * len(self),
                "obs_mode": [mode.desc for mode in self.obs_modes],
                "radar_measurement": self.values,
                "radar_uncertainty": self.uncertainties,
                "radar_unit": np.where(self.is_delay, "us", "Hz"),
                "rx_code": self.rx_codes,
                "tx_code": self.tx_codes,
                "tx_freq_hz": self.tx_freq,
            }
        )
        return add_observatory_identity_columns(frame, parsed_site_keys=self.parsed_site_keys)


class ObservationTable(ABC):
    """Abstract base for mixed optical-and-radar observation tables and views.

    Subclasses (:class:`ObservationData` and
    :class:`~difforb.od.result.ResidualTable`) expose their view-scoped
    underlying :class:`ObservationData` via :attr:`_source_observations`, and
    implement minimal template hooks (:meth:`_slice_by_indices`,
    :meth:`to_dataframe`, :meth:`_aggregate_group`, and
    :meth:`_group_metric_columns`) to inherit uniform metadata properties,
    ``select`` / ``drop`` filtering, and ``group_by`` aggregation.
    """

    @property
    @abstractmethod
    def _source_observations(self) -> ObservationData:
        """Return the view-scoped :class:`ObservationData` backing this table."""

    @abstractmethod
    def _slice_by_indices(self, indices: np.ndarray) -> Self:
        """Return a new view sliced to ``indices``."""

    @abstractmethod
    def to_dataframe(self, sort_by: str = "index") -> pd.DataFrame:
        """Export this view to a pandas DataFrame."""

    @abstractmethod
    def _aggregate_group(self, group_df: pd.DataFrame, *, layout: str = "default") -> dict[str, object]:
        """Compute summary metrics for one grouped DataFrame slice."""

    @abstractmethod
    def _group_metric_columns(self, *, layout: str = "default") -> list[str]:
        """Return ordered metric column names produced by :meth:`_aggregate_group`."""

    @property
    def indices(self) -> Int[np.ndarray, "N"]:
        """Return sorted stable observation indices present in this view."""
        return self._source_observations.indices

    def __len__(self) -> int:
        return self.num_observations

    @property
    def num_observations(self) -> int:
        """Return total number of observations in this view."""
        return self.num_optical + self.num_radar

    @property
    def num_optical(self) -> int:
        """Return number of optical observations in this view."""
        return len(self._source_observations.optical)

    @property
    def num_radar(self) -> int:
        """Return number of radar observations in this view."""
        return len(self._source_observations.radar)

    @property
    def has_optical(self) -> bool:
        """Return ``True`` if this view contains optical observations."""
        return self.num_optical > 0

    @property
    def has_radar(self) -> bool:
        """Return ``True`` if this view contains radar observations."""
        return self.num_radar > 0

    @property
    def is_mixed(self) -> bool:
        """Return ``True`` if this view contains both optical and radar observations."""
        return self.has_optical and self.has_radar

    def _time_bound(self, bound: str) -> Time:
        src = self._source_observations
        candidates: list[Time] = []
        if len(src.optical) > 0:
            candidates.append(src.optical.t)
        if len(src.radar) > 0:
            candidates.append(src.radar.t)
        if not candidates:
            raise ValueError(f"{self.__class__.__name__} does not contain any observations.")

        best_scalar: Time | None = None
        best_jd: float | None = None
        for candidate in candidates:
            jds = np.asarray(candidate.tt.jd, dtype=float)
            pos = int(np.argmin(jds) if bound == "min" else np.argmax(jds))
            jd_val = float(jds[pos])
            if best_jd is None or (jd_val < best_jd if bound == "min" else jd_val > best_jd):
                best_scalar = candidate[pos]
                best_jd = jd_val
        assert best_scalar is not None
        return best_scalar

    @property
    def t_start(self) -> Time:
        """Return the earliest observation epoch in this view."""
        return self._time_bound("min")

    @property
    def t_end(self) -> Time:
        """Return the latest observation epoch in this view."""
        return self._time_bound("max")

    def _filter_extra_indices(self, indices: np.ndarray, **extra_filters) -> np.ndarray:
        """Filter ``indices`` further using subclass-specific criteria beyond base observation metadata."""
        if extra_filters:
            unknown = ", ".join(sorted(extra_filters))
            raise TypeError(f"{self.__class__.__name__} got unexpected filter argument(s): {unknown}.")
        return indices

    def _filter_indices(
        self,
        indices: int | Iterable[int] | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
        **extra_filters,
    ) -> np.ndarray:
        """Return sorted ``indices`` in ``self`` satisfying all base and subclass filters (AND)."""
        has_meta = any(
            v is not None
            for v in (kind, observatory, tx_observatory, date, before, after, catalog, mode)
        )
        has_extra = any(v is not None for v in extra_filters.values())
        if indices is None and not has_meta and not has_extra:
            raise ValueError("Provide `indices` and/or at least one filter.")

        # Eagerly validate base selectors so invalid values fail consistently even on empty tables.
        if kind is not None and kind not in _VALID_KINDS:
            raise ValueError(
                f"`kind` must be one of {{None, 'optical', 'radar', 'delay', 'doppler'}}, got {kind!r}."
            )
        if mode is not None:
            ObsMode.resolve_ids(mode)
        if before is not None:
            _time_bound_to_ut_jd(before)
        if after is not None:
            _time_bound_to_ut_jd(after)
        target_ids = _normalize_indices(indices) if indices is not None else None

        filtered = np.asarray(self.indices, dtype=int)
        if filtered.size > 0 and target_ids is not None:
            filtered = filtered[np.isin(filtered, target_ids)]

        if filtered.size > 0 and has_meta:
            src = self._source_observations
            parts: list[np.ndarray] = []
            include_optical = kind in (None, "optical") and tx_observatory is None
            include_radar = kind in (None, "radar", "delay", "doppler") and catalog is None
            if include_optical and len(src.optical) > 0:
                parts.append(
                    src.optical._filter_indices(
                        observatory=observatory,
                        date=date,
                        before=before,
                        after=after,
                        catalog=catalog,
                        mode=mode,
                    )
                )
            if include_radar and len(src.radar) > 0:
                parts.append(
                    src.radar._filter_indices(
                        kind=kind if kind in ("radar", "delay", "doppler") else None,
                        observatory=observatory,
                        tx_observatory=tx_observatory,
                        date=date,
                        before=before,
                        after=after,
                        mode=mode,
                    )
                )
            if not parts:
                filtered = np.empty(0, dtype=int)
            else:
                meta_ids = np.unique(np.concatenate(parts, axis=0))
                filtered = filtered[np.isin(filtered, meta_ids)]

        filtered = np.sort(np.unique(filtered))
        return self._filter_extra_indices(filtered, **extra_filters)

    def _apply_filter(self, indices=None, *, invert: bool = False, **filters) -> Self:
        """Shared implementation for :meth:`select` and :meth:`drop`."""
        filtered = self._filter_indices(indices, **filters)
        if not invert:
            return self._slice_by_indices(filtered)
        current = self.indices
        return self._slice_by_indices(current[~np.isin(current, filtered)])

    def select(
        self,
        indices: int | Iterable[int] | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> Self:
        """Return a new view keeping observations matching all provided criteria (AND).

        Parameters
        ----------
        indices : int or iterable of int, optional
            Stable observation indices to intersect with the remaining filters.
        kind : {"optical", "radar", "delay", "doppler"}, optional
            Observation modality or radar measurement subtype.
        observatory : str or iterable of str, optional
            Observatory code(s), raw observer key(s), or identity key(s).
        tx_observatory : str or iterable of str, optional
            Radar transmitter observatory selector.
        date : str, optional
            UTC ISO date prefix (for example ``"2025-01-28"`` or ``"2025-01"``).
        before : Time or str or float, optional
            Exclusive upper UT epoch bound (``Time``, ISO string, or UT JD).
        after : Time or str or float, optional
            Inclusive lower UT epoch bound (``Time``, ISO string, or UT JD).
        catalog : str or iterable of str, optional
            Optical reference star catalog code(s).
        mode : ObsMode or str or iterable, optional
            Observation mode enum(s), name(s), ADES code(s), or description(s).

        Returns
        -------
        Self
            Filtered view preserving stable observation ``indices``.

        Raises
        ------
        ValueError
            If no selector is provided or any filter value is invalid.
        """
        return self._apply_filter(
            indices,
            invert=False,
            kind=kind,
            observatory=observatory,
            tx_observatory=tx_observatory,
            date=date,
            before=before,
            after=after,
            catalog=catalog,
            mode=mode,
        )

    def drop(
        self,
        indices: int | Iterable[int] | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> Self:
        """Return a new view removing observations matching all provided criteria (AND).

        Accepts the exact same filter parameters as :meth:`select`.

        Returns
        -------
        Self
            Complement view preserving stable observation ``indices``.

        Raises
        ------
        ValueError
            If no selector is provided or any filter value is invalid.
        """
        return self._apply_filter(
            indices,
            invert=True,
            kind=kind,
            observatory=observatory,
            tx_observatory=tx_observatory,
            date=date,
            before=before,
            after=after,
            catalog=catalog,
            mode=mode,
        )

    def _resolve_group_spec(self, by: str | Iterable[str]) -> _GroupSpec:
        """Resolve ``by`` into a structured :class:`_GroupSpec`."""
        if isinstance(by, str):
            if by == "observatory":
                return _GroupSpec(("observatory", "obs_type"), None, True, "group", "default")
            if by == "tracklet":
                return _GroupSpec(("observatory", "trk_id"), "optical", False, "time", "tracklet")
            raw_keys = [by]
        else:
            raw_keys = [str(k) for k in by]
            if not raw_keys:
                raise ValueError("`by` must specify at least one grouping key.")

        resolved_cols: list[str] = []
        for key in raw_keys:
            col = _GROUP_KEY_ALIASES.get(key, key)
            if col not in resolved_cols:
                resolved_cols.append(col)

        uses_opt = any(col in _OPTICAL_ONLY_COLUMNS for col in resolved_cols)
        uses_rad = any(col in _RADAR_ONLY_COLUMNS for col in resolved_cols)
        if uses_opt and uses_rad:
            raise ValueError(
                f"Cannot combine optical-only and radar-only grouping columns in `by`: {resolved_cols}."
            )
        modality = "optical" if uses_opt else ("radar" if uses_rad else None)
        return _GroupSpec(tuple(resolved_cols), modality, True, "group", "default")

    def _available_group_columns(self) -> set[str]:
        """Return column names valid for ``group_by`` even when the view is empty."""
        return (
            set(_CORE_DATAFRAME_COLUMNS)
            | _OPTICAL_ONLY_COLUMNS
            | _RADAR_ONLY_COLUMNS
            | {"date"}
        )

    def group_by(self, by: str | Iterable[str] = "observatory") -> pd.DataFrame:
        """Aggregate observation statistics grouped by ``by``.

        Parameters
        ----------
        by : str or iterable of str, default="observatory"
            Grouping specification. Built-in semantic keys include
            ``"observatory"`` (groups by ``observatory`` and ``obs_type``),
            ``"tracklet"`` (optical observations grouped by ``observatory`` and
            ``trk_id``), ``"catalog"``, ``"mode"``, ``"date"``, ``"obs_type"``,
            ``"tx_observatory"``, and ``"status"`` (on residual tables). Any
            DataFrame column name or sequence of keys is also accepted.

        Returns
        -------
        pandas.DataFrame
            Summary DataFrame with one row per group.

        Raises
        ------
        ValueError
            If ``by`` is empty, combines incompatible optical-only and
            radar-only columns, or names unknown grouping columns.
        """
        import pandas as pd

        spec = self._resolve_group_spec(by)
        key_cols = list(spec.key_cols)
        view = self.select(kind=spec.modality) if spec.modality is not None else self
        metric_cols = self._group_metric_columns(layout=spec.layout)
        columns = [*key_cols, *metric_cols]

        if len(view) == 0:
            allowed = self._available_group_columns()
            missing = [col for col in key_cols if col not in allowed]
            if missing:
                raise ValueError(
                    f"Unknown grouping column(s) {missing}. Available columns: {sorted(allowed)}."
                )
            return pd.DataFrame(columns=columns)

        df = view.to_dataframe(sort_by=spec.sort_df)
        if "date" in key_cols and "date" not in df.columns:
            df = df.copy()
            df["date"] = df["t_iso"].astype(str).str.slice(0, 10)

        missing = [col for col in key_cols if col not in df.columns]
        if missing:
            raise ValueError(
                f"Unknown grouping column(s) {missing}. Available columns: {list(df.columns)}."
            )

        rows: list[dict[str, object]] = []
        groupby_keys: str | list[str] = key_cols[0] if len(key_cols) == 1 else key_cols
        for group_vals, grp in df.groupby(groupby_keys, sort=spec.sort_groups, dropna=False):
            key_tuple = (group_vals,) if len(key_cols) == 1 else tuple(group_vals)
            entry: dict[str, object] = dict(zip(key_cols, key_tuple))
            entry.update(self._aggregate_group(grp, layout=spec.layout))
            rows.append(entry)
        return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True, eq=False)
class ObservationData(ObservationTable):
    """Immutable single-target observation container holding optical and radar tables.

    Observations in ``optical`` and ``radar`` carry stable integer ``indices``
    that remain preserved under :meth:`select`, :meth:`drop`, :meth:`replace`,
    weighting overrides, and outlier masks.

    Parameters
    ----------
    name : str or None
        Target designation or label.
    optical : OpticalObservationData
        Optical astrometry table.
    radar : RadarObservationData
        Planetary radar delay and Doppler table.
    """

    name: str | None
    optical: OpticalObservationData
    radar: RadarObservationData

    def __post_init__(self) -> None:
        if not isinstance(self.optical, OpticalObservationData):
            raise TypeError(
                f"`optical` must be an OpticalObservationData, got {type(self.optical).__name__}."
            )
        if not isinstance(self.radar, RadarObservationData):
            raise TypeError(
                f"`radar` must be a RadarObservationData, got {type(self.radar).__name__}."
            )
        combined = np.concatenate([self.optical.indices, self.radar.indices], axis=0)
        if combined.size > 0 and np.unique(combined).size != combined.size:
            raise ValueError("`optical.indices` and `radar.indices` must be unique and disjoint.")

    @property
    def _source_observations(self) -> ObservationData:
        return self

    @property
    def indices(self) -> Int[np.ndarray, "N"]:
        """Return all observation indices sorted in ascending order."""
        parts: list[np.ndarray] = []
        if len(self.optical) > 0:
            parts.append(self.optical.indices)
        if len(self.radar) > 0:
            parts.append(self.radar.indices)
        if not parts:
            return np.empty(0, dtype=int)
        return np.sort(np.concatenate(parts, axis=0))

    def _slice_by_indices(self, indices: np.ndarray) -> ObservationData:
        opt_mask = np.isin(self.optical.indices, indices)
        rad_mask = np.isin(self.radar.indices, indices)
        return ObservationData(
            name=self.name,
            optical=self.optical[opt_mask],
            radar=self.radar[rad_mask],
        )

    def _next_index(self) -> int:
        all_indices = self.indices
        return int(all_indices[-1]) + 1 if all_indices.size > 0 else 0

    def _reindexed_from(self, start_index: int) -> ObservationData:
        """Return a copy with contiguous ``indices`` starting at ``start_index``."""
        opt_idx = self.optical.indices
        rad_idx = self.radar.indices
        n_opt = len(opt_idx)
        combined = np.concatenate([opt_idx, rad_idx], axis=0)
        if combined.size == 0:
            return self
        order = np.argsort(combined, kind="stable")
        assigned = np.empty_like(combined)
        assigned[order] = np.arange(start_index, start_index + combined.size, dtype=int)
        return ObservationData(
            name=self.name,
            optical=self.optical.with_indices(assigned[:n_opt]),
            radar=self.radar.with_indices(assigned[n_opt:]),
        )

    def _append_from(self, other: ObservationData, start_index: int) -> ObservationData:
        shifted = other._reindexed_from(start_index)
        return ObservationData(
            name=self.name or other.name,
            optical=OpticalObservationData.concat([self.optical, shifted.optical]),
            radar=RadarObservationData.concat([self.radar, shifted.radar]),
        )

    def __add__(self, other: ObservationData) -> ObservationData:
        """Return a new dataset appending ``other`` while preserving ``self.indices``."""
        if not isinstance(other, ObservationData):
            return NotImplemented
        return self._append_from(other, self._next_index())

    def replace(
        self,
        indices: int | Iterable[int] | None = None,
        observations: ObservationData | None = None,
        *,
        kind: str | None = None,
        observatory: str | Iterable[str] | None = None,
        tx_observatory: str | Iterable[str] | None = None,
        date: str | None = None,
        before: Time | str | float | None = None,
        after: Time | str | float | None = None,
        catalog: str | Iterable[str] | None = None,
        mode: ObsMode | str | Iterable[ObsMode | str] | None = None,
    ) -> ObservationData:
        """Return a new dataset replacing matching observations with ``observations``.

        Untouched observations keep their original ``indices``, and replacement
        observations receive fresh ``indices`` strictly above the previous
        maximum. Deleted indices are never recycled.

        Parameters
        ----------
        indices : int or iterable of int, optional
            Stable observation indices to replace (intersected with filters).
        observations : ObservationData
            Replacement observation dataset to append with fresh indices.
        kind, observatory, tx_observatory, date, before, after, catalog, mode
            Metadata selectors identifying observations to remove before
            appending ``observations`` (identical to :meth:`drop`).

        Returns
        -------
        ObservationData
            Updated dataset containing untouched observations plus reindexed
            replacement observations.

        Raises
        ------
        ValueError
            If ``observations`` is omitted or no target selector is provided.
        TypeError
            If ``observations`` is not an :class:`ObservationData`.
        """
        if observations is None:
            raise ValueError("`observations` must be provided.")
        if not isinstance(observations, ObservationData):
            raise TypeError(f"`observations` must be an ObservationData, got {type(observations).__name__}.")
        next_index = self._next_index()
        dropped = self.drop(
            indices,
            kind=kind,
            observatory=observatory,
            tx_observatory=tx_observatory,
            date=date,
            before=before,
            after=after,
            catalog=catalog,
            mode=mode,
        )
        return dropped._append_from(observations, next_index)

    def to_dataframe(self, sort_by: str = "index") -> pd.DataFrame:
        """Convert this observation dataset to a pandas DataFrame.

        Parameters
        ----------
        sort_by : {"index", "time", "group"}, default="index"
            Sort order of the returned DataFrame: ``"index"`` sorts by stable
            observation ``index``, ``"time"`` sorts chronologically by UT JD,
            and ``"group"`` preserves optical-then-radar storage order.

        Returns
        -------
        pandas.DataFrame
            Observation table with one row per observation.

        Raises
        ------
        ValueError
            If ``sort_by`` is not one of ``{"index", "time", "group"}``.
        """
        import pandas as pd

        frames = []
        if len(self.optical) > 0:
            frames.append(self.optical.to_dataframe())
        if len(self.radar) > 0:
            frames.append(self.radar.to_dataframe())

        if not frames:
            df = pd.DataFrame(columns=list(_CORE_DATAFRAME_COLUMNS))
        else:
            df = pd.concat(frames, axis=0, ignore_index=True, sort=False)

        if sort_by == "index":
            return df.sort_values("index", kind="stable").reset_index(drop=True)
        if sort_by == "time":
            return df.sort_values("t_ut_jd", kind="stable").reset_index(drop=True)
        if sort_by == "group":
            return df.reset_index(drop=True)
        raise ValueError("`sort_by` must be one of {'index', 'time', 'group'}.")

    def _group_metric_columns(self, *, layout: str = "default") -> list[str]:
        if layout == "tracklet":
            return ["num_observations", "t_start_iso", "t_end_iso"]
        return ["num_observations", "t_start_iso", "t_end_iso", "arc_days"]

    def _aggregate_group(self, group_df: pd.DataFrame, *, layout: str = "default") -> dict[str, object]:
        t_jds = group_df["t_ut_jd"].to_numpy(dtype=float)
        i_min = int(np.argmin(t_jds))
        i_max = int(np.argmax(t_jds))
        t_iso = group_df["t_iso"].to_numpy(dtype=str)
        result: dict[str, object] = {
            "num_observations": int(len(group_df)),
            "t_start_iso": str(t_iso[i_min]),
            "t_end_iso": str(t_iso[i_max]),
        }
        if layout != "tracklet":
            result["arc_days"] = float(t_jds[i_max] - t_jds[i_min])
        return result

    def __repr__(self) -> str:
        ut_start_jd = None
        ut_end_jd = None
        if self.num_observations > 0:
            ut_start_jd = format_float_array(self.t_start.ut.jd, precision=9, scientific=False, signed=False)
            ut_end_jd = format_float_array(self.t_end.ut.jd, precision=9, scientific=False, signed=False)
        return build_repr(
            self.__class__.__name__,
            [
                ("name", repr(self.name) if self.name is not None else None),
                ("num_observations", str(self.num_observations)),
                ("num_optical", str(self.num_optical) if self.has_optical else None),
                ("num_radar", str(self.num_radar) if self.has_radar else None),
                ("ut_start_jd", ut_start_jd),
                ("ut_end_jd", ut_end_jd),
                ("optical_shape", format_optional_shape(self.optical.shape)),
                ("radar_shape", format_optional_shape(self.radar.shape)),
            ],
        )
