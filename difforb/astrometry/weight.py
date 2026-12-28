"""Observation-weight policies for optical and radar astrometry.

This module defines the rule and policy layer used to convert reported observation uncertainties into the inverse-variance weights consumed by orbit-determination code. It works on :class:`difforb.astrometry.data.ObservationData` bundles and returns matched uncertainty tables for optical and radar observations.

Optical uncertainties are carried as two-component tangent-plane sigmas in radians, with an optional per-observation correlation coefficient. Radar uncertainties are carried as one scalar sigma per observation in the native measurement unit already stored by the radar observation table. Interactive overrides operate on the stable observation ``indices`` exposed by the observation containers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Self

import numpy as np
import pandas as pd
from jaxtyping import Bool, Float, Shaped

from difforb.astrometry.data import (
    ObsMode,
    ObservationData,
    ObserverType,
    ObsType,
    OpticalObservationData,
)
from difforb.body.site import (
    Site,
    _SITE_TYPE_ROVING_GROUND,
    _SITE_TYPE_SATELLITE,
)
from difforb.core.config import get_data_path
from difforb.core.constants import ARCSEC_TO_DEG, DAY_S
from difforb.core.time.timescale import Time
from difforb.core.validate import normalize_index_tuple

DEFAULT_GENERAL_WEIGHT_SCHEME_FILENAME = str(get_data_path("weights_general.csv", dataset="weights", must_exist=False))
DEFAULT_CCD_WEIGHT_SCHEME_FILENAME = str(get_data_path("weights_ccd.csv", dataset="weights", must_exist=False))


def _nightly_group_keys(obs: OpticalObservationData) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row ``(observatory_identity, night_id)`` keys and nightly counts."""
    n = len(obs)
    if n == 0:
        return np.empty(0, dtype=object), np.empty(0, dtype=int)

    parsed = obs.parsed_site_keys
    jd_ut = np.asarray(obs.t.ut.jd, dtype=np.float64)
    iau_codes = Site._iau_obs_code
    observer_types = np.asarray(obs.observer_type_ids, dtype=int)

    group_keys = np.empty(n, dtype=object)
    for i in range(n):
        kind = int(parsed.kind_ids[i])
        if kind == _SITE_TYPE_SATELLITE or observer_types[i] == ObserverType.SPACE_BASED.id:
            offset = 0.5
        elif kind == _SITE_TYPE_ROVING_GROUND:
            offset = (float(parsed.payload_pos[i, 0]) % 360.0) / 360.0
        else:
            entry = iau_codes.get(parsed.codes[i])
            offset = (float(entry[0]) % 360.0) / 360.0 if (entry is not None and entry[4] != _SITE_TYPE_SATELLITE) else 0.5
        group_keys[i] = (parsed.identity_keys[i], int(np.floor(jd_ut[i] + offset)))

    key_series = pd.Series(group_keys)
    counts = key_series.groupby(key_series).transform("count").to_numpy(dtype=int)
    return group_keys, counts


def _nightly_group_counts(obs: OpticalObservationData) -> np.ndarray:
    """Count rows per observatory and local observing night (or 24h UTC day for space sites)."""
    return _nightly_group_keys(obs)[1]


class WeightRule:
    """Single rule row in a tabular astrometric weighting scheme.

    The rule stores categorical selectors and optional time bounds for one uncertainty assignment. String fields use ``"*"`` as a wildcard and ``"|"`` as an OR separator for multi-valued selectors.
    """
    WILDCARD = "*"
    OR = "|"

    def __init__(self, obs_type: str, obs_mode: str, observer_type: str, obs_note_code: str, site_code: str,
                 program_code: str, catalog_code: str, sub_frame: str, date_min: Time | None,
                 date_max: Time | None,
                 sigma: float, comment: str, priority: int = 0):
        """Initialize a weighting-rule row.

        Parameters
        ----------
        obs_type : str
            Observation-type selector keyed by :class:`difforb.astrometry.data.ObsType`, or ``"*"`` for all types.
        obs_mode : str
            Observation-mode selector keyed by :class:`difforb.astrometry.data.ObsMode`. Multiple values may be joined with ``"|"``.
        observer_type : str
            Observer-type selector keyed by :class:`difforb.astrometry.data.ObserverType`. Multiple values may be joined with ``"|"``.
        obs_note_code : str
            Required substring in the optical note-code field, or ``"*"`` for no filter.
        site_code : str
            Required receiver or site code, or ``"*"`` for no filter.
        program_code : str
            Allowed ADES ``prog`` codes. Multiple two-character values may be joined with ``"|"``.
        catalog_code : str
            Allowed catalog codes. Multiple values may be joined with ``"|"``.
        sub_frame : str
            ADES ``subFrm`` selector for the originally submitted angular frame.
            Multiple values may be joined with ``"|"``.
        date_min : Time or None
            Inclusive lower time bound in ``UTC`` for rule validity.
        date_max : Time or None
            Exclusive upper time bound in ``UTC`` for rule validity.
        sigma : float
            Scalar one-axis optical uncertainty in arcseconds before conversion to radians by the policy.
        comment : str
            Human-readable rule annotation carried from the source table.
        priority : int, default=0
            Application order. Higher-priority rules override lower-priority rules; equal priorities retain CSV row order.
        """
        self.obs_type = obs_type
        self.obs_mode = obs_mode
        self.observer_type = observer_type
        self.obs_note_code = obs_note_code
        self.site_code = site_code
        self.program_code = program_code
        self.catalog_code = catalog_code
        self.sub_frame = sub_frame
        self.date_min = date_min
        self.date_max = date_max
        self.sigma = sigma
        self.comment = comment
        self.priority = priority

    @classmethod
    def from_csv(cls, filepaths: Iterable[str]) -> list["WeightRule"]:
        """Build weighting rules from CSV tables.

        Parameters
        ----------
        filepaths : iterable of str
            Weighting-rule tables to combine. Files use ``"!"`` as the comment prefix.

        Returns
        -------
        list of WeightRule
            Rules in increasing priority, preserving file and row order for ties. Tables without ``priority`` retain their original row order.
        """
        rules = []
        for filepath in filepaths:
            df = pd.read_csv(filepath, comment="!")
            df["priority"] = df.get("priority", 0)
            df = df.where(pd.notnull(df), None)
            for _, row in df.iterrows():
                if row.date_min != cls.WILDCARD:
                    year, month, day = row.date_min.split('-')
                    date_min = Time.from_ut_date(float(year.strip()), float(month.strip()),
                                                 float(day.strip()))
                else:
                    date_min = None
                if row.date_max != cls.WILDCARD:
                    year, month, day = row.date_max.split('-')
                    date_max = Time.from_ut_date(float(year.strip()), float(month.strip()),
                                                 float(day.strip()))
                else:
                    date_max = None
                rules.append(cls(obs_type=row.obs_type, obs_mode=row.obs_mode,
                                 observer_type=row.observer_type, obs_note_code=row.obs_note_code, site_code=row.site_code,
                                 program_code=row.program_code, catalog_code=row.catalog_code,
                                 sub_frame=row.sub_frame,
                                 date_min=date_min, date_max=date_max,
                                 sigma=row.sigma,
                                 comment=row.comment, priority=row.priority))
        return sorted(rules, key=lambda rule: rule.priority)

    def match_mask(self, obs: OpticalObservationData) -> Bool[np.ndarray, "N"]:
        """Return the rows matched by this rule.

        Parameters
        ----------
        obs : OpticalObservationData
            Optical observation table to test. Matching uses observation type, observation mode, observer type, note code, receiver code, program code, catalog code, submitted frame, and optional time bounds.

        Returns
        -------
        Bool[np.ndarray, "N"]
            Boolean mask with one entry per input row. ``True`` marks rows that satisfy every active selector in the rule.

        Notes
        -----
        Time comparisons are performed against the observation epochs stored in ``obs.t``. ``date_min`` is inclusive and ``date_max`` is exclusive.
        """
        mask = np.ones(len(obs), dtype=bool)
        if self.obs_type != self.WILDCARD:
            obs_type_id = ObsType[self.obs_type].id
            if obs._OBS_TYPE.id != obs_type_id:
                return np.zeros(len(obs), dtype=bool)

        if self.obs_mode != self.WILDCARD:
            obs_mode_ids = [ObsMode[m].id for m in self.obs_mode.split(self.OR)]
            mask &= np.isin(obs.obs_mode_ids, obs_mode_ids)

        if self.observer_type != self.WILDCARD:
            observer_type_ids = [ObserverType[t].id for t in self.observer_type.split(self.OR)]
            mask &= np.isin(obs.observer_type_ids, observer_type_ids)

        if self.obs_note_code != self.WILDCARD:
            mask &= np.char.find(obs.note_codes, self.obs_note_code) >= 0

        if self.site_code != self.WILDCARD:
            mask &= np.asarray(obs.parsed_site_keys.codes, dtype=str) == self.site_code

        if self.program_code != self.WILDCARD:
            program_codes = [c for c in self.program_code.split(self.OR)]
            mask &= np.isin(obs.program_codes, program_codes)

        if self.catalog_code != self.WILDCARD:
            catalog_codes = [c for c in self.catalog_code.split(self.OR)]
            mask &= np.isin(obs.catalog_codes, catalog_codes)

        if self.sub_frame != self.WILDCARD:
            sub_frames = [s for s in self.sub_frame.split(self.OR)]
            mask &= np.isin(obs.sub_frames, sub_frames)

        if self.date_min is not None:
            mask &= np.asarray(obs.t >= self.date_min)
        if self.date_max is not None:
            mask &= np.asarray(obs.t < self.date_max)

        return mask

    @staticmethod
    def evaluate(
            obs: OpticalObservationData,
            rules: Iterable["WeightRule"],
            *,
            default_sigma_arcsec: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate weighting rules for an optical observation table.

        Parameters
        ----------
        obs : OpticalObservationData
            Optical observations to match.
        rules : iterable of WeightRule
            Rules in application order. Later matches override earlier ones.
        default_sigma_arcsec : float
            One-axis uncertainty in arcseconds for rows not matched by any rule.

        Returns
        -------
        ndarray, shape (N_optical,)
            One-axis optical uncertainties in radians, before same-night deweighting.
        ndarray, shape (N_optical,)
            Boolean mask of rows matched by any rule.
        """
        optical_sigmas = np.full(len(obs), np.deg2rad(default_sigma_arcsec * ARCSEC_TO_DEG), dtype=float)
        matched_mask = np.zeros(len(obs), dtype=bool)
        for rule in rules:
            rule_mask = rule.match_mask(obs)
            matched_mask |= rule_mask
            optical_sigmas[rule_mask] = np.deg2rad(rule.sigma * ARCSEC_TO_DEG)
        return optical_sigmas, matched_mask


class WeightResult:
    """Resolved uncertainties, correlations, and derived weight matrices."""

    def __init__(
            self,
            optical_uncertainties: Float[np.ndarray, "N_optical 2"],
            radar_uncertainties: Float[np.ndarray, "N_radar"],
            optical_sources: Shaped[np.ndarray, "N_optical"],
            radar_sources: Shaped[np.ndarray, "N_radar"],
            optical_correlations: Float[np.ndarray, "N_optical"],
            optical_time_uncertainties: Float[np.ndarray, "N_optical"],
    ):
        """Initialize a weight-result bundle."""
        optical_uncertainties = np.asarray(optical_uncertainties, dtype=float)
        radar_uncertainties = np.asarray(radar_uncertainties, dtype=float)
        optical_sources = np.asarray(optical_sources)
        radar_sources = np.asarray(radar_sources)
        optical_correlations = np.asarray(optical_correlations, dtype=float)
        optical_time_uncertainties = np.asarray(optical_time_uncertainties, dtype=float)

        if optical_uncertainties.ndim != 2 or optical_uncertainties.shape[1] != 2:
            raise ValueError(
                f"`optical_uncertainties` must have shape (N_optical, 2), got {optical_uncertainties.shape}."
            )
        if radar_uncertainties.ndim != 1:
            raise ValueError(
                f"`radar_uncertainties` must have shape (N_radar,), got {radar_uncertainties.shape}."
            )
        if optical_sources.shape != (optical_uncertainties.shape[0],):
            raise ValueError(
                f"`optical_sources` must have shape ({optical_uncertainties.shape[0]},), got {optical_sources.shape}."
            )
        if radar_sources.shape != (radar_uncertainties.shape[0],):
            raise ValueError(
                f"`radar_sources` must have shape ({radar_uncertainties.shape[0]},), got {radar_sources.shape}."
            )
        if optical_correlations.shape != (optical_uncertainties.shape[0],):
            raise ValueError(
                f"`optical_correlations` must have shape ({optical_uncertainties.shape[0]},), got {optical_correlations.shape}."
            )
        if not np.all(np.isfinite(optical_correlations)):
            raise ValueError("`optical_correlations` must contain finite values.")
        if np.any(np.abs(optical_correlations) >= 1.0):
            raise ValueError("`optical_correlations` must be strictly between -1 and 1.")
        if optical_time_uncertainties.shape != (optical_uncertainties.shape[0],):
            raise ValueError(
                f"`optical_time_uncertainties` must have shape ({optical_uncertainties.shape[0]},), got {optical_time_uncertainties.shape}."
            )
        if np.any(optical_time_uncertainties[np.isfinite(optical_time_uncertainties)] < 0.0):
            raise ValueError("`optical_time_uncertainties` must be non-negative where finite.")

        self.optical_uncertainties = optical_uncertainties
        self.optical_correlations = optical_correlations
        self.optical_time_uncertainties = optical_time_uncertainties
        self.radar_uncertainties = radar_uncertainties
        self.optical_sources = optical_sources
        self.radar_sources = radar_sources

    @staticmethod
    def _covariance_to_uncertainty_components(
            optical_covariances: Float[np.ndarray, "N_optical 2 2"],
    ) -> tuple[Float[np.ndarray, "N_optical 2"], Float[np.ndarray, "N_optical"]]:
        """Return marginal sigmas and correlations from covariance blocks."""
        covariances = np.asarray(optical_covariances, dtype=float)
        if covariances.ndim != 3 or covariances.shape[-2:] != (2, 2):
            raise ValueError(f"`optical_covariances` must have shape (N_optical, 2, 2), got {covariances.shape}.")
        if not np.all(np.isfinite(covariances)):
            raise ValueError("`optical_covariances` must contain finite values.")
        if not np.allclose(covariances, np.swapaxes(covariances, -1, -2)):
            raise ValueError("`optical_covariances` must be symmetric.")
        sigma_x = np.sqrt(covariances[:, 0, 0])
        sigma_y = np.sqrt(covariances[:, 1, 1])
        if np.any(~np.isfinite(sigma_x)) or np.any(~np.isfinite(sigma_y)) or np.any(sigma_x <= 0.0) or np.any(sigma_y <= 0.0):
            raise ValueError("`optical_covariances` must have positive finite marginal variances.")
        correlations = covariances[:, 0, 1] / (sigma_x * sigma_y)
        eps = np.finfo(float).eps
        correlations = np.clip(correlations, -1.0 + eps, 1.0 - eps)
        return np.stack([sigma_x, sigma_y], axis=1), correlations

    @property
    def optical_weights(self) -> Float[np.ndarray, "N_optical 2"]:
        """Return the marginal optical inverse-variance weights."""
        return 1. / (self.optical_uncertainties * self.optical_uncertainties)

    @property
    def optical_covariances(self) -> Float[np.ndarray, "N_optical 2 2"]:
        """Return per-row optical covariance blocks."""
        covariances = np.zeros((len(self.optical_uncertainties), 2, 2), dtype=float)
        sigma_x = self.optical_uncertainties[:, 0]
        sigma_y = self.optical_uncertainties[:, 1]
        covariance_xy = self.optical_correlations * sigma_x * sigma_y
        covariances[:, 0, 0] = sigma_x * sigma_x
        covariances[:, 1, 1] = sigma_y * sigma_y
        covariances[:, 0, 1] = covariance_xy
        covariances[:, 1, 0] = covariance_xy
        return covariances

    def optical_covariances_with_time(self, optical_rates: Float[np.ndarray, "N_optical 2"]) -> Float[
        np.ndarray, "N_optical 2 2"]:
        """Return optical covariance blocks inflated by time uncertainty.

        Parameters
        ----------
        optical_rates : ndarray, shape (N_optical, 2)
            Tangent-plane angular rates in radians per day, ordered as
            ``(ra_dot_cos_dec, dec_dot)``. The rates must use the same angular
            units as ``optical_uncertainties``.

        Returns
        -------
        ndarray, shape (N_optical, 2, 2)
            Optical covariance matrices after adding
            ``rate rate^T * (sigma_time / 86400)^2`` for finite, non-zero time
            uncertainties.
        """
        rates = np.asarray(optical_rates, dtype=float)
        if rates.shape != self.optical_uncertainties.shape:
            raise ValueError(f"`optical_rates` must have shape {self.optical_uncertainties.shape}, got {rates.shape}.")
        covariances = self.optical_covariances.copy()
        finite_mask = np.isfinite(self.optical_time_uncertainties) & (self.optical_time_uncertainties != 0.0)
        if finite_mask.any():
            time_days = self.optical_time_uncertainties[finite_mask] / float(DAY_S)
            covariances[finite_mask] += np.einsum("ni,nj,n->nij", rates[finite_mask], rates[finite_mask], time_days * time_days)
        return covariances

    def with_optical_time_rates(self, optical_rates: Float[np.ndarray, "N_optical 2"]) -> "WeightResult":
        """Return a weight result whose optical covariances include time uncertainty.

        Parameters
        ----------
        optical_rates : ndarray, shape (N_optical, 2)
            Tangent-plane angular rates in radians per day, ordered as
            ``(ra_dot_cos_dec, dec_dot)``.

        Returns
        -------
        WeightResult
            New bundle with effective optical sigmas and correlations derived
            from the time-inflated covariance matrices. The returned
            ``optical_time_uncertainties`` are zeroed because their contribution
            has already been folded into the covariance.
        """
        optical_covariances = self.optical_covariances_with_time(optical_rates)
        optical_uncertainties, optical_correlations = self._covariance_to_uncertainty_components(optical_covariances)
        return WeightResult(
            optical_uncertainties,
            self.radar_uncertainties.copy(),
            self.optical_sources.copy(),
            self.radar_sources.copy(),
            optical_correlations,
            np.zeros_like(self.optical_time_uncertainties),
        )

    @property
    def optical_weight_matrices(self) -> Float[np.ndarray, "N_optical 2 2"]:
        """Return per-row optical weight matrices."""
        weight_matrices = np.zeros((len(self.optical_uncertainties), 2, 2), dtype=float)
        sigma_x = self.optical_uncertainties[:, 0]
        sigma_y = self.optical_uncertainties[:, 1]
        rho = self.optical_correlations
        scale = 1.0 / (1.0 - rho * rho)
        weight_matrices[:, 0, 0] = scale / (sigma_x * sigma_x)
        weight_matrices[:, 1, 1] = scale / (sigma_y * sigma_y)
        off_diag = -rho * scale / (sigma_x * sigma_y)
        weight_matrices[:, 0, 1] = off_diag
        weight_matrices[:, 1, 0] = off_diag
        return weight_matrices

    def optical_weight_matrices_with_time(self, optical_rates: Float[np.ndarray, "N_optical 2"]) -> Float[
        np.ndarray, "N_optical 2 2"]:
        """Return optical inverse-covariance blocks inflated by time uncertainty."""
        return np.linalg.inv(self.optical_covariances_with_time(optical_rates))

    @property
    def radar_weights(self) -> Float[np.ndarray, "N_radar"]:
        """Return radar inverse-variance weights."""
        return 1. / (self.radar_uncertainties * self.radar_uncertainties)

    @property
    def flat_weights(self) -> Float[np.ndarray, "N_flat"]:
        """Return the marginal inverse-variance view in optical-then-radar order."""
        return np.concatenate([self.optical_weights.reshape(-1), self.radar_weights.reshape(-1)], axis=0)


class WeightPolicy(ABC):
    """Abstract interface for mapping observations to weighting results."""

    @abstractmethod
    def weights(self, observations: ObservationData) -> WeightResult:
        """Build modality-specific uncertainties for one observation bundle.

        Parameters
        ----------
        observations : ObservationData
            Single-target observation bundle containing optical and radar modality tables.

        Returns
        -------
        WeightResult
            Resolved uncertainties and derived source labels for the available observations.
        """
        pass


class UnitWeightPolicy(WeightPolicy):
    """Abstract base class for single-source deterministic weighting policies.

    Subclasses implement :attr:`source_name` and :meth:`weights` to compute
    optical and radar measurement uncertainties from one weighting scheme.
    """

    @property
    def name(self) -> str:
        """Return a human-readable policy name."""
        return self.__class__.__name__

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Return the source label attached to uncertainties from this policy."""
        pass


_EMPTY_SELECTIONS: Mapping[int, UnitWeightPolicy] = MappingProxyType({})
_EMPTY_OPTICAL_MANUAL: Mapping[int, tuple[float, float, float]] = MappingProxyType({})
_EMPTY_RADAR_MANUAL: Mapping[int, float] = MappingProxyType({})


@dataclass(frozen=True, init=False)
class InteractiveWeightPolicy(WeightPolicy):
    """Immutable policy composing a default unit policy with per-observation overrides.

    Starts from a default :class:`UnitWeightPolicy` result and replaces selected
    observations with either manual uncertainties or another unit policy. All
    override methods return a new :class:`InteractiveWeightPolicy` instance and
    are keyed by the stable observation ``indices`` stored in the observation
    tables.
    """

    MANUAL_SOURCE = "MANUAL"

    default_policy: UnitWeightPolicy
    additional_policies: tuple[UnitWeightPolicy, ...] = field(default=())
    _selections: Mapping[int, UnitWeightPolicy] = field(default=_EMPTY_SELECTIONS, repr=False)
    _optical_manual: Mapping[int, tuple[float, float, float]] = field(default=_EMPTY_OPTICAL_MANUAL, repr=False)
    _radar_manual: Mapping[int, float] = field(default=_EMPTY_RADAR_MANUAL, repr=False)

    def __init__(
        self,
        default_policy: UnitWeightPolicy,
        additional_policies: Iterable[UnitWeightPolicy] | None = None,
        *,
        _selections: Mapping[int, UnitWeightPolicy] = _EMPTY_SELECTIONS,
        _optical_manual: Mapping[int, tuple[float, float, float]] = _EMPTY_OPTICAL_MANUAL,
        _radar_manual: Mapping[int, float] = _EMPTY_RADAR_MANUAL,
    ) -> None:
        """Initialize an immutable interactive weighting policy.

        Parameters
        ----------
        default_policy : UnitWeightPolicy
            Base policy applied to every observation before overrides are merged in.
        additional_policies : iterable of UnitWeightPolicy, optional
            Optional extra policies evaluated by :meth:`get_all_policy_results`.
        """
        if not isinstance(default_policy, UnitWeightPolicy):
            raise TypeError(f"`default_policy` must be a UnitWeightPolicy, got {type(default_policy).__name__}.")
        extras = tuple(additional_policies) if additional_policies is not None else ()
        for extra in extras:
            if not isinstance(extra, UnitWeightPolicy):
                raise TypeError(f"Each entry in `additional_policies` must be a UnitWeightPolicy, got {type(extra).__name__}.")
        object.__setattr__(self, "default_policy", default_policy)
        object.__setattr__(self, "additional_policies", extras)
        object.__setattr__(self, "_selections", MappingProxyType(dict(_selections)))
        object.__setattr__(self, "_optical_manual", MappingProxyType(dict(_optical_manual)))
        object.__setattr__(self, "_radar_manual", MappingProxyType(dict(_radar_manual)))

    @property
    def available_policies(self) -> tuple[UnitWeightPolicy, ...]:
        """Return unique default, registered, and override policies in order."""
        ordered: list[UnitWeightPolicy] = [self.default_policy]
        for policy in (*self.additional_policies, *self._selections.values()):
            if policy not in ordered:
                ordered.append(policy)
        return tuple(ordered)

    @property
    def name(self) -> str:
        """Return a human-readable policy name."""
        return "Interactive Weight"

    def get_all_policy_results(self, observations: ObservationData) -> dict[WeightPolicy, WeightResult]:
        """Evaluate every available unit policy on one observation bundle.

        Parameters
        ----------
        observations : ObservationData
            Observation bundle to evaluate.

        Returns
        -------
        dict[WeightPolicy, WeightResult]
            Mapping from policy object to its resolved uncertainty bundle.
        """
        return {policy: policy.weights(observations) for policy in self.available_policies}

    @staticmethod
    def _normalize_indices(indices: int | Iterable[int]) -> tuple[int, ...]:
        """Convert scalar or iterable index input to a tuple of Python integers."""
        return normalize_index_tuple("indices", indices)

    def with_policy(self, indices: int | Iterable[int], policy: UnitWeightPolicy) -> Self:
        """Return a new policy assigning ``policy`` to specific observations.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to override.
        policy : UnitWeightPolicy
            Unit weighting policy whose uncertainties should replace the default
            result on those observations.

        Returns
        -------
        Self
            Updated immutable weighting policy.
        """
        if not isinstance(policy, UnitWeightPolicy):
            raise TypeError(f"`policy` must be a UnitWeightPolicy, got {type(policy).__name__}.")
        selections = dict(self._selections)
        optical_manual = dict(self._optical_manual)
        radar_manual = dict(self._radar_manual)
        for idx in self._normalize_indices(indices):
            selections[idx] = policy
            optical_manual.pop(idx, None)
            radar_manual.pop(idx, None)
        return self.__class__(
            self.default_policy,
            self.additional_policies,
            _selections=selections,
            _optical_manual=optical_manual,
            _radar_manual=radar_manual,
        )

    def with_manual_optical(
        self,
        indices: int | Iterable[int],
        ra_unc: float,
        dec_unc: float,
        correlation: float = 0.0,
    ) -> Self:
        """Return a new policy setting manual optical sigmas for specific observations.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to override.
        ra_unc : float
            Right-ascension sigma in radians.
        dec_unc : float
            Declination sigma in radians.
        correlation : float, default=0.0
            Correlation coefficient for the two tangent-plane components.

        Returns
        -------
        Self
            Updated immutable weighting policy.
        """
        selections = dict(self._selections)
        optical_manual = dict(self._optical_manual)
        radar_manual = dict(self._radar_manual)
        for idx in self._normalize_indices(indices):
            selections.pop(idx, None)
            radar_manual.pop(idx, None)
            optical_manual[idx] = (float(ra_unc), float(dec_unc), float(correlation))
        return self.__class__(
            self.default_policy,
            self.additional_policies,
            _selections=selections,
            _optical_manual=optical_manual,
            _radar_manual=radar_manual,
        )

    def with_manual_radar(self, indices: int | Iterable[int], unc: float) -> Self:
        """Return a new policy setting manual radar sigmas for specific observations.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to override.
        unc : float
            Radar sigma in the native unit of the stored radar measurement.

        Returns
        -------
        Self
            Updated immutable weighting policy.
        """
        selections = dict(self._selections)
        optical_manual = dict(self._optical_manual)
        radar_manual = dict(self._radar_manual)
        for idx in self._normalize_indices(indices):
            selections.pop(idx, None)
            optical_manual.pop(idx, None)
            radar_manual[idx] = float(unc)
        return self.__class__(
            self.default_policy,
            self.additional_policies,
            _selections=selections,
            _optical_manual=optical_manual,
            _radar_manual=radar_manual,
        )

    def restore(self, indices: int | Iterable[int]) -> Self:
        """Return a new policy removing overrides for ``indices``.

        Parameters
        ----------
        indices : int or iterable of int
            Stable observation indices to reset back to ``default_policy``.

        Returns
        -------
        Self
            Updated immutable weighting policy.
        """
        selections = dict(self._selections)
        optical_manual = dict(self._optical_manual)
        radar_manual = dict(self._radar_manual)
        for idx in self._normalize_indices(indices):
            selections.pop(idx, None)
            optical_manual.pop(idx, None)
            radar_manual.pop(idx, None)
        return self.__class__(
            self.default_policy,
            self.additional_policies,
            _selections=selections,
            _optical_manual=optical_manual,
            _radar_manual=radar_manual,
        )

    def clear(self) -> Self:
        """Return a new policy with all per-observation overrides cleared."""
        return self.__class__(self.default_policy, self.additional_policies)

    def weights(self, observations: ObservationData) -> WeightResult:
        """Merge the default policy with interactive per-observation overrides.

        Parameters
        ----------
        observations : ObservationData
            Observation bundle to weight.

        Returns
        -------
        WeightResult
            Weight bundle obtained from the default policy after manual overrides and selected policy substitutions have been applied per observation.

        Notes
        -----
        Manual overrides take precedence over selected alternate policies. If an alternate policy returns ``NaN`` for an observation, the default-policy uncertainty is kept for that observation.
        """
        used_policies = set(self._selections.values())
        used_policies.add(self.default_policy)

        all_results = {p: p.weights(observations) for p in used_policies}

        default_result = all_results[self.default_policy]
        optical_unc = default_result.optical_uncertainties.copy()
        optical_corr = default_result.optical_correlations.copy()
        optical_time_unc = default_result.optical_time_uncertainties.copy()
        optical_source = np.asarray(default_result.optical_sources, dtype=object).copy()
        radar_unc = default_result.radar_uncertainties.copy()
        radar_source = np.asarray(default_result.radar_sources, dtype=object).copy()

        def apply_optical_overrides(optical_obs, unc, corr, time_unc, source):
            if len(optical_obs) == 0:
                return
            for i, idx in enumerate(optical_obs.indices):
                idx = int(idx.item()) if hasattr(idx, "item") else int(idx)
                if idx in self._optical_manual:
                    ra_unc, dec_unc, correlation = self._optical_manual[idx]
                    unc[i] = (ra_unc, dec_unc)
                    corr[i] = correlation
                    time_unc[i] = np.nan
                    source[i] = self.MANUAL_SOURCE
                    continue
                selected_policy = self._selections.get(idx, None)
                if selected_policy is not None:
                    selected_result = all_results[selected_policy]
                    selected_unc = selected_result.optical_uncertainties[i]
                    if not np.isnan(selected_unc).any():
                        unc[i] = selected_unc
                        corr[i] = selected_result.optical_correlations[i]
                        time_unc[i] = selected_result.optical_time_uncertainties[i]
                        source[i] = str(selected_result.optical_sources[i])

        def apply_radar_overrides(radar_obs, unc, source):
            if len(radar_obs) == 0:
                return
            for i, idx in enumerate(radar_obs.indices):
                idx = int(idx.item()) if hasattr(idx, "item") else int(idx)
                if idx in self._radar_manual:
                    unc[i] = self._radar_manual[idx]
                    source[i] = self.MANUAL_SOURCE
                    continue
                selected_policy = self._selections.get(idx, None)
                if selected_policy is not None:
                    selected_result = all_results[selected_policy]
                    selected_unc = selected_result.radar_uncertainties[i]
                    if not np.isnan(selected_unc).any():
                        unc[i] = selected_unc
                        source[i] = str(selected_result.radar_sources[i])

        if observations.has_optical:
            apply_optical_overrides(observations.optical, optical_unc, optical_corr, optical_time_unc, optical_source)
        if observations.has_radar:
            apply_radar_overrides(observations.radar, radar_unc, radar_source)

        return WeightResult(
            optical_unc,
            radar_unc,
            np.asarray(optical_source, dtype=str),
            np.asarray(radar_source, dtype=str),
            optical_corr,
            optical_time_unc,
        )


class ADESWeightPolicy(UnitWeightPolicy):
    """Weighting policy that uses uncertainties reported directly in ADES records.

    Copies reported optical RA/Dec uncertainties, correlations, timing
    uncertainties, and radar uncertainties directly from ``ObservationData``.
    """

    @property
    def name(self) -> str:
        """Return a human-readable policy name."""
        return "ADES Reported"

    @property
    def source_name(self) -> str:
        """Return the source label attached to this policy."""
        return "ADES"

    def weights(self, observations: ObservationData) -> WeightResult:
        """Copy the reported observation uncertainties into a weight result.

        Parameters
        ----------
        observations : ObservationData
            Observation data whose stored uncertainties should be used directly.

        Returns
        -------
        WeightResult
            Weight result built from the optical and radar uncertainties already stored in ``observations``.
        """
        optical_uncertainties = observations.optical.uncertainties.copy()
        optical_correlations = observations.optical.correlations.copy()
        optical_time_uncertainties = observations.optical.time_uncertainties.copy()
        radar_uncertainties = observations.radar.uncertainties.copy()
        optical_sources = np.array([self.source_name] * len(optical_uncertainties))
        radar_sources = np.array([self.source_name] * len(radar_uncertainties))
        return WeightResult(
            optical_uncertainties,
            radar_uncertainties,
            optical_sources,
            radar_sources,
            optical_correlations,
            optical_time_uncertainties,
        )


class CometWeightPolicy(UnitWeightPolicy):
    """Apply general observation rules with a one-arcsecond comet default.

    The shared general table sets the one-axis uncertainty for photographic and other observation types. Unmatched rows retain one arcsecond in both ``RA*cos(dec)`` and declination. CCD observatory, program, and catalog rules are not applied.

    Notes
    -----
    Base uncertainties are multiplied by ``sqrt(N/4)`` if more than four rows share an observatory and local observing night (or 24-hour UTC day for space-based observers), as in :class:`VFCC17WeightPolicy`. Counts use the full supplied optical table, independently of later inlier selection. Radar uncertainties pass through unchanged, and optical correlations and time uncertainties are zero.
    """

    def __init__(self, filepath: str = DEFAULT_GENERAL_WEIGHT_SCHEME_FILENAME):
        """Initialize a comet policy from a general weighting-rule CSV file.

        Parameters
        ----------
        filepath : str, optional
            Replacement for the bundled general rule table. Rows are applied by increasing ``priority``, retaining file order for ties. Without a ``priority`` column, file order is used.
        """
        self.rules = WeightRule.from_csv([filepath])

    @property
    def name(self) -> str:
        """Return a human-readable policy name."""
        return "Comet 1 arcsec"

    @property
    def source_name(self) -> str:
        """Return the source label attached to this policy."""
        return "COMET_1ARCSEC"

    def uncertainties(self, observations: ObservationData) -> Float[np.ndarray, "N_optical 2"]:
        """Return tangent-plane sigmas in radians after same-night deweighting."""
        sigmas, _ = WeightRule.evaluate(observations.optical, self.rules, default_sigma_arcsec=1.0)
        counts = _nightly_group_counts(observations.optical)
        sigmas *= np.sqrt(np.maximum(counts, 4) / 4.0)
        return np.repeat(sigmas[:, None], 2, axis=1)

    def weights(self, observations: ObservationData) -> WeightResult:
        """Resolve optical uncertainties in radians and preserve reported radar errors."""
        optical_uncertainties = self.uncertainties(observations)
        n = len(optical_uncertainties)
        radar_sigmas = observations.radar.uncertainties.copy()
        return WeightResult(
            optical_uncertainties,
            radar_sigmas,
            np.full(n, self.source_name),
            np.full(len(radar_sigmas), "ADES"),
            np.zeros(n),
            np.zeros(n),
        )


class VFCC17WeightPolicy(UnitWeightPolicy):
    """Apply the Vereš-Farnocchia-Chesley-Chamberlin 2017 optical weighting table."""

    def __init__(self, filepath: str | None = None):
        """Initialize the ``VFCC17`` weighting policy from CSV rule tables.

        Parameters
        ----------
        filepath : str, optional
            Complete replacement rule table. By default, the bundled general and CCD tables are combined. Rows are applied by increasing ``priority``, retaining file order for ties. Without a ``priority`` column, file order is used. Files use ``"!"`` as the comment prefix.
        """
        filepaths = [DEFAULT_GENERAL_WEIGHT_SCHEME_FILENAME, DEFAULT_CCD_WEIGHT_SCHEME_FILENAME] if filepath is None else [
            filepath]
        self.rules = WeightRule.from_csv(filepaths)

    @property
    def name(self) -> str:
        """Return a human-readable policy name."""
        return "VFCC17"

    @property
    def source_name(self) -> str:
        """Return the source label attached to this policy."""
        return "VFCC17"

    def uncertainties(self, observations: ObservationData) -> Float[np.ndarray, "N_optical 2"]:
        """Resolve ``VFCC17`` optical sigmas for one observation bundle.

        Parameters
        ----------
        observations : ObservationData
            Observation bundle whose optical observations should be matched against the
            loaded weighting rules.

        Returns
        -------
        Float[np.ndarray, "N_optical 2"]
            Optical sigmas in radians, stored as ``(sigma_ra, sigma_dec)`` with
            one entry per optical observation.

        Notes
        -----
        The rule table stores one optical sigma value in arcseconds per matched row. This method converts that scalar to radians and applies it identically to right ascension and declination.

        The over-observation scaling uses the ``N/4`` rule from
        Vereš et al. (2017): sigmas are multiplied by ``sqrt(N/4)`` when
        ``N > 4``. Here ``N`` counts observations sharing both an observer identity
        and an observing night (cut at local solar noon from observatory east
        longitude for ground observatories, and 24-hour UTC calendar days for
        space-based observers).

        References
        ----------
        1. Vereš, P., Farnocchia, D., Chesley, S. R., & Chamberlin, A. B. (2017). Statistical analysis of astrometric errors for the most productive asteroid surveys. Icarus, 296, 139-149.
        """
        optical_sigmas, matched_mask = WeightRule.evaluate(observations.optical, self.rules, default_sigma_arcsec=0.0)
        n_max = 4
        night_counts = _nightly_group_counts(observations.optical)
        over_mask = (night_counts > n_max) & matched_mask
        optical_sigmas[over_mask] *= np.sqrt(night_counts[over_mask] / n_max)
        return np.repeat(optical_sigmas, 2).reshape(-1, 2)

    def time_uncertainties(self, observations: ObservationData) -> Float[np.ndarray, "N_optical"]:
        """Resolve VFCC17 optical time uncertainties in seconds.

        Missing ordinary optical times receive the default of
        ``1.0`` second. Gaia, occultation, and space-observer observations are left as
        ``NaN`` so downstream covariance inflation skips them.
        """
        time_uncertainties = observations.optical.time_uncertainties.copy()
        if len(time_uncertainties) == 0:
            return time_uncertainties
        site_codes = np.asarray(observations.optical.parsed_site_keys.codes, dtype=str)
        gaia_mask = site_codes == "258"
        occultation_mask = observations.optical.obs_mode_ids == ObsMode.OCCULTATION.id
        space_mask = observations.optical.observer_type_ids == ObserverType.SPACE_BASED.id
        no_default_mask = gaia_mask | occultation_mask | space_mask
        time_uncertainties[no_default_mask] = np.nan
        default_mask = ~np.isfinite(time_uncertainties) & ~no_default_mask
        time_uncertainties[default_mask] = 1.0
        return time_uncertainties

    def weights(self, observations: ObservationData) -> WeightResult:
        """Build a full weight result from the ``VFCC17`` optical sigmas.

        Parameters
        ----------
        observations : ObservationData
            Observation bundle to weight.

        Returns
        -------
        WeightResult
            Weight bundle with ``VFCC17`` optical uncertainties and reported radar uncertainties.
        """
        optical_uncertainties = self.uncertainties(observations)
        optical_correlations = np.zeros(len(optical_uncertainties), dtype=float)
        optical_time_uncertainties = self.time_uncertainties(observations)
        radar_uncertainties = observations.radar.uncertainties.copy()
        optical_sources = np.array([self.source_name] * len(optical_uncertainties))
        radar_sources = np.array(["ADES"] * len(radar_uncertainties))
        return WeightResult(
            optical_uncertainties,
            radar_uncertainties,
            optical_sources,
            radar_sources,
            optical_correlations,
            optical_time_uncertainties,
        )
