"""Astrometric debias maps and debias policies.

This module provides catalog-level (Eggl et al. 2018) and observatory-level
(timestamp bias, DCR, 1st-order VSH proper-motion drift, and hierarchical
observatory/catalog/era/band offsets) optical debiasing policies, as well as
additive policy composition. Astrometric bias arrays are returned in radians in
coordinate space ``(dRA, dDEC)``, and optional timestamp bias arrays in SI
seconds.
"""

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import List, NamedTuple, Tuple, Union

import numpy as np
import pandas as pd
from astropy import units as u
from astropy_healpix import lonlat_to_healpix
from jaxtyping import Float

from difforb.astrometry.data import ObservationData
from difforb.body.site import Site, parse_site_keys
from difforb.core.config import get_data_path, missing_data_message
from difforb.core.constants import ARCSEC_TO_DEG, J2000, RAD_TO_ARCSEC
from difforb.utils import as_str_array

DEFAULT_BIAS_FILENAME = str(get_data_path("debias_2018/bias.dat", dataset="debias2018", must_exist=False))
DEFAULT_OBSERVATORY_DEBIAS_FILENAME = str(
    get_data_path("observatory_debias.json", dataset="observatory-debias", must_exist=False)
)


class AstrometricDebiasMap:
    """Map catalog code and sky position to optical bias values."""

    def __init__(self, bias_data: Float[np.ndarray, "N"], supported_codes: Union[List, np.ndarray],
                 used_codes: Union[List, np.ndarray], n_side: int):
        """Initialize an astrometric debias map.

        Parameters
        ----------
        bias_data : Float[np.ndarray, "N"]
            Bias table with shape ``N_pixel N_catalog 4``. The last axis stores ``dRA``, ``dDEC``, ``dPMRA``, and ``dPMDEC``.
        supported_codes : list or np.ndarray
            Catalog codes in the same order as the table.
        used_codes : list or np.ndarray
            Catalog codes that can be corrected.
        n_side : int
            HEALPix ``NSIDE`` value.
        """
        self.bias_data = bias_data
        self.catalog_codes = as_str_array(supported_codes)
        self.used_catalog_codes = as_str_array(used_codes)
        self.n_side = n_side

    def _get_bias_from_arrays(self, tt_jd: Float[np.ndarray, "N"], ra: Float[np.ndarray, "N"],
                              dec: Float[np.ndarray, "N"], query_codes: Union[List, np.ndarray]) -> \
            Tuple[Float[np.ndarray, "N"], Float[np.ndarray, "N"]]:
        # 1. Mask of observations needed to be debiased
        query_codes = as_str_array(query_codes)
        mask = np.isin(query_codes,
                       self.used_catalog_codes)
        masked_t_jd = tt_jd[mask]
        masked_ra = ra[mask]
        masked_dec = dec[mask]
        masked_query_codes = query_codes[mask]
        # 2. Map ``RA`` and ``DEC`` to the same RING-ordered HEALPix pixels as the debias table.
        pixel_ids = lonlat_to_healpix(
            masked_ra * u.rad,
            masked_dec * u.rad,
            self.n_side,
            order="ring",
        )
        # 3. Get catalog id
        sorter = np.argsort(self.catalog_codes)
        sorted_catalog_ids = np.searchsorted(self.catalog_codes, masked_query_codes, sorter=sorter)
        catalog_ids = sorter[sorted_catalog_ids]
        # 4. Get bias parameter: dRA, dDEC, dPMRA, dPMDEC
        bias_ra = np.zeros_like(ra)
        bias_dec = np.zeros_like(dec)
        dRA, dDEC, dPMRA, dPMDEC = self.bias_data[pixel_ids, catalog_ids].T
        bias_ra[mask] = (
            dRA + (masked_t_jd - J2000) / 365.25 * dPMRA / 1000.0
        ) / np.maximum(np.cos(masked_dec), 1e-6)
        bias_ra = np.deg2rad(bias_ra * ARCSEC_TO_DEG)
        bias_dec[mask] = dDEC + (masked_t_jd - J2000) / 365.25 * dPMDEC / 1000.
        bias_dec = np.deg2rad(bias_dec * ARCSEC_TO_DEG)
        return bias_ra, bias_dec

    def get_bias(self, observations: ObservationData) -> Float[np.ndarray, "N 2"]:
        """Return optical bias arrays for one observation set.

        Parameters
        ----------
        observations : ObservationData
            Observation data for one target.

        Returns
        -------
        Float[np.ndarray, "N 2"]
            Optical bias arrays in radians. Columns are right ascension and
            declination.
        """
        ra_bias, dec_bias = self._get_bias_from_arrays(
            np.asarray(observations.optical.t.tt.jd),
            observations.optical.values[:, 0],
            observations.optical.values[:, 1],
            observations.optical.catalog_codes,
        )
        return np.stack([ra_bias, dec_bias], axis=-1)

    @classmethod
    def from_bias2018(cls, filepath: str = DEFAULT_BIAS_FILENAME) -> 'AstrometricDebiasMap':
        """Build a debias map from the Eggl et al. 2018 table file.

        Parameters
        ----------
        filepath : str, default=DEFAULT_BIAS_FILENAME
            Path to the bias table.

        Returns
        -------
        AstrometricDebiasMap
            Loaded debias map.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(missing_data_message("debias2018", filepath))
        annotation_label = "!"
        nside_pattern = r'NSIDE=\s*(\d+)'
        npix_pattern = r'NPIX=\s*(\d+)'
        supported_catalog_codes = ['USNOA1', 'USNOSA1', 'USNOA2', 'USNOSA2', 'UCAC1', 'Tyc2', 'GSC1.1', 'GSC1.2', 'ACT', 'GSCACT',
                                   'SDSS8',
                                   'USNOB1',
                                   'PPM',
                                   'UCAC4',
                                   'UCAC2', 'PPMXL',
                                   'UCAC3',
                                   'NOMAD',
                                   'CMC14', '2MASS',
                                   'SDSS7', 'CMC15', 'SSTRC4', 'URAT1', 'Gaia1', 'UCAC5']
        used_catalog_codes = ['USNOA1', 'USNOSA1', 'USNOA2', 'USNOSA2', 'UCAC1', 'GSC1.1', 'GSC1.2', 'GSCACT', 'SDSS8', 'USNOB1',
                              'PPM',
                              'UCAC4', 'UCAC2',
                              'PPMXL',
                              'UCAC3',
                              'NOMAD', 'CMC14',
                              '2MASS',
                              'SDSS7',
                              'CMC15', 'SSTRC4', 'URAT1']
        # Read header information
        with open(filepath, 'r') as f:
            for row in f:
                row = row.strip()
                # Empty row
                if not row:
                    continue
                # Annotation row
                if row.startswith(annotation_label):
                    # Extract NSIDE
                    nside_match = re.search(nside_pattern, row)
                    if nside_match:
                        side_num = int(nside_match.group(1))
                    # Extract NPIX
                    npix_match = re.search(npix_pattern, row)
                    if npix_match:
                        pixel_num = int(npix_match.group(1))
                    continue
                break

        # Read bias data
        df = pd.read_csv(filepath, sep=r'\s+', comment=annotation_label, header=None, engine='c')
        bias_data = df.to_numpy()
        bias_data = bias_data.reshape((pixel_num, len(supported_catalog_codes), 4))
        return AstrometricDebiasMap(bias_data, supported_catalog_codes, used_catalog_codes, side_num)


class DebiasResult(NamedTuple):
    """Bias arrays returned by a debias policy.

    Attributes
    ----------
    optical_bias : Float[np.ndarray, "N_optical 2"]
        Coordinate-space astrometric bias ``(dRA, dDEC)`` in radians
        (``observed - true``), subtracted from optical observations.
    optical_time_bias : Float[np.ndarray, "N_optical"] or None, optional
        Systematic timestamp bias in SI seconds (``t_reported - t_true``),
        subtracted from optical observation epochs. ``None`` when no timing
        debias is applied.
    """
    optical_bias: Float[np.ndarray, "N_optical 2"]
    optical_time_bias: Float[np.ndarray, "N_optical"] | None = None


class DebiasPolicy(ABC):
    """Base class for optical debias policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the policy name."""
        pass

    @abstractmethod
    def bias(self, observations: ObservationData) -> DebiasResult:
        """Return optical bias arrays.

        Parameters
        ----------
        observations : ObservationData
            Observation data for one target.

        Returns
        -------
        DebiasResult
            Bias arrays in radians.
        """
        pass

    def __add__(self, other: "DebiasPolicy") -> "CompositeDebiasPolicy":
        """Combine two debias policies into an additive composite policy.

        Parameters
        ----------
        other : DebiasPolicy
            Policy whose optical bias is added to this policy's optical bias.

        Returns
        -------
        CompositeDebiasPolicy
            Combined debias policy.
        """
        if not isinstance(other, DebiasPolicy):
            return NotImplemented
        return CompositeDebiasPolicy((self, other))


class CompositeDebiasPolicy(DebiasPolicy):
    """Additive composition of multiple optical debias policies."""

    def __init__(self, policies: Sequence[DebiasPolicy]):
        """Initialize a composite debias policy.

        Parameters
        ----------
        policies : sequence of DebiasPolicy
            Ordered debias policies whose biases are summed. Nested composite
            policies are flattened.
        """
        flat: list[DebiasPolicy] = []
        for policy in policies:
            if isinstance(policy, CompositeDebiasPolicy):
                flat.extend(policy.policies)
            else:
                flat.append(policy)
        self.policies: tuple[DebiasPolicy, ...] = tuple(flat)

    @property
    def name(self) -> str:
        """Return the composite policy name."""
        return " + ".join(policy.name for policy in self.policies) if self.policies else "Empty"

    def bias(self, observations: ObservationData) -> DebiasResult:
        """Return summed optical bias arrays from all component policies.

        Parameters
        ----------
        observations : ObservationData
            Observation data for one target.

        Returns
        -------
        DebiasResult
            Summed bias arrays in radians.
        """
        total = np.zeros((observations.num_optical, 2), dtype=float)
        total_time_bias: np.ndarray | None = None
        for policy in self.policies:
            res = policy.bias(observations)
            total = total + np.asarray(res.optical_bias, dtype=float)
            if res.optical_time_bias is not None:
                tb = np.asarray(res.optical_time_bias, dtype=float)
                total_time_bias = tb.copy() if total_time_bias is None else (total_time_bias + tb)
        return DebiasResult(total, total_time_bias)


def _dcr_geometry(
        utc_jd: Float[np.ndarray, "M"],
        ra_rad: Float[np.ndarray, "M"],
        dec_rad: Float[np.ndarray, "M"],
        lat_rad: Float[np.ndarray, "M"],
        lon_rad: Float[np.ndarray, "M"],
) -> tuple[Float[np.ndarray, "M"], Float[np.ndarray, "M"]]:
    """Return tangent-plane zenith vector ``(tan(z) sin(q), tan(z) cos(q))``."""
    gmst_rad = np.deg2rad((280.46061837 + 360.98564736629 * (utc_jd - J2000)) % 360.0)
    hour_angle = gmst_rad + lon_rad - ra_rad
    sin_alt = np.sin(lat_rad) * np.sin(dec_rad) + np.cos(lat_rad) * np.cos(dec_rad) * np.cos(hour_angle)
    sin_alt = np.maximum(sin_alt, 0.20)
    g_ra = (np.cos(lat_rad) * np.sin(hour_angle)) / sin_alt
    g_dec = (np.sin(lat_rad) * np.cos(dec_rad) - np.cos(lat_rad) * np.sin(dec_rad) * np.cos(hour_angle)) / sin_alt
    norm = np.hypot(g_ra, g_dec)
    scale = np.minimum(1.0, 4.0 / np.maximum(norm, 1e-12))
    return g_ra * scale, g_dec * scale


def _vsh1_offset(
        ra_rad: Float[np.ndarray, "M"],
        dec_rad: Float[np.ndarray, "M"],
        year: Float[np.ndarray, "M"],
        coeffs: Float[np.ndarray, "M 12"],
        t_ref: float,
) -> tuple[Float[np.ndarray, "M"], Float[np.ndarray, "M"]]:
    """Return 1st-order VSH (glide + rotation) tangent-plane offset in arcseconds."""
    sa = np.sin(ra_rad)
    ca = np.cos(ra_rad)
    sd = np.sin(dec_rad)
    cd = np.cos(dec_rad)
    tau = (year - t_ref) / 10.0
    gx = coeffs[:, 0] + tau * coeffs[:, 6]
    gy = coeffs[:, 1] + tau * coeffs[:, 7]
    gz = coeffs[:, 2] + tau * coeffs[:, 8]
    rx = coeffs[:, 3] + tau * coeffs[:, 9]
    ry = coeffs[:, 4] + tau * coeffs[:, 10]
    rz = coeffs[:, 5] + tau * coeffs[:, 11]
    d_ra = -gx * sa + gy * ca - rx * sd * ca - ry * sd * sa + rz * cd
    d_dec = -gx * sd * ca - gy * sd * sa + gz * cd + rx * sa - ry * ca
    return d_ra, d_dec


def _iso_date_to_jd(date_str: str) -> float:
    """Convert a Gregorian ``YYYY-MM-DD`` date string to UT Julian Date at 00:00:00."""
    parts = date_str.strip().split("-")
    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return float(int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5)


class _TimeBiasRule(NamedTuple):
    start_jd: float
    end_jd: float
    bias_s: float


def _estimate_local_rates_arcsec_per_min(
        ut_jd: Float[np.ndarray, "N"],
        ra_rad: Float[np.ndarray, "N"],
        dec_rad: Float[np.ndarray, "N"],
        obs_codes: Sequence[str],
        indices: Sequence[int],
) -> dict[int, float]:
    """Estimate local sky-plane angular rate (arcsec/min) from neighbor epochs.

    Prefers same-observatory neighbors to avoid topocentric parallax jumps against
    spacecraft observations, falling back to any neighbor within 2 days.
    """
    n = len(ut_jd)
    if n < 2:
        return {}
    order = np.argsort(ut_jd, kind="mergesort")
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)

    t_s = ut_jd[order]
    ra_s = ra_rad[order]
    dec_s = dec_rad[order]
    obs_s = [obs_codes[int(k)] for k in order]
    min_dt = 1.0 / 1440.0  # 60 seconds: avoid noise / tiny dt amplification
    max_dt = 2.0  # days
    rad_to_arcsec = float(RAD_TO_ARCSEC)

    def _find_neighbor(pos: int, require_same_obs: bool) -> tuple[int, float]:
        best_dt = np.inf
        best_j = -1
        target_obs = obs_s[pos]
        for step in (-1, 1):
            j = pos + step
            while 0 <= j < n:
                dt = abs(float(t_s[j] - t_s[pos]))
                if dt > max_dt or dt >= best_dt:
                    break
                if dt >= min_dt and (not require_same_obs or obs_s[j] == target_obs):
                    best_dt = dt
                    best_j = j
                    break
                j += step
        return best_j, best_dt

    rates: dict[int, float] = {}
    for idx in indices:
        pos = int(inv_order[idx])
        best_j, best_dt = _find_neighbor(pos, require_same_obs=True)
        if best_j < 0:
            best_j, best_dt = _find_neighbor(pos, require_same_obs=False)
        if best_j >= 0:
            d_ra = ((float(ra_s[best_j] - ra_s[pos]) + np.pi) % (2.0 * np.pi) - np.pi) * np.cos(
                0.5 * float(dec_s[best_j] + dec_s[pos])
            )
            d_dec = float(dec_s[best_j] - dec_s[pos])
            sep_arcsec = float(np.hypot(d_ra, d_dec)) * rad_to_arcsec
            rates[idx] = sep_arcsec / (best_dt * 1440.0)
    return rates


class ObservatoryDebiasTable:
    """Observatory-level four-component astrometric debias lookup table."""

    def __init__(
            self,
            *,
            vsh: dict[str, dict] | None = None,
            vsh_t_ref: float = 2015.5,
            dcr: dict[str, float] | None = None,
            time_bias: dict[str, Sequence[dict]] | None = None,
            time_bias_max_rate: float = 10.0,
            time_bias_max_shift_arcsec: float | None = 2.0,
            offsets: dict[str, Sequence[dict]] | None = None,
    ):
        """Initialize an observatory debias lookup table.

        Parameters
        ----------
        vsh : dict[str, dict], optional
            Mapping ``"obs|cat" -> {"val": [6 or 12 floats], "bounds"?: [t_min, t_max]}``
            in arcsec (static) and arcsec/10yr (linear drift).
        vsh_t_ref : float, default=2015.5
            Reference epoch (Julian year) for the linear drift terms in ``vsh``.
        dcr : dict[str, float], optional
            Mapping ``"obs|band" -> k`` in arcseconds for ground DCR.
        time_bias : dict[str, sequence of dict], optional
            Mapping ``"obs|cat"`` or ``"obs|cat|band" -> [{"start", "end", "val"}, ...]``
            for systematic timestamp biases (``t_reported - t_true`` in seconds).
        time_bias_max_rate : float, default=10.0
            Maximum sky motion rate (arcsec/min) for applying ``time_bias``.
        time_bias_max_shift_arcsec : float or None, default=2.0
            Maximum induced along-track angular shift ``|bias_s| * rate`` (arcsec)
            for applying ``time_bias``. Set ``None`` to disable.
        offsets : dict[str, sequence of dict], optional
            Mapping ``"obs|cat" -> [{"start"?, "end"?, "val": [dRA_cosDec, dDec]}, ...]``
            for piecewise-constant offsets in arcseconds.
        """
        self.vsh_t_ref = float(vsh_t_ref)
        self.vsh: dict[str, tuple[float, ...]] = {}
        self.vsh_bounds: dict[str, tuple[float, float]] = {}
        if vsh:
            for k, entry in vsh.items():
                sk = str(k)
                arr = [float(x) for x in entry["val"]]
                if len(arr) == 6:
                    arr.extend([0.0] * 6)
                self.vsh[sk] = tuple(arr[:12])
                bnds = entry.get("bounds")
                if bnds is not None:
                    self.vsh_bounds[sk] = (float(bnds[0]), float(bnds[1]))
        self.dcr = {str(k): float(v) for k, v in (dcr or {}).items()}
        self.time_bias_max_rate = float(time_bias_max_rate)
        self.time_bias_max_shift_arcsec = (
            None if time_bias_max_shift_arcsec is None else float(time_bias_max_shift_arcsec)
        )
        self.time_bias: dict[str, list[dict]] = {}
        self._time_bias_rules: dict[str, tuple[_TimeBiasRule, ...]] = {}
        self._time_bias_obs: set[str] = set()
        if time_bias:
            for key_raw, raw_rules in time_bias.items():
                key = str(key_raw)
                cleaned: list[dict] = []
                compiled: list[_TimeBiasRule] = []
                for rule in raw_rules:
                    cleaned.append(dict(rule))
                    start_s = rule.get("start")
                    end_s = rule.get("end")
                    compiled.append(
                        _TimeBiasRule(
                            start_jd=_iso_date_to_jd(str(start_s)) if start_s else -np.inf,
                            end_jd=_iso_date_to_jd(str(end_s)) if end_s else np.inf,
                            bias_s=float(rule["val"]),
                        )
                    )
                if compiled:
                    self.time_bias[key] = cleaned
                    self._time_bias_rules[key] = tuple(compiled)
                    self._time_bias_obs.add(key.split("|", 1)[0])
        self.offsets: dict[str, list[dict]] = {}
        self._offset_windows: dict[str, tuple[tuple[float, float, float, float], ...]] = {}
        if offsets:
            for k, spec in offsets.items():
                sk = str(k)
                cleaned_w: list[dict] = []
                compiled_w: list[tuple[float, float, float, float]] = []
                for seg in spec:
                    cleaned_w.append(dict(seg))
                    start_s = seg.get("start")
                    end_s = seg.get("end")
                    val = seg["val"]
                    compiled_w.append((
                        _iso_date_to_jd(str(start_s)) if start_s else -np.inf,
                        _iso_date_to_jd(str(end_s)) if end_s else np.inf,
                        float(val[0]),
                        float(val[1]),
                    ))
                if compiled_w:
                    self.offsets[sk] = cleaned_w
                    self._offset_windows[sk] = tuple(compiled_w)

    @classmethod
    def from_json(cls, filepath: str | os.PathLike[str] | None = None) -> "ObservatoryDebiasTable":
        """Load an observatory debias table from a JSON file."""
        if filepath is None:
            path = get_data_path("observatory_debias.json", dataset="observatory-debias", must_exist=True)
        else:
            path = Path(filepath)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            vsh=payload.get("vsh"),
            vsh_t_ref=payload.get("vsh_t_ref", 2015.5),
            dcr=payload.get("dcr"),
            time_bias=payload.get("time_bias"),
            time_bias_max_rate=payload.get("time_bias_max_rate", 10.0),
            time_bias_max_shift_arcsec=payload.get("time_bias_max_shift_arcsec", 2.0),
            offsets=payload.get("offsets"),
        )

    def get_time_bias(self, observations: ObservationData) -> Float[np.ndarray, "N"]:
        """Return per-observation systematic timestamp bias in SI seconds."""
        n = observations.num_optical
        out = np.zeros(n, dtype=float)
        if n == 0 or not self._time_bias_obs:
            return out

        opt = observations.optical
        obs_codes = opt.parsed_site_keys.codes
        candidate_indices = [i for i, code in enumerate(obs_codes) if code in self._time_bias_obs]
        if not candidate_indices:
            return out

        ut_jd = np.asarray(opt.t.ut.jd, dtype=float)
        cat_codes = as_str_array(opt.catalog_codes)
        band_codes = as_str_array(opt.band_codes)

        matched: list[tuple[int, float]] = []
        for i in candidate_indices:
            code = obs_codes[i]
            cat = str(cat_codes[i]).strip() or "EMPTY"
            bnd = str(band_codes[i]).strip() or "NONE"
            rules = (
                self._time_bias_rules.get(f"{code}|{cat}|{bnd}")
                or self._time_bias_rules.get(f"{code}|{cat}")
            )
            if not rules:
                continue
            t_i = float(ut_jd[i])
            for rule in rules:
                if rule.start_jd <= t_i < rule.end_jd:
                    matched.append((i, rule.bias_s))
                    break

        if matched:
            ra = np.asarray(opt.values[:, 0], dtype=float)
            dec = np.asarray(opt.values[:, 1], dtype=float)
            rates = _estimate_local_rates_arcsec_per_min(
                ut_jd, ra, dec, obs_codes, [i for i, _ in matched],
            )
            max_shift = self.time_bias_max_shift_arcsec
            for i, bias_s in matched:
                rate = rates.get(i)
                if rate is None:
                    if max_shift is None or abs(bias_s) * (1.0 / 60.0) <= max_shift:
                        out[i] = bias_s
                elif rate <= self.time_bias_max_rate and (
                    max_shift is None or abs(bias_s) * (rate / 60.0) <= max_shift
                ):
                    out[i] = bias_s

        return out

    def get_bias(
            self,
            observations: ObservationData,
            *,
            enable_vsh: bool = True,
            enable_dcr: bool = True,
            enable_offsets: bool = True,
    ) -> Float[np.ndarray, "N 2"]:
        """Return optical bias arrays in coordinate-space radians ``(dRA, dDEC)``."""
        n = observations.num_optical
        if n == 0:
            return np.zeros((0, 2), dtype=float)

        opt = observations.optical
        ra = np.asarray(opt.values[:, 0], dtype=float)
        dec = np.asarray(opt.values[:, 1], dtype=float)
        ut_jd = np.asarray(opt.t.ut.jd, dtype=float)
        year = (ut_jd - J2000) / 365.25 + 2000.0

        obs_codes = opt.parsed_site_keys.codes
        cat_codes = as_str_array(opt.catalog_codes)
        band_codes = as_str_array(opt.band_codes)

        d_ra_cosd = np.zeros(n, dtype=float)
        d_dec = np.zeros(n, dtype=float)

        dcr_idx: list[int] = []
        dcr_k: list[float] = []
        vsh_idx: list[int] = []
        vsh_c: list[tuple[float, ...]] = []
        vsh_yr: list[float] = []

        for i in range(n):
            code = obs_codes[i]
            cat = str(cat_codes[i]).strip() or "EMPTY"
            bnd = str(band_codes[i]).strip() or "NONE"
            oc_key = f"{code}|{cat}"

            if enable_vsh and self.vsh:
                vc = self.vsh.get(oc_key)
                if vc is not None:
                    vsh_idx.append(i)
                    vsh_c.append(vc)
                    yr_i = float(year[i])
                    vb = self.vsh_bounds.get(oc_key)
                    if vb is not None:
                        yr_i = min(max(yr_i, vb[0]), vb[1])
                    vsh_yr.append(yr_i)

            if enable_dcr and self.dcr:
                k = self.dcr.get(f"{code}|{bnd}")
                if k is not None:
                    dcr_idx.append(i)
                    dcr_k.append(k)

            if enable_offsets:
                off_w = self._offset_windows.get(oc_key)
                if off_w is not None:
                    t_i = float(ut_jd[i])
                    for start_jd, end_jd, ox, oy in off_w:
                        if start_jd <= t_i < end_jd:
                            d_ra_cosd[i] += ox
                            d_dec[i] += oy
                            break

        if vsh_idx:
            v_idx = np.asarray(vsh_idx, dtype=int)
            v_ra, v_dec = _vsh1_offset(
                ra[v_idx],
                dec[v_idx],
                np.asarray(vsh_yr, dtype=float),
                np.asarray(vsh_c, dtype=float),
                self.vsh_t_ref,
            )
            d_ra_cosd[v_idx] += v_ra
            d_dec[v_idx] += v_dec

        if dcr_idx:
            idx_arr = np.asarray(dcr_idx, dtype=int)
            k_arr = np.asarray(dcr_k, dtype=float)
            sites = Site.from_code(np.asarray(opt.rx_codes)[idx_arr])
            is_ground = np.asarray(sites.is_ground, dtype=bool)
            if np.any(is_ground):
                g_idx = idx_arr[is_ground]
                lat = np.asarray(sites.ground_itrs.geodetic_lat, dtype=float)[is_ground]
                lon = np.asarray(sites.ground_itrs.lon, dtype=float)[is_ground]
                g_ra, g_dec = _dcr_geometry(ut_jd[g_idx], ra[g_idx], dec[g_idx], lat, lon)
                k_g = k_arr[is_ground]
                d_ra_cosd[g_idx] += k_g * g_ra
                d_dec[g_idx] += k_g * g_dec

        cos_dec = np.maximum(np.cos(dec), 1e-6)
        bias_ra = np.deg2rad((d_ra_cosd / cos_dec) * ARCSEC_TO_DEG)
        bias_dec = np.deg2rad(d_dec * ARCSEC_TO_DEG)
        return np.stack([bias_ra, bias_dec], axis=-1)


class NoDebiasPolicy(DebiasPolicy):
    """Policy that returns zero optical debiasing corrections.

    Use this policy to disable optical debiasing explicitly in orbit
    determination or residual inspection.
    """

    @property
    def name(self) -> str:
        """Return the policy name."""
        return "No Policy"

    def bias(self, observations: ObservationData) -> DebiasResult:
        """Return zero bias arrays for each optical observation.

        Parameters
        ----------
        observations : ObservationData
            Observation data for one target.

        Returns
        -------
        DebiasResult
            Zero bias arrays in radians.
        """
        return DebiasResult(np.zeros((observations.num_optical, 2)))


class EgglDebiasPolicy(DebiasPolicy):
    """Catalog-level optical debiasing policy based on Eggl et al. (2020).

    Loads the archived ``debias2018`` HEALPix catalog-bias map and returns
    per-observation right-ascension and declination corrections in radians.
    """

    def __init__(self):
        """Initialize the policy with the default debias map."""
        self.debias_map = AstrometricDebiasMap.from_bias2018()

    @property
    def name(self) -> str:
        """Return the policy name."""
        return "Eggl"

    def bias(self, observations: ObservationData) -> DebiasResult:
        """Return Eggl et al. (2020) bias arrays for optical observations.

        Parameters
        ----------
        observations : ObservationData
            Observation data for one target.

        Returns
        -------
        DebiasResult
            Bias arrays in radians.
        """
        return DebiasResult(self.debias_map.get_bias(observations))


class ObservatoryDebiasPolicy(DebiasPolicy):
    """Observatory-level optical debiasing policy.

    Applies up to four calibrated systematic-error components per observation:
    first-order vector spherical harmonic (VSH) terms with linear time
    variation, atmospheric differential chromatic refraction (DCR), timing
    offsets, and piecewise-constant offsets. Can be combined additively with
    ``EgglDebiasPolicy()`` via ``EgglDebiasPolicy() + ObservatoryDebiasPolicy()``.

    Parameters
    ----------
    filepath : str or os.PathLike, optional
        Path to a custom observatory-level debiasing JSON table. If ``None``,
        uses the bundled calibrated debiasing table.
    enable_vsh : bool, default=True
        Include first-order VSH terms with linear time variation.
    enable_dcr : bool, default=True
        Include atmospheric differential chromatic refraction terms.
    enable_time_bias : bool, default=True
        Include observatory timing offsets (applied along the apparent motion
        vector during reduction).
    enable_offsets : bool, default=True
        Include piecewise-constant epoch-segment offsets.
    """

    def __init__(
            self,
            filepath: str | os.PathLike[str] | None = None,
            *,
            enable_vsh: bool = True,
            enable_dcr: bool = True,
            enable_time_bias: bool = True,
            enable_offsets: bool = True,
    ):
        """Initialize the observatory debias policy."""
        self.table = ObservatoryDebiasTable.from_json(filepath)
        self.enable_vsh = enable_vsh
        self.enable_dcr = enable_dcr
        self.enable_time_bias = enable_time_bias
        self.enable_offsets = enable_offsets

    @classmethod
    def from_table(
            cls,
            table: ObservatoryDebiasTable,
            *,
            enable_vsh: bool = True,
            enable_dcr: bool = True,
            enable_time_bias: bool = True,
            enable_offsets: bool = True,
    ) -> "ObservatoryDebiasPolicy":
        """Build a policy directly from an in-memory :class:`ObservatoryDebiasTable`."""
        obj = cls.__new__(cls)
        obj.table = table
        obj.enable_vsh = enable_vsh
        obj.enable_dcr = enable_dcr
        obj.enable_time_bias = enable_time_bias
        obj.enable_offsets = enable_offsets
        return obj

    @property
    def name(self) -> str:
        """Return the policy name."""
        return "Observatory"

    def bias(self, observations: ObservationData) -> DebiasResult:
        """Return observatory-level bias arrays for optical observations."""
        optical_bias = self.table.get_bias(
            observations,
            enable_vsh=self.enable_vsh,
            enable_dcr=self.enable_dcr,
            enable_offsets=self.enable_offsets,
        )
        optical_time_bias = (
            self.table.get_time_bias(observations)
            if (self.enable_time_bias and self.table.time_bias)
            else None
        )
        return DebiasResult(optical_bias, optical_time_bias)
