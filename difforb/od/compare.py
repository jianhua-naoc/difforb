"""Read-only multi-solution comparison utility for orbit-determination trade studies."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import numpy as np
import pandas as pd

from difforb.astrometry.data import ObservationData
from difforb.core.constants import AU_KM, DAY_S
from difforb.core.time.timescale import TDBView, Time
from difforb.ephemeris.compare import EphemerisComparison, _as_scalar_tdb, _validate_scalar_tdb_span
from difforb.integrator.base import NumericalIntegrator
from difforb.od.result import OrbitFit
from difforb.report.text import build_repr


class OrbitComparison(Mapping[str, OrbitFit]):
    """Side-by-side comparison of multiple :class:`OrbitFit` solutions.

    Compares fit statistics, state shifts at one common epoch, in-sample and
    out-of-sample observation residuals, and multi-solution ephemeris
    predictions relative to a chosen reference fit.

    Parameters
    ----------
    fits : Mapping[str, OrbitFit]
        Non-empty mapping from solution labels to fitted :class:`OrbitFit`
        objects.
    reference : str, optional
        Label of the reference solution used to compute position/velocity
        shifts and ephemeris deltas. Defaults to the first key in ``fits``.
    epoch : Time or TDBView, optional
        Common scalar comparison epoch. Defaults to the reference fit's epoch.
    """

    def __init__(
        self,
        fits: Mapping[str, OrbitFit],
        *,
        reference: str | None = None,
        epoch: Time | TDBView | None = None,
    ) -> None:
        if not fits:
            raise ValueError("`fits` must contain at least one labeled OrbitFit.")
        for label, fit in fits.items():
            if not isinstance(fit, OrbitFit):
                raise TypeError(f"Entry {label!r} must be an OrbitFit, got {type(fit).__name__}.")

        self._fits: dict[str, OrbitFit] = dict(fits)
        if reference is not None and reference not in self._fits:
            raise KeyError(f"Reference label {reference!r} not found in fits: {list(self._fits)}.")
        self.reference_label = reference if reference is not None else next(iter(self._fits))
        self.epoch: TDBView = self.reference.spec.epoch if epoch is None else _as_scalar_tdb(epoch, "epoch")

    def __len__(self) -> int:
        return len(self._fits)

    def __getitem__(self, label: str) -> OrbitFit:
        return self._fits[label]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fits)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return comparison solution labels in insertion order."""
        return tuple(self._fits.keys())

    @property
    def reference(self) -> OrbitFit:
        """Return the reference :class:`OrbitFit`."""
        return self._fits[self.reference_label]

    def to_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame comparing fit quality, state shifts, and extra parameters.

        Returns
        -------
        pandas.DataFrame
            One row per labeled solution with observation counts, RMS metrics,
            position/velocity shifts relative to ``reference`` at ``epoch``,
            and any estimated extra parameters with their 1-sigma uncertainties.
        """
        ref_state = self.reference.state(self.epoch)
        ref_pos, ref_vel = np.asarray(ref_state.pos, dtype=float), np.asarray(ref_state.vel, dtype=float)
        extra_names = list(dict.fromkeys(n for fit in self._fits.values() for n in fit.spec.extra_names))
        vel_scale = float(AU_KM) * 1e6 / float(DAY_S)

        records = []
        for label, fit in self._fits.items():
            m = fit.residuals.summary_metrics()
            state = ref_state if label == self.reference_label else fit.state(self.epoch)
            row: dict[str, object] = {
                "label": label,
                "converged": fit.converged,
                "num_observations": m["num_observations"],
                "num_inliers": m["num_inliers"],
                "num_force_inliers": m["num_force_inliers"],
                "num_force_outliers": m["num_force_outliers"],
                "num_auto_outliers": m["num_auto_outliers"],
                "num_invalid": m["num_invalid"],
                "normalized_rms": m["normalized_rms"],
                "optical_rms_arcsec": m["optical_rms_arcsec"],
                "delay_rms_us": m["delay_rms_us"],
                "doppler_rms_hz": m["doppler_rms_hz"],
                "delta_r_km": float(np.linalg.norm((np.asarray(state.pos, dtype=float) - ref_pos) * float(AU_KM))),
                "delta_v_mm_s": float(np.linalg.norm((np.asarray(state.vel, dtype=float) - ref_vel) * vel_scale)),
            }
            fit_params, fit_sigmas = fit.parameters, fit.uncertainties
            for pname in extra_names:
                row[pname] = fit_params.get(pname, float("nan"))
                row[f"{pname}_sigma"] = fit_sigmas.get(pname, float("nan"))
            records.append(row)
        return pd.DataFrame(records)

    def evaluate(
        self,
        observations: ObservationData,
        *,
        force_outliers: int | Iterable[int] | None = None,
    ) -> pd.DataFrame:
        """Evaluate every solution on an external observation dataset.

        Calls :meth:`OrbitFit.evaluate` on each compared fit and summarizes
        out-of-sample residual statistics with one row per solution label.

        Parameters
        ----------
        observations : ObservationData
            Observation dataset on which residuals and out-of-sample Carpino
            ``chi2`` values are computed.
        force_outliers : int or iterable of int, optional
            Observation ``indices`` marked ``force_outlier`` when scoring each
            solution.

        Returns
        -------
        pandas.DataFrame
            One row per labeled solution with observation counts, RMS metrics,
            and ``max_chi2`` over active inliers.
        """
        records = []
        for label, fit in self._fits.items():
            res = fit.evaluate(observations, force_outliers=force_outliers)
            m = res.summary_metrics()
            chi2_vals = np.asarray(res.inliers.chi2, dtype=float)
            finite_chi2 = chi2_vals[np.isfinite(chi2_vals)]
            max_chi2 = float(np.max(finite_chi2)) if finite_chi2.size > 0 else float("nan")
            records.append({
                "label": label,
                "num_observations": m["num_observations"],
                "num_inliers": m["num_inliers"],
                "num_force_outliers": m["num_force_outliers"],
                "num_invalid": m["num_invalid"],
                "normalized_rms": m["normalized_rms"],
                "optical_rms_arcsec": m["optical_rms_arcsec"],
                "delay_rms_us": m["delay_rms_us"],
                "doppler_rms_hz": m["doppler_rms_hz"],
                "max_chi2": max_chi2,
            })
        return pd.DataFrame(records)

    def residuals(
        self,
        observations: ObservationData | None = None,
        *,
        force_outliers: int | Iterable[int] | None = None,
    ) -> pd.DataFrame:
        """Return side-by-side observation residuals and ``chi2`` aligned by ``index``.

        Parameters
        ----------
        observations : ObservationData, optional
            If omitted, compares each solution's in-sample ``fit.residuals``.
            If provided, evaluates every solution on ``observations`` via
            :meth:`OrbitFit.evaluate` and aligns the out-of-sample residuals
            side by side.
        force_outliers : int or iterable of int, optional
            Observation ``indices`` marked ``force_outlier`` when evaluating
            an external ``observations`` dataset. Only valid when
            ``observations`` is provided.

        Returns
        -------
        pandas.DataFrame
            Outer-joined table indexed by stable observation ``index`` with
            shared metadata columns and per-solution ``status``, residual, and
            ``chi2`` columns suffixed by ``[<label>]``.
        """
        if observations is None and force_outliers is not None:
            raise ValueError("`force_outliers` can only be specified when `observations` is provided.")

        meta_cols = ["t_iso", "observatory", "obs_type", "radar_unit"]
        meta_table: pd.DataFrame | None = None
        per_fit: list[pd.DataFrame] = []

        for label, fit in self._fits.items():
            res = (
                fit.residuals
                if observations is None
                else fit.evaluate(observations, force_outliers=force_outliers)
            )
            df = res.to_dataframe(sort_by="index")
            if "radar_unit" not in df.columns:
                df["radar_unit"] = pd.Series([None] * len(df), index=df.index, dtype=object)
            else:
                df["radar_unit"] = df["radar_unit"].astype(object)
            fit_meta = df[["index", *meta_cols]].set_index("index")
            meta_table = fit_meta if meta_table is None else meta_table.combine_first(fit_meta)
            val_cols = ["status", "residual_ra_arcsec", "residual_dec_arcsec", "residual_radar", "chi2"]
            renamed = df[["index", *val_cols]].rename(columns={c: f"{c}[{label}]" for c in val_cols})
            per_fit.append(renamed.set_index("index"))

        assert meta_table is not None
        combined = meta_table.join(per_fit, how="outer").reset_index()
        return combined.sort_values("index", kind="stable").reset_index(drop=True)

    def ephemeris_generator(
        self,
        t_start: Time | TDBView,
        t_end: Time | TDBView,
        *,
        integrator: NumericalIntegrator | None = None,
    ) -> EphemerisComparison:
        """Propagate every compared solution over ``[t_start, t_end]`` for ephemeris comparison.

        Returns a multi-solution ephemeris generator exposing ``optical_table``,
        ``radar_table``, ``vector_table``, ``elements_table``, ``find_apsides``,
        and ``find_close_approaches`` without re-integrating the trajectories
        between queries.

        Parameters
        ----------
        t_start, t_end : Time or TDBView
            Scalar start and end epochs of the dense ephemeris span (with
            ``t_start < t_end``; converted to ``TDB`` if :class:`Time` objects
            are given).
        integrator : NumericalIntegrator, optional
            Optional numerical integrator override forwarded to each
            :meth:`OrbitFit.ephemeris_generator` call.

        Returns
        -------
        EphemerisComparison
            Multi-solution ephemeris generator returning :class:`pandas.DataFrame`
            tables with predictions and shifts relative to ``self.reference_label``.
        """
        start_tdb, end_tdb = _validate_scalar_tdb_span(t_start, t_end)
        return EphemerisComparison(
            {
                label: fit.ephemeris_generator(start_tdb, end_tdb, integrator=integrator)
                for label, fit in self._fits.items()
            },
            reference=self.reference_label,
        )

    def report(self) -> str:
        """Return a formatted plain-text comparison table."""
        header = f"OrbitComparison (reference={self.reference_label!r}, epoch_tdb_jd={float(self.epoch.jd):.6f})"
        return f"{header}\n{self.to_dataframe().to_string(index=False)}"

    def __str__(self) -> str:
        return self.report()

    def __repr__(self) -> str:
        return build_repr(
            self.__class__.__name__,
            [("num_fits", str(len(self._fits))), ("reference", repr(self.reference_label))],
        )
