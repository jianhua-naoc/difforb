import numpy as np
import pytest

from difforb.astrometry.data import (
    ObsMode,
    ObservationData,
    ObservationTable,
    OpticalObservationData,
    RadarObservationData,
    TypedObservationData,
)
from difforb.core.time.timescale import Time


def _make_optical(
    jd_list: list[float],
    rx_codes: list[str],
    indices: list[int],
    catalogs: list[str] | None = None,
) -> OpticalObservationData:
    n = len(jd_list)
    if n == 0:
        t = Time.from_ut_jd(np.empty(0, dtype=float), np.empty(0, dtype=float))
    else:
        t = Time.from_ut_jd(np.asarray(jd_list, dtype=float), np.zeros(n, dtype=float))
    if catalogs is None:
        catalogs = ["V"] * n
    return OpticalObservationData(
        t=t,
        trk_ids=np.array([f"trk{i}" for i in range(n)], dtype=str),
        obs_mode_ids=np.full(n, ObsMode.CCD.id, dtype=int),
        values=np.zeros((n, 2), dtype=float),
        uncertainties=np.full((n, 2), 1e-6, dtype=float),
        correlations=np.zeros(n, dtype=float),
        time_uncertainties=np.full(n, np.nan, dtype=float),
        rx_codes=np.asarray(rx_codes, dtype=str),
        program_codes=np.full(n, "", dtype=str),
        catalog_codes=np.asarray(catalogs, dtype=str),
        note_codes=np.full(n, "", dtype=str),
        magnitudes=np.full(n, np.nan, dtype=float),
        band_codes=np.full(n, "", dtype=str),
        sub_frames=np.full(n, "", dtype=str),
        indices=np.asarray(indices, dtype=int),
    )


def _make_radar(
    jd_list: list[float],
    rx_codes: list[str],
    modes: list[ObsMode],
    indices: list[int],
    tx_codes: list[str] | None = None,
) -> RadarObservationData:
    n = len(jd_list)
    if n == 0:
        t = Time.from_ut_jd(np.empty(0, dtype=float), np.empty(0, dtype=float))
    else:
        t = Time.from_ut_jd(np.asarray(jd_list, dtype=float), np.zeros(n, dtype=float))
    if tx_codes is None:
        tx_codes = rx_codes
    return RadarObservationData(
        t=t,
        obs_mode_ids=np.asarray([m.id for m in modes], dtype=int),
        values=np.arange(n, dtype=float) + 10.0,
        uncertainties=np.ones(n, dtype=float),
        rx_codes=np.asarray(rx_codes, dtype=str),
        tx_codes=np.asarray(tx_codes, dtype=str),
        tx_freq=np.full(n, 8560e6, dtype=float),
        indices=np.asarray(indices, dtype=int),
    )


def _sample_observations() -> ObservationData:
    # 2025-02-14 00:00:00 UT = JD 2460720.5
    # 2025-02-15 00:00:00 UT = JD 2460721.5
    # 2025-02-16 00:00:00 UT = JD 2460722.5
    opt = _make_optical(
        jd_list=[2460720.6, 2460721.6, 2460722.6],
        rx_codes=["G96", "W74", "W74"],
        indices=[0, 2, 3],
        catalogs=["V", "W", "V"],
    )
    rad = _make_radar(
        jd_list=[2460721.0, 2460722.0],
        rx_codes=["253", "253"],
        modes=[ObsMode.DELAY_CENTER, ObsMode.DOPPLER_CENTER],
        indices=[1, 4],
    )
    return ObservationData("2025_TEST", opt, rad)


def test_class_hierarchy_and_immutability():
    obs = _sample_observations()
    assert isinstance(obs, ObservationTable)
    assert isinstance(obs.optical, TypedObservationData)
    assert isinstance(obs.radar, TypedObservationData)
    with pytest.raises(Exception):
        obs.optical.values = np.zeros((3, 2))
    with pytest.raises(Exception):
        obs.radar.values = np.zeros(2)


def test_add_preserves_original_indices_and_is_immutable():
    obs1 = _sample_observations()
    tonight = ObservationData(
        "2025_TEST",
        _make_optical([], [], []),
        _make_radar([2460723.0, 2460723.1], ["253", "253"], [ObsMode.DELAY_CENTER, ObsMode.DOPPLER_CENTER], [0, 1]),
    )
    combined = obs1 + tonight

    assert len(obs1) == 5
    assert len(tonight) == 2
    assert list(tonight.radar.indices) == [0, 1]

    assert len(combined) == 7
    assert list(combined.optical.indices) == [0, 2, 3]
    assert list(combined.radar.indices) == [1, 4, 5, 6]
    assert list(combined.indices) == [0, 1, 2, 3, 4, 5, 6]


def test_select_by_metadata_and_intersection_semantics():
    obs = _sample_observations()
    assert list(obs.select(kind="optical").indices) == [0, 2, 3]
    assert list(obs.select(kind="radar").indices) == [1, 4]
    assert list(obs.select(kind="delay").indices) == [1]
    assert list(obs.select(kind="doppler").indices) == [4]
    assert list(obs.select(observatory="W74").indices) == [2, 3]
    assert list(obs.select(observatory="G96", date="2025-02-14").indices) == [0]
    assert list(obs.select(after="2025-02-15T00:00:00", before="2025-02-16T00:00:00").indices) == [2, 4]
    assert list(obs.select(kind="optical", after="2025-02-15T00:00:00", before="2025-02-16T00:00:00").indices) == [2]
    assert list(obs.select(catalog="W").indices) == [2]
    assert list(obs.select(mode="CCD").indices) == [0, 2, 3]

    # Combined indices + metadata uses AND intersection
    assert list(obs.select([0, 2, 4], observatory="W74").indices) == [2]
    assert list(obs.select([0, 2, 4], kind="optical").indices) == [0, 2]


def test_drop_and_select_preserve_indices():
    obs = _sample_observations()
    no_w74 = obs.drop(observatory="W74")
    assert list(no_w74.optical.indices) == [0]
    assert list(no_w74.radar.indices) == [1, 4]

    only_radar = obs.select(kind="radar")
    assert len(only_radar.optical) == 0
    assert list(only_radar.radar.indices) == [1, 4]

    drop_by_id = obs.drop([0, 4])
    assert list(drop_by_id.indices) == [1, 2, 3]


def test_replace_preserves_untouched_indices_and_never_recycles_deleted_ids():
    obs = _sample_observations()
    w74_new = ObservationData(
        "2025_TEST",
        _make_optical([2460721.65, 2460722.65], ["W74", "W74"], [0, 1]),
        _make_radar([], [], [], []),
    )
    updated = obs.replace(observatory="W74", observations=w74_new)

    assert list(updated.radar.indices) == [1, 4]
    assert list(updated.optical.indices) == [0, 5, 6]
    assert list(updated.indices) == [0, 1, 4, 5, 6]

    updated_pos = obs.replace([2, 3], w74_new)
    assert list(updated_pos.indices) == [0, 1, 4, 5, 6]


def test_group_by_and_dataframe_columns():
    obs = _sample_observations()
    df = obs.to_dataframe()
    assert "index" in df.columns
    assert list(df["index"]) == [0, 1, 2, 3, 4]

    by_obs = obs.group_by("observatory")
    assert list(by_obs.columns) == ["observatory", "obs_type", "num_observations", "t_start_iso", "t_end_iso", "arc_days"]
    assert int(by_obs["num_observations"].sum()) == 5

    by_trk = obs.group_by("tracklet")
    assert list(by_trk.columns) == ["observatory", "trk_id", "num_observations", "t_start_iso", "t_end_iso"]
    assert int(by_trk["num_observations"].sum()) == 3

    by_cat = obs.select(kind="optical").group_by("catalog")
    assert set(by_cat["catalog_code"]) == {"V", "W"}

    by_date = obs.group_by("date")
    assert "date" in by_date.columns
    assert int(by_date["num_observations"].sum()) == 5


def test_select_and_replace_validation_errors():
    obs = _sample_observations()
    with pytest.raises(ValueError, match="kind"):
        obs.select(kind="unknown")
    with pytest.raises(ValueError, match="observations"):
        obs.replace(observatory="W74")
    with pytest.raises(ValueError, match="indices"):
        obs.drop()
    with pytest.raises(ValueError, match="indices"):
        obs.select()
    with pytest.raises(ValueError, match="Unknown grouping column"):
        obs.group_by("nonexistent_col")


def test_review_regressions_immutability_indexing_coercion_and_empty_views():
    obs = _sample_observations()

    # ObservationData is frozen and rejects duplicate/overlapping indices
    with pytest.raises(AttributeError):
        obs.optical = obs.optical  # type: ignore[misc]
    with pytest.raises(ValueError, match="unique and disjoint"):
        ObservationData(
            "DUP",
            _make_optical([2460720.5], ["G96"], [1]),
            _make_radar([2460721.5], ["253"], [ObsMode.DELAY_CENTER], [1]),
        )

    # Negative indexing, out-of-bounds, and boolean scalar indexing on TypedObservationData
    assert list(obs.optical[-1].indices) == [3]
    assert list(obs.optical[0].indices) == [0]
    with pytest.raises(IndexError):
        _ = obs.optical[99]
    with pytest.raises(IndexError):
        _ = obs.optical[-99]
    with pytest.raises(TypeError):
        _ = obs.optical[True]

    # Case-insensitive observatory matching and list[str] coercion
    assert list(obs.select(observatory="g96").indices) == [0]
    list_opt = OpticalObservationData(
        t=Time.from_ut_jd(np.array([2460720.5, 2460721.5]), np.zeros(2)),
        trk_ids=["t0", "t1"],
        obs_mode_ids=[ObsMode.CCD.id, ObsMode.CCD.id],
        values=[[1.0, 0.1], [1.1, 0.2]],
        uncertainties=[[1e-6, 1e-6], [1e-6, 1e-6]],
        correlations=[0.0, 0.0],
        time_uncertainties=[np.nan, np.nan],
        rx_codes=["G96", "W74"],
        program_codes=["", ""],
        catalog_codes=["V", "W"],
        note_codes=["", "e"],
        magnitudes=[18.0, 18.5],
        band_codes=["V", "V"],
        sub_frames=["", ""],
        indices=[0, 1],
    )
    assert isinstance(list_opt.rx_codes, np.ndarray) and list_opt.rx_codes.dtype.kind == "U"
    list_obs = ObservationData("LIST", list_opt, _make_radar([], [], [], []))
    assert list(list_obs.select(observatory="W74").indices) == [1]

    # Empty selection DataFrame retains core columns & group_by still validates unknown keys
    empty = obs.select(observatory="ZZZ")
    empty_df = empty.to_dataframe()
    for col in ("index", "t_ut_jd", "t_iso", "obs_type", "obs_mode", "rx_code", "observatory_key", "observatory"):
        assert col in empty_df.columns
    with pytest.raises(ValueError, match="Unknown grouping column"):
        empty.group_by("nonexistent_col")

    # group_by with modality-scoped keys works cleanly on mixed data without NaN groups
    by_trk_list = obs.group_by(["tracklet"])
    assert int(by_trk_list["num_observations"].sum()) == 3
    by_cat_mixed = obs.group_by("catalog")
    assert int(by_cat_mixed["num_observations"].sum()) == 3
    by_tx_mixed = obs.group_by("tx_observatory")
    assert int(by_tx_mixed["num_observations"].sum()) == 2
    with pytest.raises(ValueError, match="Cannot combine"):
        obs.group_by(["catalog", "tx_observatory"])

    # ObsMode.from_ades_mode handles None cleanly for radar Doppler/bounce
    assert ObsMode.from_ades_mode(None, is_delay=False, com=1) == ObsMode.DOPPLER_CENTER
    assert ObsMode.from_ades_mode(None, is_delay=True, com=2) == ObsMode.DELAY_BOUNCE

    # Replace dropping highest index never recycles deleted max index
    new_rad = ObservationData(
        "NEW",
        _make_optical([], [], []),
        _make_radar([2460725.5], ["253"], [ObsMode.DELAY_CENTER], [0]),
    )
    replaced_max = obs.replace(4, new_rad)
    assert list(replaced_max.indices) == [0, 1, 2, 3, 5]
