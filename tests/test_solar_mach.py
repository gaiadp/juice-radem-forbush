import numpy as np
import pandas as pd

from radem_fd import insitu, solar_mach


def _t(s):
    return pd.Timestamp(s, tz="UTC")


def test_lower_median_odd_and_even():
    assert solar_mach.lower_median(pd.Series(["2025-01-01 03:00", "2025-01-01 00:00", "2025-01-02 00:00"])) == _t("2025-01-01 03:00")
    assert solar_mach.lower_median(pd.Series(["2025-01-02 00:00", "2025-01-01 00:00"])) == _t("2025-01-01")


def test_relative_positions_wraps_longitude():
    idx = pd.DatetimeIndex([_t("2025-01-01")])
    pos = {"JUICE": pd.DataFrame({"r_au": [0.7], "lon_deg": [170.0], "lat_deg": [1.0]}, index=idx),
           "Mars": pd.DataFrame({"r_au": [1.5], "lon_deg": [-175.0], "lat_deg": [9.0]}, index=idx)}
    rel = solar_mach.relative_positions(pos, "JUICE")
    assert list(rel) == ["Mars"]
    assert np.isclose(rel["Mars"]["dlon_deg"].iloc[0], 15.0) and np.isclose(rel["Mars"]["dlat_deg"].iloc[0], 8.0)


def test_alignment_cells_classes_order_and_parse_back():
    rel = {"A": pd.DataFrame({"dlon_deg": [-8.04], "dlat_deg": [-10.6], "r_au": [0.291]}),
           "B": pd.DataFrame({"dlon_deg": [0.8], "dlat_deg": [3.0], "r_au": [0.31]}),
           "C": pd.DataFrame({"dlon_deg": [17.2], "dlat_deg": [0.0], "r_au": [0.97]}),
           "D": pd.DataFrame({"dlon_deg": [45.0], "dlat_deg": [0.0], "r_au": [1.0]})}
    aligned, weak = solar_mach.alignment_cells(rel, 0, 10, 30, 5)
    assert aligned == "B (+0.8°, 0.31 AU); A (-8.0°, 0.29 AU, Δlat -10.6°)"
    assert weak == "C (+17.2°, 0.97 AU)"
    assert [b["spacecraft"] for b in insitu.parse_bodies(aligned)] == ["B", "A"]
    assert solar_mach.alignment_cells({"D": rel["D"]}, 0, 10, 30, 5) == ("-", "-")


def _predictions():
    return pd.DataFrame({"activity_id": ["c1", "c2", "c3"],
                         "predicted_impact_time": ["2025-01-10 00:00", "2025-01-10 06:00", "2025-02-01 00:00"],
                         "impact_type": ["Impact", "Glancing Blow", "Impact"], "group": [0, 0, 1]})


def test_impact_rows_without_fd_keeps_groups_no_detector_confirms():
    st = lambda s0, s1: pd.DataFrame({"group": [0, 1], "impact_type": ["Impact", "Impact"], "status": [s0, s1]})
    statuses = {"B1": st("not_observed", "not_observed"), "M1": st("not_observed", "confirmed")}
    onsets = {"B1": pd.Series(["2025-01-12 00:00"]), "M1": pd.Series(["2025-01-09 00:00", "2025-01-20 00:00"])}
    out = solar_mach.impact_rows_without_fd(_predictions(), statuses, onsets, 72)
    assert len(out) == 1
    assert out["predicted_arrival_utc"].iloc[0] == _t("2025-01-10 00:00")
    assert out["fd_at_juice_within_72h"].iloc[0] == "M1 -24 h; B1 +48 h"
    assert out["nasa_cme_ids"].iloc[0] == "c1 c2"


def test_fd_rows_without_prediction_reliability_and_tolerance():
    onsets = {"B1": pd.Series(["2025-01-20 00:00", "2025-03-01 00:00", "2025-01-10 10:00"]),
              "M1": pd.Series(["2025-01-21 00:00", "2025-04-01 00:00"])}
    gold = pd.DataFrame({"onset": ["2025-03-01 12:00", "2025-04-01 00:00"], "level": ["probable", "uncertain"]})
    out = solar_mach.fd_rows_without_prediction(onsets, _predictions(), gold, 48, 24, 48)
    # 20-21/01: two detectors; 01/03: one detector + probable gold event; 01/04: one detector, uncertain only -> out;
    # 10/01: within 24 h of a prediction -> out
    assert out["fd_onset_utc"].tolist() == [_t("2025-01-20 12:00"), _t("2025-03-01 00:00")]
    assert out["detectors"].tolist() == ["B1, M1", "B1"]
    assert out["gold_set_label"].tolist() == ["-", "probable"]
    assert out["nearest_nasa_prediction_utc"].iloc[0] == _t("2025-01-10 06:00")
    assert out["fd_minus_prediction_h"].iloc[0] == 246
