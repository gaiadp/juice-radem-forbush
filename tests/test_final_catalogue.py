"""Tests of the final catalogue and of the NASA cases (src/radem_fd/final_catalogue.py; no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import final_catalogue as fc  # noqa: E402

T0 = pd.Timestamp("2025-03-10 12:00", tz="UTC")


def _hourly():
    # 30 days of x_rel: flat, then a 6 % FD at T0 (12 h fall, exponential recovery); SEP tail 3 h before T0
    t = pd.date_range("2025-02-25", periods=30 * 24, freq="h", tz="UTC")
    u = (t - T0) / pd.Timedelta("1h")
    fd = np.where(u < 0, 0, -0.06 * np.minimum(u / 12, 1) * np.exp(-np.maximum(u - 12, 0) / 72))
    h = pd.DataFrame({"gcr_xrel": fd, "sep_gcr": False, "sep_flag": False, "sep_tail": False,
                      "ch1_rate": 1.0, "hi2_rate": 1.0}, index=t)
    h.loc[T0 - pd.Timedelta("3h"):T0, "sep_tail"] = True
    return h


def _predictions():
    # p1 Glancing Blow 2 h after T0, p2 Impact 10 h before T0, p3 Impact 5 days later (not near)
    return pd.DataFrame({
        "activity_id": ["2025-03-08T00:00:00-CME-001", "2025-03-07T00:00:00-CME-001", "2025-03-12T00:00:00-CME-001"],
        "predicted_impact_time": [T0 + pd.Timedelta("2h"), T0 - pd.Timedelta("10h"), T0 + pd.Timedelta("5D")],
        "impact_type": ["Glancing Blow", "Impact", "Impact"]})


def test_predictions_near_strongest_type_first():
    near = fc.predictions_near(_predictions(), T0, 24)
    assert list(near["impact_type"]) == ["Impact", "Glancing Blow"]   # the Impact first although farther
    assert list(near["lag_h"]) == [10.0, -2.0]                         # lag = onset - predicted arrival


def test_catalogue_table_shape_nasa_and_gold():
    gold = pd.DataFrame({"onset": [T0 + pd.Timedelta("20h")], "level": ["probable"]})
    later = T0 + pd.Timedelta("15D")
    tab = fc.catalogue_table([later, T0], _hourly(), _predictions(), gold, 24, 48,
                             extra=pd.DataFrame({"score": [0.5, 0.9]}))
    assert list(tab["fd_id"]) == [1, 2] and tab["onset"].iloc[0] == T0     # sorted in time, extra follows
    assert tab["score"].tolist() == [0.9, 0.5]
    r = tab.iloc[0]
    assert -6 < r["depth_pct"] < -4.5 and r["measurable"] and r["onset_in_sep_tail"]   # 24 h mean: shallower than 6 %
    assert r["nasa_n_predictions"] == 2 and r["nasa_strongest_type"] == "Impact" and r["nasa_lag_h"] == 10
    assert r["nasa_activity_ids"].count(";") == 1
    assert r["gold_level"] == "probable" and r["gold_lag_h"] == -20
    assert tab.iloc[1]["nasa_n_predictions"] == 0 and tab.iloc[1]["gold_level"] == "not in gold set"


def test_nasa_cases_join_and_latex():
    tab = fc.catalogue_table([T0], _hourly(), _predictions())
    pp = _predictions().assign(status=["confirmed", "confirmed", "not_observed"],
                               fd_onset=[T0, T0, pd.NaT], lag_h=[-2.0, 10.0, np.nan], group=[0, 0, 1],
                               n_candidates=[1, 1, 0])
    cases = fc.nasa_cases(pp, tab, ("Impact",))
    assert len(cases) == 1 and cases.iloc[0]["fd_id"] == 1 and cases.iloc[0]["lag_h"] == 10
    both = fc.nasa_cases(pp, tab, ("Impact", "Glancing Blow"))
    assert list(both["case"]) == [1, 2] and both["fd_id"].nunique() == 1   # two predictions, one FD
    tex = fc.latex_cases_table(both, "B1", 24, ("Impact", "Glancing Blow"))
    assert tex.count("\\\\\n") == 3 and "$+10$" in tex and "tab:nasa_cases_B1" in tex   # header + 2 rows
    bad = pp.assign(fd_onset=[T0 + pd.Timedelta("1h"), T0, pd.NaT])
    try:
        fc.nasa_cases(bad, tab, ("Impact", "Glancing Blow"))
        raise AssertionError("an FD onset not in the catalogue must raise")
    except ValueError:
        pass
