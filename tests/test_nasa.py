"""Tests of the clock offset of the NASA lists in the loader (no real data needed). Run: pytest -q"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.io import load_nasa_predictions  # noqa: E402

T = pd.Timestamp


def test_2024_list_is_shifted_by_minus_one_hour_and_the_others_are_not(tmp_path):
    (tmp_path / "Juice_impacts_20240101_20241231.csv").write_text(
        "activity_id;link;predicted_impact_time;impact_type\n"
        "2024-12-30T00:12:00-CME-001;a;01/01/2025 14:09;Impact\n"
        "2024-12-30T05:24:00-CME-001;b;01/01/2025 11:21;Impact\n"
        "2024-11-25T21:36:00-CME-001;c;28/11/2024 07:00;Glancing Blow\n")
    (tmp_path / "Juice_impacts_20250101_20251231.csv").write_text(
        "activity_id,link,predicted_impact_time,impact_type\n"
        "2024-12-30T00:12:00-CME-001,a,2025-01-01T13:09Z,Impact\n"
        "2025-01-01T02:24:00-CME-001,d,2025-01-03T03:50Z,Impact\n")
    n = load_nasa_predictions(tmp_path)
    got = dict(zip(n["activity_id"] + "|" + n["source_file"].str[14:18], n["predicted_impact_time"]))
    assert got["2024-11-25T21:36:00-CME-001|2024"] == T("2024-11-28 06:00", tz="UTC")
    assert got["2024-12-30T05:24:00-CME-001|2024"] == T("2025-01-01 10:21", tz="UTC")
    assert got["2025-01-01T02:24:00-CME-001|2025"] == T("2025-01-03 03:50", tz="UTC")
    # the same CME in both lists: after the correction it is one prediction
    same = n[n["activity_id"] == "2024-12-30T00:12:00-CME-001"]
    assert len(same) == 1 and same["predicted_impact_time"].iloc[0] == T("2025-01-01 13:09", tz="UTC")
    assert len(n) == 4


def test_month_typo_is_fixed_when_no_year_works(tmp_path):
    pd.DataFrame({
        "activity_id": ["2026-01-22T01:26:00-CME-001", "2026-01-21T10:15:00-CME-001"],
        "link": ["x", "y"],
        "predicted_impact_time": ["2026-12-28T05:00Z", "2026-01-27T03:00Z"],
        "impact_type": ["Glancing Blow", "Minor Impact"],
    }).to_csv(tmp_path / "Juice_impacts_20260101_20261231.csv", index=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        n = load_nasa_predictions(tmp_path)
    assert list(n["predicted_impact_time"]) == [T("2026-01-27 03:00", tz="UTC"),
                                                T("2026-01-28 05:00", tz="UTC")]
    assert any("2026-12-28" in str(x.message) and "read as" in str(x.message) for x in w)
