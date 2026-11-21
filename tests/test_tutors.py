"""Tests of the tutors' tables and of the reader of Adel's html plots, on small synthetic files with the
layout of the real ones (no real data needed). Run: pytest -q"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import tutors  # noqa: E402

T = pd.Timestamp
LINK = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/view/CME/{}/-1"


def write_xlsx(path, rows):
    wb = Workbook()
    for r in rows:
        wb.active.append(r)
    wb.save(path)


def matching_file(tmp_path):
    p = tmp_path / "matching.xlsx"
    write_xlsx(p, [
        ["is_in", None, "activity_id", "unformatted_link", "predicted_impact_time", "impact_type",
         "Match with Forbush decrease", "FB date", "Timelag (days)", "HTML plot", "comment"],
        [False, "example", "2024-01-07 12:00:00+00:00", LINK.format(1), "2024-01-10 18:00:00+00:00",
         "Impact", "Yes", "2024-01-11 00:00:00+00:00", 0.5, "matching_hit_date_2024-01-10.html", "text"],
        [False, None, "2025-01-01 02:24:00+00:00", LINK.format(2), "2025-01-03 03:50:00+00:00",
         "Glancing Blow ", "maybe ", None, None, "matching_hit_date_2025-01-03.html", None],
        [True, None, "2025-02-01 00:00:00+00:00", LINK.format(3), "2025-02-03 00:00:00+00:00",
         "Minor Impact", "Unevaluated", None, None, None, None],
    ])
    return p


def nasa_table():
    return pd.DataFrame({
        "activity_id": ["2025-01-01T02:24:00-CME-001", "2025-02-01T00:00:00-CME-001"],
        "link": [np.nan, np.nan],
        "unformated_link": [LINK.format(2), np.nan],           # the 2025 list has this column name
        "predicted_impact_time": pd.to_datetime(["2025-01-03 03:50", "2025-02-03 00:00"], utc=True),
    })


def test_load_matching_cleans_the_columns(tmp_path):
    m = tutors.load_matching(matching_file(tmp_path))
    assert m["match"].tolist() == ["yes", "maybe", "unevaluated"]
    assert m["impact_type"].tolist() == ["Impact", "Glancing Blow", "Minor Impact"]
    assert m["donki_id"].tolist() == ["1", "2", "3"]
    assert m["is_example"].tolist() == [True, False, False]
    assert m["in_full_list"].tolist() == [True, True, False]
    assert m["launch_time"].iloc[1] == T("2025-01-01 02:24", tz="UTC")
    assert m["predicted_impact_time"].iloc[1] == T("2025-01-03 03:50", tz="UTC")
    assert m["fb_date"].notna().sum() == 1 and m["timelag_d"].iloc[0] == 0.5


def test_nasa_ids_by_donki_id_then_by_times(tmp_path):
    m = tutors.load_matching(matching_file(tmp_path), nasa_table())
    assert pd.isna(m["activity_id"].iloc[0])                         # in no NASA list
    assert m["activity_id"].iloc[1] == "2025-01-01T02:24:00-CME-001"  # DONKI id
    assert m["activity_id"].iloc[2] == "2025-02-01T00:00:00-CME-001"  # launch + predicted time


def test_load_catalogue(tmp_path):
    p = tmp_path / "catalogue.xlsx"
    write_xlsx(p, [
        [None, None, None, None, None, "WSA-ENLIL+Cone Model (2AU)", None, "Event details", None, None, None],
        ["Date ", "certainty", "approximate strength ~% ", "comment", "comment",
         "Size of the event ( speed,Angular width, den gif)", "Comment on the simulation", "activity_id",
         "unformatted_link", "predicted_impact_time", "impact_type"],
        ["2025-01-05 12:00:00", "lmedium", "<10", None, "repeat", "\xa0Speed=504.0, HalfAngle=35.0",
         "ok", "2025-01-01 02:24:00+00:00", LINK.format(2), "2025-01-03 03:50:00+00:00", "Glancing Blow"],
        [None, None, None, None, None, "Speed=1200.0, HalfAngle=40.0", None, "2025-02-01 00:00:00+00:00",
         LINK.format(3), "2025-02-03 00:00:00+00:00", "Minor Impact"],
        [None] * 11,
    ])
    c = tutors.load_catalogue(p, nasa_table())
    assert len(c) == 2
    assert c["fd_date"].iloc[0] == T("2025-01-05 12:00", tz="UTC")
    assert c["certainty"].iloc[0] == "medium" and c["certainty_raw"].iloc[0] == "lmedium"
    assert c["has_fd"].tolist() == [True, False]
    assert c["speed_kms"].tolist() == [504.0, 1200.0] and c["half_angle_deg"].tolist() == [35.0, 40.0]
    assert c["comment_2"].iloc[0] == "repeat"
    assert c["activity_id"].tolist() == ["2025-01-01T02:24:00-CME-001", "2025-02-01T00:00:00-CME-001"]


def bdata(a, dtype):
    a = np.asarray(a, dtype=dtype)
    return {"dtype": a.dtype.str.lstrip("<|"), "bdata": base64.b64encode(a.tobytes()).decode()}


def test_load_adel_plot(tmp_path):
    days = pd.date_range("2025-05-19", periods=3, freq="1D", tz="UTC").map(lambda t: t.isoformat())
    data = [
        {"name": "ch1:4-7 MeV", "x": ["2025-05-29T08:00:00+00:00"], "y": bdata([3.0], "f8")},
        {"name": "ch8:>125 MeV daily sum", "x": list(days), "y": bdata([1553, 9080, 9280], "f8")},
        {"name": "ch8:>125 MeV hourly sum", "x": list(days), "y": [395.0, None, 366.0]},
        {"name": "Difference from average", "x": list(days[1:]), "y": bdata([-1.5, -5.4], "f8")},
    ]
    layout = {
        "annotations": [{"text": "Proton data ±24 h around 2025-06-02 20:00:00+00:00 UTC"}],
        "shapes": [{"xref": "x", "x0": "2025-06-02T20:00:00+00:00"},
                   {"xref": "x", "x0": "2025-05-30T08:00:00+00:00"},
                   {"xref": "x2 domain", "yref": "y2", "y0": 9212.0}],
    }
    html = ('<html><script>window.PLOTLYENV={}; Plotly.newPlot("id", '
            f"{json.dumps(data)}, {json.dumps(layout)}, {{}})</script></html>")
    p = tmp_path / "matching_hit_date_2025-06-02.html"
    p.write_text(html, encoding="utf-8")
    a = tutors.load_adel_plot(p)
    assert a["t_pred"] == T("2025-06-02 20:00", tz="UTC")
    assert a["launch"] == T("2025-05-30 08:00", tz="UTC")
    assert a["baseline"] == 9212.0
    assert a["daily"].tolist() == [1553, 9080, 9280]
    assert a["daily"].index[0] == T("2025-05-19", tz="UTC")
    assert np.isnan(a["hourly"].iloc[1])
    assert a["deviation"].index[0] == T("2025-05-20", tz="UTC")
    assert a["ch1"].iloc[0] == 3.0 and a["ch2"] is None
