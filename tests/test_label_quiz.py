"""Tests of the labelling-quiz data (no real data needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import label_quiz as lq  # noqa: E402

CFG = {"bin": "6h", "min_coverage": 0.8, "gcr_channels": ["gcr", "ch8"], "sep_channels": ["ch1", "hi2"],
       "err_scale": {"gcr": 1.13}}
DAY = pd.Timedelta(days=1)


def _panel(h):
    t0 = h.index[0]
    return lq.build_panel(h, t0, t0 + 7 * DAY, t0 + 28 * DAY, t0 + 31 * DAY, CFG)


def test_nvalid_column():
    assert [lq.nvalid_column(c) for c in ["gcr", "ch8", "hi2", "e3"]] == ["n_valid_gcr", "n_valid_ch", "n_valid_hi", "n_valid_e"]


def test_panel_windows_tile_the_period_once():
    w = lq.panel_windows("2025-01-01", "2025-03-01", panel_days=28, step_days=21, tail_days=3)
    assert w[0]["t0"] == pd.Timestamp("2024-12-25") and w[0]["label_t0"] == pd.Timestamp("2025-01-01")
    assert all(a["label_t1"] == b["label_t0"] for a, b in zip(w, w[1:]))
    assert w[-1]["label_t1"] == pd.Timestamp("2025-03-01")
    assert all(x["t1"] - x["label_t1"] == 3 * DAY for x in w)


def test_build_panel_on_simulated_data():
    p = _panel(lq.simulated_hourly(seed=1, days=31))
    assert p["hours"] == 744 and p["label_h"] == 168 and p["label_end_h"] == 672 and p["bin_h"] == 6
    g = p["gcr"]["gcr"]
    assert len(g["t"]) == len(g["y"]) == len(g["err"]) == 124 and len(g["td"]) == 31
    assert g["t"][0] == 3.0
    assert p["gaps"] and all(b > a for a, b in p["gaps"])  # the simulated gap of day 6
    assert None in g["y"]
    ys = [y for y in g["y"] if y is not None]
    assert min(ys) < -3  # the simulated FD (5 %) is visible
    assert len(p["sep"]["ch1"]["y"]) == 744
    json.dumps(p)


def test_partial_hours_do_not_make_fake_drops():
    h = lq.simulated_hourly(seed=3, days=31)
    flat = pd.DataFrame(index=h.index)
    for c, n in [("gcr", "n_valid_gcr"), ("ch8", "n_valid_ch"), ("ch1", "n_valid_ch"), ("hi2", "n_valid_hi")]:
        flat[f"{c}_counts"] = 3000.0
        flat[n] = 60.0
    flat.iloc[100, flat.columns.get_loc("gcr_counts")] = np.nan  # hour below coverage: counts NaN,
    flat.iloc[100, flat.columns.get_loc("n_valid_gcr")] = 30.0   # valid minutes kept in the hourly table
    y = [v for v in _panel(flat)["gcr"]["gcr"]["y"] if v is not None]
    assert max(abs(v) for v in y) < 1e-6


def test_render_fills_the_template(tmp_path):
    p = _panel(lq.simulated_hourly(seed=2, days=31))
    out = lq.render([dict(p, id="P01")], dict(p, id="EXAMPLE"), {"version": "test"}, tmp_path / "q.html")
    html = out.read_text(encoding="utf-8")
    assert "/*__QUIZ_DATA__*/null" not in html and '"id":"P01"' in html


def test_blind_panels_hide_dates_and_keep_a_key():
    h = lq.simulated_hourly(seed=4, days=60)
    t0 = h.index[0]
    panels = [lq.build_panel(h, t0 + k * 7 * DAY, t0 + (k + 1) * 7 * DAY, t0 + (k + 2) * 7 * DAY,
                             t0 + (k + 2) * 7 * DAY + 2 * DAY, CFG) for k in range(5)]
    blind, key = lq.blind_panels(panels, seed=1)
    assert len(blind) == len(key) == 5 and key["id"].is_unique
    assert all(not (set(lq.DATE_KEYS) & set(p)) for p in blind)
    assert "2000-" not in json.dumps(blind)  # no date anywhere in the page data
    assert sorted(key["chronological_no"]) == [1, 2, 3, 4, 5]
    for p, row in zip(blind, key.itertuples()):  # the key maps each code back to its panel
        assert p["id"] == row.id and row.label_t0 == panels[row.chronological_no - 1]["label_t0"]
    again, key2 = lq.blind_panels(panels, seed=1)
    assert list(key2["id"]) == list(key["id"])  # reproducible


def test_render_passes_the_collector_to_the_page(tmp_path):
    p = _panel(lq.simulated_hourly(seed=2, days=31))
    meta = {"version": "test", "submit_url": "https://example.org/exec", "submit_token": "t"}
    html = lq.render([dict(p, id="P01")], dict(p, id="EXAMPLE"), meta, tmp_path / "q.html").read_text(encoding="utf-8")
    assert '"submit_url":"https://example.org/exec"' in html and 'id="btnSubmit"' in html
