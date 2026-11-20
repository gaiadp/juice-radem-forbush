"""Smoke tests of the plotting helpers (no real data needed). Run: pytest -q"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.plotting import _spans, plot_psa_event  # noqa: E402


def test_spans_returns_contiguous_intervals():
    idx = pd.date_range("2025-01-01", periods=10, freq="1h", tz="UTC")
    f = pd.Series([0, 1, 1, 0, 0, 1, 0, 0, 1, 1], index=idx).astype(bool)
    s = _spans(f)
    assert s == [(idx[1], idx[3]), (idx[5], idx[6]), (idx[8], idx[9] + pd.Timedelta("1h"))]


def test_plot_psa_event_draws_three_panels(tmp_path):
    idx = pd.date_range("2025-01-01", periods=24 * 30, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    n = pd.Series(60, index=idx)
    counts = pd.Series(rng.poisson(3600, len(idx)).astype(float), index=idx)
    counts.iloc[24 * 15:24 * 18] *= 0.9                     # a 10% FD
    counts.iloc[24 * 25:24 * 26] = np.nan                    # a data gap
    h = pd.DataFrame({
        "gcr_counts": counts, "n_valid_gcr": n, "gcr_rate": counts / n, "gcr_baseline": 60.0,
        "ch1_rate": 0.5, "hi2_rate": 0.7, "in_scope": True, "sep_flag": False, "sep_gcr": False,
        "sep_tail": False}, index=idx)
    h["gcr_xrel"] = h["gcr_rate"] / h["gcr_baseline"] - 1
    h.iloc[24 * 14:24 * 14 + 6, h.columns.get_loc("sep_gcr")] = True
    pred = pd.DataFrame({"predicted_impact_time": [idx[24 * 15 - 5]], "impact_type": ["Impact"]})
    fig = plot_psa_event(h, idx[24 * 15], onset=idx[24 * 15], t_min=idx[24 * 16], depth=-0.1,
                         predictions=pred, before_d=5, after_d=12)
    assert len(fig.axes) == 3
    fig.savefig(tmp_path / "event.png")
    assert (tmp_path / "event.png").stat().st_size > 10_000
