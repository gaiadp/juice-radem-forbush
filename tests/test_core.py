"""Quick unit tests (no real data needed). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.evaluation import event_metrics  # noqa: E402
from radem_fd.synthetic import fd_profile, inject  # noqa: E402


def test_fd_profile_depth_and_recovery():
    t = np.arange(-24, 24 * 20, dtype=float)
    f = fd_profile(t, 0.0, amplitude=0.1, fall_h=6, tau_d=3)
    assert np.allclose(f[t < 0], 1.0)
    assert abs(f.min() - 0.9) < 1e-9
    assert f[-1] > 0.99  # recovered after ~20 days


def test_injection_reduces_counts():
    idx = pd.date_range("2025-01-01", periods=24 * 20, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ch8": rng.poisson(1000, len(idx)).astype(float)}, index=idx)
    out = inject(df, idx[48], dict(amplitude=0.2, fall_h=4, tau_d=5, two_step=False), ["ch8"], rng)
    assert out["ch8"].iloc[52:60].mean() < 0.85 * df["ch8"].iloc[:48].mean()
    assert (out["ch8"].iloc[:48] == df["ch8"].iloc[:48]).all()


def test_event_metrics_tolerance():
    ref = pd.Series(pd.to_datetime(["2025-01-10", "2025-02-10"], utc=True))
    det = pd.Series(pd.to_datetime(["2025-01-10 05:00", "2025-03-01 00:00"], utc=True))
    m = event_metrics(det, ref, tol_h=6)
    assert m["tp"] == 1 and m["precision"] == 0.5 and m["recall"] == 0.5
