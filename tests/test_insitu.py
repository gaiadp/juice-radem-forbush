"""Tests of the in-situ data helpers (src/radem_fd/insitu.py). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import insitu  # noqa: E402

T = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def test_parse_bodies_with_and_without_latitude():
    b = insitu.parse_bodies("Mars (+0.1°, 1.59 AU); Solar Orbiter (-8.0°, 0.29 AU, Δlat -10.6°)")
    assert [x["spacecraft"] for x in b] == ["Mars", "Solar Orbiter"]
    assert b[0]["dlon_deg"] == 0.1 and b[0]["distance_au"] == 1.59 and np.isnan(b[0]["dlat_deg"])
    assert b[1]["dlon_deg"] == -8.0 and b[1]["dlat_deg"] == -10.6
    assert insitu.parse_bodies("-") == [] and insitu.parse_bodies(float("nan")) == []


def test_cme_launch_time():
    assert insitu.cme_launch_time("2024-12-07T04:12:00-CME-001") == T("2024-12-07 04:12")
    with pytest.raises(ValueError):
        insitu.cme_launch_time("2024-12-07T04:12:00-SEP-001")


def test_expected_arrival_scales_transit_time_with_distance():
    launch, arr = T("2025-01-01 00:00"), T("2025-01-03 00:00")          # 48 h to 0.5 AU
    assert insitu.expected_arrival(launch, arr, 0.5, 1.0) == T("2025-01-05 00:00")
    assert insitu.expected_arrival(launch, arr, 0.5, 0.25) == T("2025-01-02 00:00")
    assert abs(insitu.mean_speed_kms(launch, arr, 0.5) - 0.5 * insitu.AU_KM / (48 * 3600)) < 1e-9
    with pytest.raises(ValueError):
        insitu.expected_arrival(arr, launch, 0.5, 1.0)


def test_radial_transit_window_outward_and_inward():
    t0 = T("2025-01-01 00:00")
    a, b = insitu.radial_transit_window(t0, 0.5, 0.5 + 400 * 3600 * 10 / insitu.AU_KM, 400, 800)
    assert abs((a - t0) / pd.Timedelta("1h") - 5) < 1e-6 and abs((b - t0) / pd.Timedelta("1h") - 10) < 1e-6
    a, b = insitu.radial_transit_window(t0, 1.5, 1.0, 300, 800)           # target closer to the Sun: before t0
    assert a < b < t0


def test_hourly_needs_enough_samples():
    idx = pd.date_range("2025-01-01", periods=120, freq="1min", tz="UTC")
    df = pd.DataFrame({"B": 5.0}, index=idx)
    df.iloc[60:100] = np.nan                                               # second hour: 20 of 60 minutes
    h = insitu._hourly(df, min_frac=0.5)
    assert h["B"].iloc[0] == 5.0 and np.isnan(h["B"].iloc[1])


def test_read_plastic_hourly(tmp_path):
    head = "1D Maxwellian Proton Moments\nYEAR\tDOY\thour\tdate and time\tNp\tBulk Speed\tTkin\n"
    rows = ["2026\t144\t00\t2026-05-24/00:00:10\t4.98\t409.0\t  1.17E+05\t43.0",
            "2026\t144\t01\t2026-05-24/01:00:10\t-1.0E+31\t416.0\t  1.71E+05\t52.7"]
    f = tmp_path / "STA_L2_PLA_1DMax_1hr_20260524_144_V01.txt"
    f.write_text(head + "\n".join(rows) + "\n", encoding="latin-1")
    p = insitu.read_plastic_hourly(f)
    assert list(p.index) == [T("2026-05-24 00:00"), T("2026-05-24 01:00")]
    assert p["V"].tolist() == [409.0, 416.0] and p["Np"].iloc[0] == 4.98 and np.isnan(p["Np"].iloc[1])


class _FakeCDF:
    """Stand-in for cdflib.CDF with the COHOWeb variables (no real file needed)."""

    def __init__(self, path):
        import cdflib
        self.epoch = cdflib.cdfepoch.compute_epoch([[2025, 3, 1, h, 0, 0, 0] for h in range(3)])
        self.vars = {"BR": [1.0, -2.0, -1e31], "BT": [0.5, 0.5, 0.5], "BN": [0.0, 1.0, 0.0], "B": [5.0, 6.0, -1e31],
                     "ProtonSpeed": [400.0, 410.0, 420.0], "protonDensity": [5.0, 6.0, 7.0],
                     "protonTemp": [1e5, 2e5, 3e5]}

    def varget(self, name):
        return np.array(self.epoch) if name == "Epoch" else np.array(self.vars[name])


def test_read_coho_hourly_maps_columns_and_fill(monkeypatch):
    import cdflib
    monkeypatch.setattr(cdflib, "CDF", _FakeCDF)
    df = insitu.read_coho_hourly(Path("x.cdf"))
    assert list(df.columns) == insitu.COLUMNS and len(df) == 3
    assert df.index[0] == T("2025-03-01 00:00") and df.index[2] == T("2025-03-01 02:00")
    assert df["B_R"].iloc[1] == -2 and np.isnan(df["B_R"].iloc[2]) and np.isnan(df["B"].iloc[2])
    assert df["V"].tolist() == [400, 410, 420]


def test_coho_hourly_full_index_and_missing_month(monkeypatch, tmp_path):
    def fake_fetch(url, dest):
        return None if "202504" in url else dest            # April has no file: a gap

    def fake_read(path):
        t = pd.date_range("2025-03-31 20:00", periods=4, freq="1h", tz="UTC")
        return pd.DataFrame({c: 1.0 for c in insitu.COLUMNS}, index=t)

    monkeypatch.setattr(insitu, "fetch", fake_fetch)
    monkeypatch.setattr(insitu, "read_coho_hourly", fake_read)
    co = {"url": "https://x/{year}/f_{year}{month:02d}01.cdf", "raw_dir": "raw", "label": "test"}
    df, label = insitu.coho_hourly(T("2025-03-31 18:00"), T("2025-04-01 06:00"), co, tmp_path)
    assert label == "test" and len(df) == 12 and list(df.columns) == insitu.COLUMNS
    assert df["B"].notna().sum() == 4 and df.loc[T("2025-03-31 18:00"), "B"] != df.loc[T("2025-03-31 18:00"), "B"]


def test_has_reader():
    oi = {"coho": {"Solar Orbiter": {}, "Parker Solar Probe": {}}}
    assert insitu.has_reader("STEREO-A", oi) and insitu.has_reader("Solar Orbiter", oi)
    assert not insitu.has_reader("Mars", oi) and not insitu.has_reader("Solar Orbiter", {})


def test_outside_mars_bow_shock():
    # nose of the nominal shock: x0 + L / (1 + e) = 0.64 + 2.04 / 2.03 = 1.645 R_M
    pos = [[2.0, 0, 0], [1.5, 0, 0], [-3.0, 0, 0], [0.23, 2.32, 0], [0.23, 3.0, 0]]
    assert insitu.outside_mars_bow_shock(pos).tolist() == [True, False, False, False, True]
    assert not insitu.outside_mars_bow_shock([[1.8, 0, 0]], margin=1.2)[0]
