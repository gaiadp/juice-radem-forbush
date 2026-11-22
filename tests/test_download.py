"""Tests of the PSA download helpers (no network: the archive listings are faked)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import psa_download as dl  # noqa: E402

BASE = "https://archive.test/data_raw/"


def _listing(*names):
    links = "".join(f'<a href="{n}">{n}</a>\n' for n in names)
    return ('<html><a href="?C=N;O=D">Name</a><a href="/psa/ftp/Juice/">Parent Directory</a>\n'
            + links + "</html>").encode()


TREE = {
    "": _listing("cruise/", "planetary_flybys/", "collection_data_raw.csv"),
    "cruise/": _listing("sc/", "hk/"),
    "cruise/sc/": _listing("202411/", "202412/", "202501/"),
    "cruise/sc/202412/": _listing("radem_raw_sc_20241231__1_0.cdf", "radem_raw_sc_20241231__1_0.lblx"),
    "cruise/sc/202501/": _listing("radem_raw_sc_20250101__1_0.cdf", "radem_raw_sc_20250101__1_1.cdf",
                                  "radem_raw_sc_20250102__1_0.cdf"),
    "cruise/hk/": _listing("202501/"),
    "cruise/hk/202501/": _listing("radem_raw_hk_20250101__1_0.cdf"),
    "planetary_flybys/": _listing("venus_flyby/"),
    "planetary_flybys/venus_flyby/": _listing("sc/"),
    "planetary_flybys/venus_flyby/sc/": _listing("202501/"),
    "planetary_flybys/venus_flyby/sc/202501/": _listing("radem_raw_sc_20250103__1_0.cdf"),
}


def test_parse_listing_skips_parent_and_sort_links():
    dirs, files = dl.parse_listing(TREE[""].decode())
    assert dirs == ["cruise", "planetary_flybys"] and files == ["collection_data_raw.csv"]


def test_find_remote_period_kinds_latest_version_and_phase(monkeypatch):
    opened = []

    def fake_get(url, *a, **k):
        rel = url.removeprefix(BASE)
        opened.append(rel)
        return TREE[rel]

    monkeypatch.setattr(dl, "_get", fake_get)
    r = dl.find_remote(BASE, "2024-12-31", "2025-01-02", kinds=("sc",))
    assert "cruise/sc/202411/" not in opened and "cruise/hk/" not in opened  # outside period / other kind
    assert list(r["day"]) == [pd.Timestamp(d) for d in ["2024-12-31", "2025-01-01", "2025-01-02"]]
    assert r.loc[1, "version"] == (1, 1) and r["rel"].str.endswith(".cdf").all()
    assert set(r["phase"]) == {"cruise"}
    r2 = dl.find_remote(BASE, "2025-01-01", "2025-01-31")
    assert set(zip(r2["kind"], r2["phase"])) == {("sc", "cruise"), ("hk", "cruise"), ("sc", "venus_flyby")}


def test_download_file_rejects_error_page_and_skips_existing(tmp_path, monkeypatch):
    dest = tmp_path / "a" / "radem_raw_sc_20250101__1_0.cdf"
    monkeypatch.setattr(dl, "_get", lambda *a, **k: b"<html>404 Not Found</html>")
    try:
        dl.download_file("u", dest)
        raise AssertionError("an error page must not be saved")
    except ValueError:
        assert not dest.exists()
    monkeypatch.setattr(dl, "_get", lambda *a, **k: b"\xcd\xf3\x00\x01" + b"\x00" * 5000)
    assert dl.download_file("u", dest) == "downloaded" and dest.stat().st_size == 5004
    assert dl.download_file("u", dest) == "skipped"


def test_day_ranges():
    days = [pd.Timestamp(d) for d in ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-05"]]
    assert dl.day_ranges(days) == ["01/01/2025 -> 03/01/2025", "05/01/2025"]


def test_set_credentials_basic_header():
    import base64
    from radem_fd import psa_download as pd_
    pd_.set_credentials("gaia", "secret")
    assert pd_._AUTH["Authorization"] == "Basic " + base64.b64encode(b"gaia:secret").decode()
    pd_.set_credentials(None, None)
    assert pd_._AUTH == {}
