"""Tests of the synthetic dataset builder (src/radem_fd/dataset.py), on a simulated hourly table.
Run: pytest -q"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import dataset as dsm  # noqa: E402
from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import load_config  # noqa: E402

H = pd.Timedelta("1h")
D = pd.Timedelta("1D")
GAP = (pd.Timestamp("2025-03-10", tz="UTC"), pd.Timestamp("2025-03-11 12:00", tz="UTC"))
REAL = pd.Timestamp("2025-04-28 06:00", tz="UTC")  # a real event in the catalogue


def _table(seed=0):
    """Six months of Poisson counts at the Config 2 levels, a 36 h gap, derived columns of the real
    pipeline, an SEP-like burst on 2025-02-10 and small ch1 increases every 9 days (they make sep_flag,
    hence the baseline, depend on the history: needed by the warm-up test)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-12-01", "2025-05-31 23:00", freq="1h", tz="UTC")
    h = pd.DataFrame(index=idx)
    lam = {"ch1": 31, "ch2": 8, "ch8": 384, "hi2": 44}
    for c, l_ in lam.items():
        h[f"{c}_counts"] = rng.poisson(l_, len(idx)).astype(float)
    burst = (idx >= "2025-02-10") & (idx < "2025-02-11")
    h.loc[burst, "ch1_counts"] = rng.poisson(31 * 200, burst.sum())
    for k, t0 in enumerate(pd.date_range("2024-12-05", "2025-05-25", freq="9D", tz="UTC")):  # small SEPs
        b = (idx >= t0) & (idx < t0 + pd.Timedelta(hours=6 + 3 * (k % 4)))
        h.loc[b, "ch1_counts"] = rng.poisson(31 * (1.6 + 0.4 * (k % 3)), b.sum())
    h["gcr_counts"] = h["ch8_counts"] + rng.poisson(2684, len(idx))
    for c in ("n_valid_ch", "n_valid_hi", "n_valid_gcr"):
        h[c] = 60.0
    gap = (idx >= GAP[0]) & (idx < GAP[1])
    h.loc[gap] = np.nan
    for c, nv in [("ch1", "n_valid_ch"), ("ch2", "n_valid_ch"), ("ch8", "n_valid_ch"), ("hi2", "n_valid_hi"),
                  ("gcr", "n_valid_gcr")]:
        h[f"{c}_rate"] = h[f"{c}_counts"] / h[nv]
    h["in_scope"] = idx >= pd.Timestamp("2025-01-01", tz="UTC")
    for c in ("ch8_baseline", "hi2_baseline", "gcr_baseline"):
        h[c] = np.nan
    h = syn.rederive(h, load_config(), sigma_gcr=1.7)
    h["in_scope"] = h["in_scope"].astype(bool)
    return h


EPISODES = pd.DataFrame([{"start": pd.Timestamp("2025-01-04", tz="UTC"), "ch1_pk": 300.0, "ch2_pk": 200.0,
                          "hi2_pk": 10.0, "gcr_pk": 0.5, "ch1_rise": 10.0, "ch1_efold": 20.0, "ch2_efold": 15.0,
                          "hi2_efold": 12.0, "gcr_efold": 4.0}])


def _cfg(n=32, n_folds=3, **over):
    cfg = copy.deepcopy(load_config())
    cfg["dataset"]["n_windows"] = n
    cfg["dataset"]["n_folds"] = n_folds
    cfg["dataset"].update(over)
    return cfg


def _real():
    return pd.DataFrame({"onset": [REAL], "end": [REAL], "depth": [-0.08], "source": ["test"]})


@pytest.fixture(scope="module")
def table():
    return _table()


@pytest.fixture(scope="module")
def built(table):
    cfg = _cfg()
    return cfg, dsm.build(table, cfg, EPISODES, _real(), sigma=1.7)


def test_month_blocks_and_balanced_deterministic_folds(table):
    b = dsm.month_blocks(table)
    assert list(b["block"]) == [202501, 202502, 202503, 202504, 202505]  # only in-scope months
    b["usable_h"] = [100.0, 90.0, 10.0, 0.0, 50.0]
    f = dsm.assign_folds(b, 3)
    tot = f.groupby("fold")["usable_h"].sum().sort_values().to_list()
    assert tot == [60.0, 90.0, 100.0]  # greedy, largest first: 100 | 90 | 50, then 10 and 0 to the lightest
    assert set(f["fold"]) == {0, 1, 2} and f["fold"].notna().all()  # the month without usable hours too
    assert f.loc[f["block"] == 202504, "fold"].iloc[0] == f.loc[f["usable_h"] == 90.0, "fold"].iloc[0]
    # ^ no usable hours -> fold with the fewest months (tie: fewer usable hours)
    pd.testing.assert_frame_equal(f, dsm.assign_folds(b, 3))


def test_folds_balanced_in_the_built_dataset(built):
    cfg, ds = built
    b = ds["blocks"]
    assert b["fold"].nunique() == cfg["dataset"]["n_folds"]
    per = b.groupby("fold")["usable_h"].sum()
    assert per.max() <= per.min() + b["usable_h"].max()  # greedy bound


def test_visible_spans_inside_one_block_and_folds_disjoint(built):
    cfg, ds = built
    dc = cfg["dataset"]
    w, b = ds["windows"], ds["blocks"].set_index("block")
    margin = dc["block_margin_d"] * D
    for _, r in w.iterrows():
        blk = b.loc[r["block"]]
        assert blk["fold"] == r["fold"]
        assert r["vis_start"] >= max(blk["start"], blk["scope_start"]) + margin
        assert r["vis_end"] <= min(blk["end"], blk["scope_end"]) - margin
        assert r["vis_end"] - r["vis_start"] == dc["visible_d"] * D
        lo, hi = dc["onset_offset_d"]
        assert lo * D - H <= r["t_ref"] - r["vis_start"] <= hi * D
    fold_h = ds["hours"]["window_id"].map(w.set_index("window_id")["fold"])
    days = {fo: set(ds["hours"].loc[fold_h == fo, "time"].dt.normalize()) for fo in fold_h.unique()}
    for f1 in days:
        for f2 in days:
            if f1 < f2:
                assert not (days[f1] & days[f2])


def test_type_counts_and_window_length(built):
    cfg, ds = built
    w = ds["windows"]
    n = cfg["dataset"]["n_windows"]
    want = dsm._counts(cfg["dataset"])
    assert len(w) == n and sum(want.values()) == n
    assert all((w["type"] == t).sum() == k for t, k in want.items())
    assert (ds["hours"].groupby("window_id").size() == cfg["dataset"]["visible_d"] * 24).all()  # nothing dropped


def test_build_is_reproducible(table, built):
    cfg, ds = built
    ds2 = dsm.build(table, cfg, EPISODES, _real(), sigma=1.7)
    pd.testing.assert_frame_equal(ds["windows"], ds2["windows"])
    pd.testing.assert_frame_equal(ds["events"], ds2["events"])
    pd.testing.assert_frame_equal(ds["hours"], ds2["hours"])


def test_events_only_in_fd_windows_and_within_config_ranges(built):
    cfg, ds = built
    w, e = ds["windows"].set_index("window_id"), ds["events"]
    assert set(w.loc[e["window_id"], "type"]) == {"fd"}
    assert (w.loc[w["type"] != "fd", "n_events"] == 0).all()
    assert (w.loc[w["type"] == "sep", "has_sep"]).all() and not w.loc[w["type"] == "plain", "has_sep"].any()
    lo, hi = cfg["synthetic"]["fd"]["depth"]
    first = e[e["kind"] == "fd"]
    assert first["depth_ch8"].between(lo, hi).all()
    assert (first["onset"].to_numpy() == w.loc[first["window_id"], "t_ref"].to_numpy()).all()


def test_fd_onsets_far_from_strong_real_events_and_negatives_clear(built):
    cfg, ds = built
    dc = cfg["dataset"]
    w = ds["windows"]
    fd = w[w["type"] == "fd"]
    assert ((fd["t_ref"] - REAL).abs() >= dc["strong_exclude_d"] * D).all()
    neg = w[w["type"].isin(["sep", "plain"])]   # mirror hosts may contain real events: reflected, they are rises
    pad = dc["negative_clear_d"] * D
    assert not ((neg["vis_start"] - pad < REAL) & (neg["vis_end"] + pad > REAL)).any()


def test_plain_windows_are_the_host_and_fd_injection_only_removes_counts(table):
    cfg = _cfg(n=16)
    cfg["synthetic"]["sep"]["prob"] = 0.0
    cfg["synthetic"]["second_fd_prob"] = 0.0
    ds = dsm.build(table, cfg, EPISODES, _real(), sigma=1.7)
    w = ds["windows"].set_index("window_id")
    hs = ds["hours"]
    for wid, g in hs.groupby("window_id"):
        host = table.loc[g["time"], "gcr_counts"].to_numpy()
        new = g["gcr_counts"].to_numpy()
        ok = np.isfinite(host)
        assert np.array_equal(np.isnan(host), np.isnan(new))  # gaps stay gaps
        if w.loc[wid, "type"] == "plain":
            assert np.array_equal(host[ok], new[ok])
        elif w.loc[wid, "type"] == "fd":
            assert (new[ok] <= host[ok]).all() and (new[ok] < host[ok]).any()


def test_plain_windows_have_the_derived_columns_of_the_real_table(table, built):
    """Training windows must look exactly like the real series the models will be applied to: with the
    29-day warm-up the recomputed baselines and flags of a window without injection equal the table's."""
    _, ds = built
    w = ds["windows"]
    plain = ds["hours"][ds["hours"]["window_id"].isin(w.loc[w["type"] == "plain", "window_id"])]
    ref = table.loc[plain["time"]]
    for c in ("gcr_baseline", "gcr_xrel", "gcr_z", "ch8_xrel", "hi2_xrel"):
        np.testing.assert_allclose(plain[c].to_numpy(float), ref[c].to_numpy(float), rtol=1e-5, atol=1e-6,
                                   equal_nan=True, err_msg=c)
    for c in ("sep_flag", "sep_gcr", "sep_tail"):
        assert (plain[c].to_numpy() == ref[c].fillna(False).astype(bool).to_numpy()).all(), c


def test_fd_onsets_on_hours_with_data_and_null_marks_real_events(built, table):
    _, ds = built
    on = ds["events"].loc[ds["events"]["kind"] == "fd", "onset"]
    assert table.loc[on, "gcr_counts"].notna().all()
    null = ds["null"].set_index("time")
    assert null.loc[REAL, "near_real"] and not null.loc[REAL - 10 * D, "near_real"]


def test_gap_hours_are_kept_as_nan(table):
    cfg = _cfg(n=48)
    ds = dsm.build(table, cfg, EPISODES, _real(), sigma=1.7)
    allh = ds["hours"]
    in_gap = (allh["time"] >= GAP[0]) & (allh["time"] < GAP[1])
    if in_gap.any():  # windows may or may not cover the gap
        assert allh.loc[in_gap, "gcr_counts"].isna().all()


def test_anchor_labels_hand_cases():
    t0 = pd.Timestamp("2025-03-01", tz="UTC")
    times = pd.date_range(t0 - 3 * D, t0 + 6 * D, freq="1h")
    ev = pd.DataFrame({"onset": [t0, t0 + 4 * D], "depth_gcr": [0.06, 0.03]})
    lab = pd.Series(dsm.anchor_labels(times, ev, pos_h=6, ignore_h=24, min_depth=0.02), index=times)
    assert lab[t0] == 1 and lab[t0 + 6 * H] == 1 and lab[t0 - 6 * H] == 1
    assert lab[t0 + 7 * H] == -1 and lab[t0 - 24 * H] == -1 and lab[t0 - 25 * H] == 0
    assert lab[t0 + 4 * D] == 1  # second FD has its own positive zone
    assert lab[t0 + 2 * D] == 0
    shallow = pd.DataFrame({"onset": [t0], "depth_gcr": [0.015]})
    lab2 = dsm.anchor_labels(times, shallow, min_depth=0.02)
    assert set(lab2[np.abs((times - t0) / H) <= 24]) == {-1} and 1 not in lab2
    lab3 = pd.Series(dsm.anchor_labels(times, ev, real_onsets=[t0 + 30 * H], real_ignore_h=48), index=times)
    assert lab3[t0] == 1  # a positive always wins over the real-event ignore
    assert lab3[t0 + 3 * D] == -1  # near the real event
    assert set(dsm.anchor_labels(times, ev.iloc[0:0])) == {0}  # no event: all negative


def test_save_load_roundtrip_by_fold_with_labels(built, tmp_path):
    cfg, ds = built
    dsm.save(ds, tmp_path, cfg, part_windows=5)
    assert (tmp_path / "config_used.yaml").exists()
    w_all = ds["windows"]
    n_parts = sum(-(-c // 5) for c in w_all["fold"].value_counts())
    assert len(list((tmp_path / "hours").glob("fold-*-part-*.parquet"))) == n_parts
    hours, windows, events = dsm.load(tmp_path)
    assert len(hours) == len(ds["hours"]) and set(hours["label"].unique()) <= {-1, 0, 1}
    wide, _, _ = dsm.load(tmp_path, pos_h=12)  # keyword arguments override the saved tolerances
    assert (wide["label"] == 1).sum() > (hours["label"] == 1).sum()
    f0 = int(w_all["fold"].iloc[0])
    h0, w0, e0 = dsm.load(tmp_path, folds=[f0])
    assert set(w0["fold"]) == {f0} and set(h0["window_id"]) == set(w0["window_id"])
    assert set(e0["window_id"]) <= set(w0["window_id"])
    neg = windows.loc[windows["type"] != "fd", "window_id"]
    assert (hours.loc[hours["window_id"].isin(neg), "label"] != 1).all()
    deep = events[(events["depth_gcr"] >= 0.02) & events["in_visible"]]
    for _, e in deep.iterrows():
        g = hours[(hours["window_id"] == e["window_id"]) & (hours["time"] == e["onset"])]
        assert len(g) == 1 and g["label"].iloc[0] == 1
    fdw = windows.loc[windows["type"] == "fd", "window_id"]
    assert hours.loc[hours["window_id"].isin(fdw), "elec_counts"].notna().any()
    assert set(ds["null"]["block"]) == set(ds["blocks"]["block"])  # every month, with its fold
    assert (ds["null"]["fold"] == ds["null"]["block"].map(ds["blocks"].set_index("block")["fold"])).all()


def test_gold_overlap_finds_close_windows(built):
    _, ds = built
    w = ds["windows"]
    r = w.iloc[0]
    inside = r["vis_start"] + 2 * D
    far = pd.Timestamp("2030-01-01", tz="UTC")
    ov = dsm.gold_overlap(w, [inside, far], days=14)
    assert r["window_id"] in set(ov["window_id"]) and (ov["gold_onset"] == inside).all()
    assert ov.loc[ov["window_id"] == r["window_id"], "distance_d"].iloc[0] == 0


def test_clear_error_when_exclusions_cover_everything(table):
    cfg = _cfg(n=8, strong_exclude_d=400)  # every FD onset excluded
    with pytest.raises(RuntimeError, match="no possible host"):
        dsm.build(table, cfg, EPISODES, _real(), sigma=1.7)


def test_load_catalogues_filters_and_reference_fds(tmp_path):
    f = tmp_path / "cat.csv"
    pd.DataFrame({"onset": ["2025-01-06 03:00:00+00:00", "2025-02-01 00:00:00+00:00"],
                  "depth": [-0.10, -0.02]}).to_csv(f, index=False)
    r = dsm.load_catalogues([{"file": str(f), "min_depth": -0.05}], tmp_path,
                            [{"name": "Jan", "start": "2025-01-05", "end": "2025-01-14"}])
    assert len(r) == 2 and r["onset"].dt.tz is not None
    assert r.loc[r["source"] == "reference_Jan", "depth"].isna().all()
    assert r["onset"].is_monotonic_increasing


def test_labels_only_catalogue_gives_ignore_labels_and_nothing_else(table, tmp_path):
    """An event of a labels_only catalogue leaves the possible hosts and near_real unchanged, but the anchors
    near it are ignore."""
    weak = pd.Timestamp("2025-03-25 12:00", tz="UTC")
    f = tmp_path / "low.csv"
    pd.DataFrame({"onset": [str(weak)], "depth": [-0.03]}).to_csv(f, index=False)
    real = dsm.load_catalogues([{"file": str(f), "labels_only": True}], tmp_path)
    assert real["labels_only"].all()
    cfg = _cfg(n=24)
    both = pd.concat([_real().assign(labels_only=False), real], ignore_index=True)
    _, starts_ref, _ = dsm.prepare(table, cfg, _real())
    _, starts, _ = dsm.prepare(table, cfg, both)
    assert starts[["fd_ok", "neg_ok"]].equals(starts_ref[["fd_ok", "neg_ok"]])
    ds = dsm.build(table, cfg, EPISODES, both, sigma=1.7)
    null = ds["null"].set_index("time")
    assert not null.loc[weak, "near_real"] and null.loc[REAL, "near_real"]
    w = ds["windows"]
    inside = w[(w["vis_start"] <= weak - 3 * D) & (w["vis_end"] > weak + 3 * D)]
    assert len(inside) and inside["real_onsets"].str.contains(str(weak), regex=False).all()
    hs = ds["hours"][ds["hours"]["window_id"].isin(inside["window_id"])]
    lab = dsm.add_labels(hs, ds["events"], w, real_ignore_h=48, pos_h=6, ignore_h=24, min_depth=0.02)
    near = (hs["time"] - weak).abs() <= 48 * H
    assert (lab[near.to_numpy()] != 0).all()


def test_mirror_windows_are_reflected_hosts(table, built):
    """Mirror windows (hard negatives): GCR counts = calibration.mirror_table of the real table, no event, no
    SEP, no ignore label from the real catalogues."""
    from radem_fd.calibration import mirror_table
    cfg, ds = built
    w = ds["windows"]
    mw = w[w["type"] == "mirror"]
    if mw.empty:
        return
    assert (mw["n_events"] == 0).all() and not mw["has_sep"].any() and (mw["real_onsets"] == "").all()
    flags = table[list(dsm.FLAG_COLS)].fillna(False).astype(bool).any(axis=1)
    hm = mirror_table(table, ["ch8", "gcr"], flags, cfg["dataset"]["mirror_days"])
    hrs = ds["hours"][ds["hours"]["window_id"] == mw["window_id"].iloc[0]].set_index("time")
    for c in ("gcr_counts", "ch8_counts"):
        ref = hm.loc[hrs.index, c]
        ok = ref.notna()
        assert np.allclose(hrs.loc[ok, c].astype(float), ref[ok].astype(float))
