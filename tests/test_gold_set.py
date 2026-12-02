"""Tests of the gold set (consensus of the quiz answers) and of the comparison with a catalogue (no real data)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import gold_set as gs  # noqa: E402

COLS = ["received_utc", "submission_id", "record_type", "quiz_version", "annotator", "panel_id", "panel_status",
        "onset_h", "minimum_h", "depth_auto_pct", "confidence", "tags", "note"]


def _key():
    # two panels: P1 labels [day 7, day 28) from t0 = 2025-01-01, P2 the next 21 days
    rows = []
    for i, pid in enumerate(["P1", "P2"]):
        t0 = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=21 * i)
        rows.append({"panel_id": pid, "t0": t0, "label_t0": t0 + pd.Timedelta(days=7),
                     "label_t1": t0 + pd.Timedelta(days=28), "t1": t0 + pd.Timedelta(days=35)})
    return pd.DataFrame(rows)


def _answers():
    rows = []

    def panel(who, pid, status):
        rows.append(["2026-12-01T10:00:00Z", f"s-{who}", "panel", "v1.3", who, pid, status] + [""] * 6)

    def event(who, pid, onset_h, conf, tags=""):
        rows.append(["2026-12-01T10:00:00Z", f"s-{who}", "event", "v1.3", who, pid, "fd_marked",
                     str(onset_h), str(onset_h + 30), "-4.0", conf, tags, ""])

    for who in ("Ann", "Bob", "Cid"):
        panel(who, "P1", "fd_marked")
    panel("Ann", "P2", "no_fd")
    panel("Bob", "P2", "fd_marked")
    panel("Cid", "P2", "not_checked")
    # event A (P1, ~day 10): all three, sure / probable -> certain
    event("Ann", "P1", 240, "sure", "sep_before")
    event("Bob", "P1", 252, "probable")
    event("Cid", "P1", 246, "sure", "sep_before;two_step")
    # event B (P1, ~day 20): two of three -> probable; Ann marks it twice (two steps)
    event("Ann", "P1", 480, "probable")
    event("Ann", "P1", 492, "probable")
    event("Bob", "P1", 486, "unsure")
    # event C (P1, day 25): one of three -> uncertain
    event("Cid", "P1", 600, "unsure")
    # event D (P2): Bob only; Cid did not check P2 -> 1 of 2 eligible -> uncertain
    event("Bob", "P2", 300, "sure")
    # outside the labelled part of P1 (day 3): dropped
    event("Bob", "P1", 72, "sure")
    return pd.DataFrame(rows, columns=COLS)


def _gold():
    key = _key()
    marks, panels = gs.answer_tables(_answers(), key)
    gold, marks = gs.consensus(marks, panels, key, cluster_tol_h=24, min_annotators=2)
    return key, marks, panels, gold


def test_answers_to_absolute_times():
    key, marks, panels, _ = _gold()
    assert len(marks) == 8   # the mark at day 3 is in the context part and is dropped
    a = marks[(marks["annotator"] == "Ann")].iloc[0]
    assert a["onset"] == pd.Timestamp("2025-01-11", tz="UTC")
    assert a["sep_before"] and not a["two_step"]
    assert not panels.set_index(["annotator", "panel_id"]).loc[("Cid", "P2"), "checked"]


def test_consensus_levels_and_votes():
    _, marks, _, gold = _gold()
    assert list(gold["level"]) == ["certain", "probable", "uncertain", "uncertain"]
    a, b, c, d = (gold.iloc[i] for i in range(4))
    assert a["n_marked"] == 3 and a["n_eligible"] == 3 and a["onset"] == pd.Timestamp("2025-01-11 06:00", tz="UTC")
    assert a["onset_spread_h"] == 12 and abs(a["sep_before_frac"] - 2 / 3) < 1e-9
    assert b["n_marked"] == 2 and b["extra_marks"] == 1   # Ann's second mark is not a second vote
    assert c["frac"] == 1 / 3
    assert d["n_eligible"] == 2 and d["frac"] == 0.5      # Cid did not check P2: not eligible
    assert marks["vote"].sum() == 7


def test_unsure_prevents_certain():
    key = _key()
    ans = _answers()
    ans.loc[(ans["annotator"] == "Bob") & (ans["onset_h"] == "252"), "confidence"] = "unsure"
    marks, panels = gs.answer_tables(ans, key)
    gold, _ = gs.consensus(marks, panels, key, 24, 2)
    assert gold["level"].iloc[0] == "probable"


def test_agreement():
    _, marks, panels, _ = _gold()
    agr = gs.agreement(marks, panels, 24).set_index(["annotator_a", "annotator_b"])
    ab = agr.loc[("Ann", "Bob")]
    assert ab["panels_both"] == 2 and ab["fd_a"] == 3 and ab["fd_b"] == 3 and ab["fd_matched"] == 2
    assert ab["panel_agreement"] == 0.5
    assert agr.loc[("Ann", "Cid"), "panels_both"] == 1


def test_compare_catalogue():
    key, _, panels, gold = _gold()
    det = pd.Series(pd.to_datetime(["2025-01-11 20:00", "2025-01-21 01:00", "2025-02-01 00:00", "2025-02-15 00:00",
                                    "2025-06-01 00:00"], utc=True))   # A (+14 h), B, none, none, outside the panels
    r, per = gs.compare_catalogue("X", det, gold, key, panels, tol_h=48, n_boot=200)
    assert r["n_candidates"] == 4
    assert r["recall_certain"] == 1 and r["recall_probable+"] == 1 and r["recall_all"] == 0.5
    assert r["n_agreed"] == 2 and r["n_none"] == 2 and r["precision_strict"] == 0.5
    assert r["onset_lag_median_h"] == 6     # lags +14 h (A) and -2 h (B)
    assert per["matched"].sum() == 2 and len(per) == 4


def test_clustering_main_phase_and_time_units():
    # onsets 40 h apart but the second one before the first minimum -> one event; microsecond resolution
    on = pd.Series(pd.to_datetime(["2025-02-24 09:00", "2025-02-25 23:00", "2025-02-27 00:00", "2025-03-10 00:00"],
                                  utc=True)).astype("datetime64[us, UTC]")
    mn = pd.Series(pd.to_datetime(["2025-02-27 10:00", "2025-02-27 10:00", "2025-02-27 22:00", "2025-03-11 00:00"],
                                  utc=True)).astype("datetime64[us, UTC]")
    assert list(gs.cluster_marks(on, mn, 24)) == [0, 0, 0, 1]


def test_blank_confidence_is_not_unsure():
    key = _key()
    ans = _answers()
    ans.loc[ans["onset_h"].isin(["240", "252", "246"]), "confidence"] = ""
    marks, panels = gs.answer_tables(ans, key)
    gold, _ = gs.consensus(marks, panels, key, 24, 2)
    assert gold["level"].iloc[0] == "certain"


def test_exclude_annotators_removes_votes_and_checked_panels():
    key = _key()
    marks, panels = gs.answer_tables(_answers(), key)
    marks, panels = gs.exclude_annotators(marks, panels, [" Bob "])
    assert "Bob" not in set(marks["annotator"]) and "Bob" not in set(panels["annotator"])
    gold, _ = gs.consensus(marks, panels, key, cluster_tol_h=24, min_annotators=2)
    # A: Ann + Cid of 2 eligible -> certain; B: Ann of 2 -> uncertain; C: Cid of 2 -> uncertain; D (Bob only) gone
    assert list(gold["level"]) == ["certain", "uncertain", "uncertain"]
    m2, p2 = gs.exclude_annotators(marks, panels, [])
    assert m2 is marks and p2 is panels
