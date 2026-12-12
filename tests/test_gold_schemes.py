"""Tests of the other vote counts of the gold set (src/radem_fd/gold_schemes.py; no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import gold_schemes as gsc  # noqa: E402
from radem_fd import gold_set as gs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gold_set import _gold  # noqa: E402

# events of _gold(): A = Ann, Bob, Cid (certain); B = Ann, Bob of 3 (probable); C = Cid of 3; D = Bob of 2 (Cid did
# not check panel P2)


def _votes():
    key, marks, panels, gold = _gold()
    V, C = gsc.vote_matrix(marks, panels, gold)
    return gold, V, C


def _pos(V, C, **spec):
    return list(gsc.is_positive(gsc.score_events(V, C, spec), spec))


def test_vote_matrix_counts_like_consensus():
    gold, V, C = _votes()
    assert list(V.columns) == ["Ann", "Bob", "Cid"]
    assert list((V == 1).sum(axis=1)) == list(gold["n_marked"])
    assert list(V.notna().sum(axis=1)) == list(gold["n_eligible"])
    assert np.isnan(V.iloc[3]["Cid"])                     # D: Cid did not check P2
    assert V.iloc[1]["Ann"] == 1                          # Ann marked B twice: one vote
    assert C.iloc[1]["Bob"] == "unsure" and C.iloc[2]["Ann"] == ""


def test_majority_gives_the_gold_set_and_min_votes():
    gold, V, C = _votes()
    assert _pos(V, C, rule="weighted", threshold=0.5) == list(gold["level"].isin(["certain", "probable"]))
    assert _pos(V, C, rule="min_votes", n=1) == [True] * 4
    assert _pos(V, C, rule="min_votes", n=2) == [True, True, False, False]
    assert _pos(V, C, rule="weighted", threshold=1.0, ties=True) == [True, False, False, False]


def test_double_weight_and_ties():
    _, V, C = _votes()
    # Cid counts twice: B = 2/4 (tie: out with the strict rule, in with ties); C = 2/4 likewise; D = 1/2 (Cid not
    # eligible: a tie too)
    assert _pos(V, C, rule="weighted", threshold=0.5, double="Cid") == [True, False, False, False]
    assert _pos(V, C, rule="weighted", threshold=0.5, ties=True, double="Cid") == [True, True, True, True]
    # Bob counts twice: D = 2/3
    assert _pos(V, C, rule="weighted", threshold=0.5, double="Bob") == [True, True, False, True]


def test_leave_one_out_and_confidence():
    _, V, C = _votes()
    # without Ann: B = 1/2 (out), D = 1/1 (in)
    assert _pos(V, C, rule="leave_one_out", threshold=0.5, drop="Ann") == [True, False, False, True]
    conf = {"sure": 1.0, "blank": 1.0, "probable": 0.67, "unsure": 0.33}
    s = gsc.score_events(V, C, {"rule": "weighted", "confidence": conf})
    assert abs(s.iloc[1] - (0.67 + 0.33) / 3) < 1e-12     # B: Ann probable + Bob unsure
    assert _pos(V, C, rule="weighted", threshold=0.5, confidence=conf) == [True, False, False, False]


def test_agreement_weights_mean_one():
    key, marks, panels, gold = _gold()
    agr = gs.agreement(marks, panels)
    w = gsc.agreement_weights(agr, ["Ann", "Bob", "Cid"])
    assert abs(np.mean(list(w.values())) - 1) < 1e-12


def test_dawid_skene_recovers_simulated_annotators():
    rng = np.random.default_rng(0)
    n = 400
    truth = rng.random(n) < 0.4
    se = np.array([0.95, 0.8, 0.6, 0.9])
    sp = np.array([0.3, 0.9, 0.97, 0.85])                 # annotator 0 marks almost everything
    y = np.where(truth[:, None], rng.random((n, 4)) < se, rng.random((n, 4)) < 1 - sp).astype(float)
    y[rng.random((n, 4)) < 0.05] = np.nan                 # some panels not checked
    V = pd.DataFrame(y, columns=list("abcd"))
    post, par, pi = gsc.dawid_skene(V)
    assert ((post > 0.5) == truth).mean() > 0.9
    assert abs(pi - truth.mean()) < 0.05
    assert np.allclose(par["sensitivity"], se, atol=0.07) and np.allclose(par["specificity"], sp, atol=0.07)
    assert par["llr_mark"].iloc[0] < par["llr_mark"].iloc[2]   # a mark of the liberal annotator weighs less


def test_relabel_and_expand():
    gold, V, C = _votes()
    pos = pd.Series([False, True, True, False], index=V.index)
    g = gsc.relabel(gold, pos)
    assert list(g["level"]) == ["uncertain", "probable", "probable", "uncertain"]
    assert list(g["level_gold"]) == list(gold["level"])
    g = gsc.relabel(gold, pd.Series(True, index=V.index))
    assert list(g["level"]) == ["certain", "probable", "probable", "probable"]
    names = [n for n, _ in gsc.expand_schemes({"majority": {"rule": "weighted"},
                                                "double": {"rule": "weighted", "double": "each"},
                                                "loo": {"rule": "leave_one_out"}}, ["Ann", "Bob"])]
    assert names == ["majority", "double:Ann", "double:Bob", "loo:Ann", "loo:Bob"]
