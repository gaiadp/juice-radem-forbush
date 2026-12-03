"""Tests of the M1 helpers (src/radem_fd/models.py). Run: pytest -q tests/test_models.py"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import load_config  # noqa: E402


def test_m1_columns_follow_the_feature_list_minus_the_excluded():
    cfg = copy.deepcopy(load_config())
    cfg["m1"]["exclude_features"] = ["coh_sig24"]
    cols = mdl.m1_columns(["window_id", "label", "gcr_drop24", "coh_sig24", "coh_sig48", "unknown"], cfg)
    assert cols == ["gcr_drop24", "coh_sig48"]


def test_permutation_importance_sees_the_informative_feature_only():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.random(n) < 0.2
    X = pd.DataFrame({"signal": y + rng.normal(0, 0.5, n), "noise": rng.normal(0, 1, n)})
    cfg = copy.deepcopy(load_config())
    cfg["m1"]["gbm"].update(max_iter=50)
    model = mdl.build_gbm(cfg).fit(X, y)
    imp = mdl.permutation_importance(model, X, y, {"signal": ["signal"], "noise": ["noise"],
                                                   "both": ["signal", "noise"]}, n_repeats=3, seed=0).set_index("group")
    assert imp.loc["signal", "ap_drop"] > 0.3
    assert abs(imp.loc["noise", "ap_drop"]) < 0.05
    assert imp.loc["both", "ap_drop"] >= imp.loc["signal", "ap_drop"] - 0.02


def test_importance_groups_have_features_and_families():
    g = mdl.importance_groups(["gcr_drop24", "gcr_fall_h", "sep_ch1_max"])
    assert g["gcr_drop24"] == ["gcr_drop24"]
    assert g["family:drop"] == ["gcr_drop24"] and g["family:asymmetry"] == ["gcr_fall_h"]
    assert "family:b2" not in g


def test_m1_columns_only_families_for_the_ablation():
    cfg = copy.deepcopy(load_config())
    cfg["m1"]["exclude_features"] = []
    cfg["m1"]["only_families"] = ["b2"]
    cfg["features"].update(b2_columns={"b2_depth": "b2_depth"}, b2_score_col="b2_score")
    cols = mdl.m1_columns(["gcr_drop24", "b2_depth", "b2_score_max"], cfg)
    assert cols == ["b2_depth", "b2_score_max"]
    cfg["m1"]["only_families"] = None
    assert mdl.m1_columns(["gcr_drop24", "b2_depth", "b2_score_max"], cfg) == ["gcr_drop24", "b2_depth", "b2_score_max"]


def test_logreg_baseline_handles_nan_and_learns_a_linear_signal():
    rng = np.random.default_rng(1)
    n = 3000
    y = rng.random(n) < 0.2
    X = pd.DataFrame({"signal": y * 1.0 + rng.normal(0, 0.5, n), "noise": rng.normal(0, 1, n)})
    X.loc[rng.random(n) < 0.1, "signal"] = np.nan
    cfg = copy.deepcopy(load_config())
    model = mdl.build_model(cfg, "logreg").fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()
    assert mdl.average_precision(y, p) > 0.5
