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
