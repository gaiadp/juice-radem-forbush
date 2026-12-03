"""Tests of M2 (src/radem_fd/m2.py): inputs, network shapes, crop scoring, a tiny training run. Run: pytest -q"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import m2  # noqa: E402
from radem_fd.config import load_config  # noqa: E402

REFS = {"ch1_ref": 0.5, "hi2_ref": 0.7}


def _crop(n=336, seed=0):
    rng = np.random.default_rng(seed)
    c8 = rng.poisson(384, n).astype(float)
    ce = rng.poisson(2684, n).astype(float)
    return pd.DataFrame({"gcr_counts": c8 + ce, "ch8_counts": c8, "elec_counts": ce, "n_valid_gcr": 60.0,
                         "n_valid_ch": 60.0, "ch1_rate": 0.5, "hi2_rate": 0.7, "sep_flag": False, "sep_gcr": False,
                         "sep_tail": False})


def _cfg(**over):
    cfg = copy.deepcopy(load_config())
    cfg["m2"].update(over)
    return cfg


def test_inputs_masks_and_levels():
    df = _crop()
    df.loc[10:14, "gcr_counts"] = np.nan
    df.loc[20:22, "sep_gcr"] = True
    df.loc[40, "ch1_rate"] = 50.0
    x = m2.crop_inputs(df, REFS)
    assert x.shape == (len(m2.CHANNELS), 336) and x.dtype == np.float32
    g, valid, sepg = x[0], x[5], x[8]
    assert (valid[10:15] == 0).all() and (g[10:15] == 0).all()        # gap: value 0, mask 0
    assert (valid[20:23] == 0).all() and (sepg[20:23] == 1).all()     # sep_gcr hours left out of the GCR channels
    assert abs(np.median(g[valid == 1])) < 0.01                        # relative to the crop median
    assert x[3, 40] == pytest.approx(2.0, abs=1e-5) and abs(x[3, 0]) < 1e-6   # log10(rate / quiet level)


def test_network_keeps_the_length_and_receptive_field():
    cfg = _cfg()
    net = m2.build(cfg)
    out = net(torch.zeros(2, len(m2.CHANNELS), 336))
    assert out.shape == (2, 336)
    rf = m2.receptive_field(cfg["m2"]["kernel"], cfg["m2"]["dilations"])
    assert rf >= 7 * 24
    net.eval()
    x = torch.zeros(1, len(m2.CHANNELS), 600)
    x2 = x.clone()
    x2[0, 0, 300] = 1.0                                              # one hour changed ...
    d = (net(x2) - net(x)).abs()[0].detach().numpy()
    far = np.r_[np.arange(0, 300 - rf // 2 - 1), np.arange(300 + rf // 2 + 2, 600)]
    assert d[300] > 0 and np.allclose(d[far], 0, atol=1e-7)            # ... changes nothing beyond the receptive field


def test_crop_starts_cover_the_series():
    s = m2.crop_starts(1000, 336, 168)
    assert s[0] == 0 and s[-1] == 1000 - 336 and all(b - a <= 168 for a, b in zip(s, s[1:]))
    assert m2.crop_starts(100, 336, 168) == [0]


def test_score_series_one_value_per_hour():
    cfg = _cfg()
    h = pd.concat([_crop(400, 1), _crop(400, 2)], ignore_index=True)
    models = {0: m2.build(cfg), 1: m2.build(cfg)}
    s = m2.score_series(models, h, REFS, 336, 168)
    assert set(s) == {0, 1} and all(len(v) == 800 and np.isfinite(v).all() for v in s.values())
    assert ((s[0] >= 0) & (s[0] <= 1)).all()
    z = m2.score_series(models, h, REFS, 336, 24, zone=(72, 192))
    assert all(len(v) == 800 and np.isfinite(v).all() for v in z.values())
    # an hour inside the zone of some crop = plain mean of those crops
    starts = m2.crop_starts(800, 336, 24)
    X = np.stack([m2.crop_inputs(h.iloc[a:a + 336], REFS) for a in starts])
    p = m2.predict(models[0], X)
    t = 400
    vals = [p[i, t - a] for i, a in enumerate(starts) if 72 <= t - a <= 192]
    assert len(vals) > 1 and z[0][t] == pytest.approx(np.mean(vals), rel=1e-5)


def test_tiny_training_learns_an_obvious_drop():
    cfg = _cfg(epochs=40, batch=16, width=8, dilations=[1, 2, 4, 8], dropout=0.0, lr=0.01)
    rng = np.random.default_rng(0)
    X, Y = [], []
    for i in range(64):
        df = _crop(128, i)
        y = np.zeros(128, dtype=np.int8)
        if i % 2 == 0:
            t = int(rng.integers(40, 80))
            for c in ("gcr_counts", "ch8_counts", "elec_counts"):
                df.loc[t:, c] *= 0.8
            y[max(t - 2, 0):t + 3] = 1
        X.append(m2.crop_inputs(df, REFS))
        Y.append(y)
    X, Y = np.stack(X), np.stack(Y)
    W = m2.loss_weights(Y, 8)
    model = m2.train(X, Y, W, cfg, seed=0, log=lambda *a: None)
    p = m2.predict(model, X)
    pos, neg = p[(Y == 1) & (W > 0)], p[(Y == 0) & (W > 0)]
    assert pos.mean() > neg.mean() + 0.1
