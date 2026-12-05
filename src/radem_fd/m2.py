"""M2: fully convolutional 1D CNN on the hourly series (NOTES §7 M2 row, §7.1).

One crop = 14 days of hours (the visible span of a synthetic window, or a piece of the real series). Input
channels per hour (`crop_inputs`):
  0-2  gcr, ch8, electron part: log(rate / median of the valid hours of the crop), clipped to ±`clip`; 0 where not
       valid (gap, no valid minutes or `sep_gcr`, the hours B2 and M1 leave out too)
  3-4  ch1, hi2: log10(rate / quiet level of the scope) clipped to [-2, 4] (`features.quiet_refs`, two scalars,
       the same for real and synthetic data); 0 where missing
  5-6  masks: valid gcr hour, valid ch8 hour
  7-9  flags: sep_flag, sep_gcr, sep_tail
Output: one logit per hour, "an FD starts at this hour" (labels of the dataset: positive within ±6 h of an onset,
ignore 6-24 h and around real events, as M1). Network (`M2Net`): 1x1 input convolution, residual blocks with dilated
convolutions (non-causal, `same` padding), 1x1 output; receptive field 1 + (kernel - 1) * sum(dilations) hours.
Real series (`score_series`): 14-day crops every `stride_h` hours; each hour is scored only by the crops in which
it falls inside `zone` (the positions of the training onsets and of the held-out evaluation: 72 h after the start of
the crop ... 144 h before its end; near the crop edges the network never saw an FD and scores lower), averaged; hours
inside no zone (start and end of the series) get the triangular-weighted average of all crops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

CHANNELS = ("gcr", "ch8", "elec", "ch1", "hi2", "valid_gcr", "valid_ch", "sep_flag", "sep_gcr", "sep_tail")
FLAGS = ("sep_flag", "sep_gcr", "sep_tail")


def _num(df: pd.DataFrame, c: str) -> np.ndarray:
    return df[c].to_numpy(dtype="float64", na_value=np.nan) if c in df else np.full(len(df), np.nan)


def _flag(df: pd.DataFrame, c: str) -> np.ndarray:
    return np.nan_to_num(_num(df, c), nan=0.0) > 0


def crop_inputs(df: pd.DataFrame, refs: dict, clip: float = 1.0) -> np.ndarray:
    """Input array of one crop (channels of the module docstring).

    Args:
        df: consecutive hours in time order, with gcr_counts, n_valid_gcr, ch8_counts, n_valid_ch, elec_counts,
            ch1_rate, hi2_rate and the SEP flags (missing columns count as missing data).
        refs: `features.quiet_refs`.
        clip: bound of the log rates of the GCR channels.
    Returns:
        float32 array (len(CHANNELS), len(df)).
    """
    n = len(df)
    sep_gcr = _flag(df, "sep_gcr")
    x = np.zeros((len(CHANNELS), n), dtype=np.float32)
    nv_g, nv_c = _num(df, "n_valid_gcr"), _num(df, "n_valid_ch")
    valid = {}
    for j, (c, nv) in enumerate((("gcr_counts", nv_g), ("ch8_counts", nv_c), ("elec_counts", nv_g))):
        C = _num(df, c)
        ok = np.isfinite(C) & np.isfinite(nv) & (nv > 0) & ~sep_gcr
        r = np.where(ok, C / np.where(ok, nv, 1.0), np.nan)
        med = np.nanmedian(r) if ok.any() else np.nan
        if np.isfinite(med) and med > 0:
            v = np.log(np.maximum(r, 1e-9) / med)
            x[j] = np.where(ok, np.clip(v, -clip, clip), 0.0)
        valid[c] = ok
    for j, c in ((3, "ch1"), (4, "hi2")):
        r = _num(df, f"{c}_rate")
        ok = np.isfinite(r)
        x[j] = np.where(ok, np.clip(np.log10(np.maximum(r, 1e-9) / refs[f"{c}_ref"]), -2, 4), 0.0)
    x[5] = valid["gcr_counts"]
    x[6] = valid["ch8_counts"]
    for j, c in zip((7, 8, 9), FLAGS):
        x[j] = _flag(df, c)
    return x


def receptive_field(kernel: int, dilations) -> int:
    """Hours seen by one output of M2Net (the 1x1 convolutions add none).

    Args:
        kernel: kernel size; dilations: dilations of the residual blocks.
    Returns:
        1 + (kernel - 1) * sum(dilations).
    """
    return 1 + (kernel - 1) * int(sum(dilations))


class M2Net(nn.Module):
    """Residual dilated 1D CNN: (batch, channels, hours) -> (batch, hours) logits."""

    def __init__(self, in_ch: int = len(CHANNELS), width: int = 32, dilations=(1, 2, 4, 8, 16, 32, 64),
                 kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd (same padding)")
        self.inp = nn.Conv1d(in_ch, width, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel - 1) // 2), nn.GELU(),
                          nn.Dropout(dropout), nn.Conv1d(width, width, 1))
            for d in dilations)
        self.act = nn.GELU()
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        """Logits of every hour; residual blocks with pre-activation.

        Args:
            x: tensor (batch, channels, hours).
        Returns:
            Logits (batch, hours).
        """
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(self.act(h))
        return self.out(self.act(h)).squeeze(1)


def build(cfg: dict) -> M2Net:
    """New M2Net with the architecture of config `m2`.

    Args:
        cfg: configuration (block `m2`: width, dilations, kernel, dropout).
    Returns:
        The untrained network.
    """
    mc = cfg["m2"]
    return M2Net(len(CHANNELS), mc["width"], tuple(mc["dilations"]), mc["kernel"], mc["dropout"])


def loss_weights(labels: np.ndarray, edge_h: int) -> np.ndarray:
    """Loss weights of the training crops: hours near the ends of a crop see only part of their receptive field, so
    they are left out.

    Args:
        labels: labels (N, T), -1 = ignore.
        edge_h: hours left out at both ends.
    Returns:
        1 on the labelled hours (label 0 or 1) at least edge_h from both ends of the crop, else 0 (float32).
    """
    w = (labels >= 0).astype(np.float32)
    if edge_h > 0:
        w[..., :edge_h] = 0
        w[..., -edge_h:] = 0
    return w


def train(X: np.ndarray, y: np.ndarray, w: np.ndarray, cfg: dict, seed: int, log=print) -> M2Net:
    """Train a new network (AdamW, cosine learning-rate schedule). Positives weighted by n_neg / n_pos (balanced,
    as M1; at most m2.max_pos_weight). Fixed number of epochs: no early stopping on the held-out fold, which must
    stay unseen.

    Args:
        X: crops (N, C, T); y: labels (N, T) in {0, 1} where w > 0; w: loss weights (N, T) (`loss_weights`).
        cfg: configuration (block `m2`).
        seed: seed of the initialisation (torch) and of the order of the batches (numpy).
        log: function called with the training loss of every epoch.
    Returns:
        The trained network.
    """
    mc = cfg["m2"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=mc["epochs"])
    m = w > 0
    n_pos, n_neg = float((y[m] == 1).sum()), float((y[m] == 0).sum())
    pos_w = torch.tensor(min(n_neg / max(n_pos, 1.0), mc.get("max_pos_weight", 100.0)))
    Xt, yt, wt = torch.from_numpy(X), torch.from_numpy((y == 1).astype(np.float32)), torch.from_numpy(w)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
    for ep in range(mc["epochs"]):
        model.train()
        order = rng.permutation(len(X))
        tot, den = 0.0, 0.0
        for i in range(0, len(order), mc["batch"]):
            b = torch.from_numpy(order[i:i + mc["batch"]])
            out = model(Xt[b])
            l_all = bce(out, yt[b]) * wt[b]
            loss = l_all.sum() / wt[b].sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(l_all.detach().sum())
            den += float(wt[b].sum())
        sched.step()
        log(f"    epoch {ep + 1:2d}/{mc['epochs']}: training loss {tot / max(den, 1.0):.4f}")
    return model


@torch.no_grad()
def predict(model: M2Net, X: np.ndarray, batch: int = 256) -> np.ndarray:
    """Probabilities of every hour of the crops.

    Args:
        model: trained network; X: crops (N, C, T); batch: crops per forward pass.
    Returns:
        float32 array (N, T).
    """
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))).numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.zeros((0, X.shape[-1]), dtype=np.float32)


def crop_starts(n: int, length: int, stride: int) -> list[int]:
    """Start positions of crops of `length` hours every `stride` hours over n hours; the last crop ends at n.

    Args:
        n: hours of the series; length: crop length; stride: step.
    Returns:
        The starts ([0] if n <= length).
    """
    if n <= length:
        return [0]
    s = list(range(0, n - length + 1, stride))
    if s[-1] != n - length:
        s.append(n - length)
    return s


def score_series(models: dict, h: pd.DataFrame, refs: dict, length: int, stride: int, clip: float = 1.0,
                 zone: tuple[int, int] | None = None) -> dict:
    """Score of every hour of a regular hourly frame with every model, from crops of `length` hours every `stride`
    hours. With `zone` = (first, last) position inside a crop (inclusive), an hour is the average of the crops in
    which it falls inside the zone (the positions the network was evaluated on); hours inside no zone, or
    zone=None, get the average of all crops with triangular weights.

    Args:
        models: {fold: model}.
        h: regular hourly frame (columns of `crop_inputs`).
        refs: `features.quiet_refs`; clip: as in `crop_inputs`.
        length, stride: crop length and step (hours).
        zone: (first, last) position, or None.
    Returns:
        {fold: array(len(h))}.
    """
    n = len(h)
    L = min(length, n)
    starts = crop_starts(n, L, stride)
    X = np.stack([crop_inputs(h.iloc[s:s + L], refs, clip) for s in starts])
    pos = np.arange(L)
    tri = 1.0 + np.minimum(pos, L - 1 - pos).astype(np.float64)
    zw = ((pos >= zone[0]) & (pos <= zone[1])).astype(np.float64) if zone is not None else np.zeros(L)
    wsum, zsum = np.zeros(n), np.zeros(n)
    for s in starts:
        wsum[s:s + L] += tri
        zsum[s:s + L] += zw
    out = {}
    for k, model in models.items():
        p = predict(model, X)
        acc, zacc = np.zeros(n), np.zeros(n)
        for s, ps in zip(starts, p):
            acc[s:s + L] += tri * ps
            zacc[s:s + L] += zw * ps
        all_avg = acc / np.where(wsum > 0, wsum, 1.0)
        out[k] = np.where(zsum > 0, zacc / np.where(zsum > 0, zsum, 1.0), all_avg)
    return out
