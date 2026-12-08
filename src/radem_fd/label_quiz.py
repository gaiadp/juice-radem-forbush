"""Data of the labelling quiz (scripts/06_label_quiz.py): panels of the hourly PSA table, as plain lists.

A panel shows panel_days of data plus tail_days on the right; FD onsets are marked only in the labelled part
(the last step_days before the tail), so every day of the period is labelled exactly once. The grey context on
the left belongs to the previous panel; the tail on the right only lets a late FD have its minimum marked.
Times inside a panel are hours from the panel start (UTC); GCR values are % relative to the panel median.
Blind version (`blind_panels`): the page gets no dates at all (panels in random order, random codes, x axis in
days of the panel); the dates stay in a separate key file used to merge the answers (NOTES §6.3).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).with_name("templates") / "label_quiz.html"


def nvalid_column(channel: str) -> str:
    """Column with the valid minutes of a channel's group in the hourly table (gcr has its own).

    Args:
        channel: channel name (e.g. ch8, e3, gcr).
    Returns:
        The n_valid column name.
    """
    if channel == "gcr":
        return "n_valid_gcr"
    return "n_valid_" + re.match(r"[a-z]+", channel).group(0)


def panel_windows(start, end, panel_days: int, step_days: int, tail_days: int = 0) -> list[dict]:
    """Panels whose labelled parts [label_t0, label_t1) tile [start, end) (the last one is cut at end). Each panel also
    shows panel_days - step_days days before its labelled part, as context.

    Args:
        start, end: period to tile.
        panel_days: days shown before the end of the labelled part; step_days: length of the labelled part.
        tail_days: days shown after the labelled part.
    Returns:
        One dict per panel: t0, label_t0, label_t1, t1.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    lead, step = pd.Timedelta(days=panel_days - step_days), pd.Timedelta(days=step_days)
    out, t = [], start
    while t < end:
        label_t1 = min(t + step, end)
        out.append({"t0": t - lead, "label_t0": t, "label_t1": label_t1, "t1": label_t1 + pd.Timedelta(days=tail_days)})
        t += step
    return out


def _binned(h: pd.DataFrame, channel: str, rule: str, min_coverage: float) -> tuple[pd.Series, pd.Series]:
    """Counts and valid minutes per bin; bins below min_coverage -> NaN.
    Hours whose counts are NaN (low coverage, channel mask) add no valid minutes."""
    hc = h[f"{channel}_counts"]
    counts = hc.resample(rule).sum(min_count=1)
    valid = h[nvalid_column(channel)].where(hc.notna()).resample(rule).sum()
    full = pd.Timedelta(rule) / pd.Timedelta("1min")
    ok = valid >= min_coverage * full
    return counts.where(ok), valid.where(ok)


def _hours(index: pd.DatetimeIndex, t0: pd.Timestamp, rule: str) -> list[float]:
    """Bin centres in hours from t0."""
    centre = index + pd.Timedelta(rule) / 2
    return [round(x, 3) for x in ((centre - t0) / pd.Timedelta("1h")).tolist()]


def _clean(values, ndigits: int = 2) -> list:
    """Values rounded to ndigits, None for non-finite ones (JSON of the quiz page)."""
    return [None if not np.isfinite(v) else round(float(v), ndigits) for v in np.asarray(values, dtype=float)]


def build_panel(h: pd.DataFrame, t0, label_t0, label_t1, t1, cfg: dict) -> dict:
    """Data of one quiz panel: GCR channels at cfg['bin'] and daily (% vs the panel median), SEP channels hourly, gaps.
    Error bars: Poisson x cfg['err_scale'][channel] (summed channels share some counts, var/mean > 1).

    Args:
        h: hourly table.
        t0, label_t0, label_t1, t1: panel span and labelled part.
        cfg: config `label_quiz`.
    Returns:
        JSON-ready dict: the four dates (ISO), hours, label_h, label_end_h, bin_h, gcr {channel: t, y, err, td, yd},
        sep {channel: t, y}, gaps, label_coverage.
    """
    t0, label_t0, label_t1, t1 = (pd.Timestamp(x) for x in (t0, label_t0, label_t1, t1))
    w = h.loc[(h.index >= t0) & (h.index < t1)]
    w = w.reindex(pd.date_range(t0, t1, freq="1h", inclusive="left"))
    rule, cov = cfg["bin"], cfg["min_coverage"]
    panel = {"t0": t0.isoformat(), "label_t0": label_t0.isoformat(), "t1": t1.isoformat(),
             "label_t1": label_t1.isoformat(), "hours": (t1 - t0) / pd.Timedelta("1h"),
             "label_h": (label_t0 - t0) / pd.Timedelta("1h"), "label_end_h": (label_t1 - t0) / pd.Timedelta("1h"),
             "bin_h": pd.Timedelta(rule) / pd.Timedelta("1h"), "gcr": {}, "sep": {}}
    for c in cfg["gcr_channels"]:
        n, v = _binned(w, c, rule, cov)
        rate = n / v
        ref = rate.loc[rate.index < label_t1].median()
        k = cfg.get("err_scale", {}).get(c, 1.0)
        nd, vd = _binned(w, c, "1D", cov)
        panel["gcr"][c] = {"t": _hours(rate.index, t0, rule), "y": _clean(100 * (rate / ref - 1)),
                           "err": _clean(100 * k * np.sqrt(n) / v / ref),
                           "td": _hours(nd.index, t0, "1D"), "yd": _clean(100 * (nd / vd / ref - 1))}
    for c in cfg["sep_channels"]:
        n, v = _binned(w, c, "1h", cov)
        panel["sep"][c] = {"t": _hours(n.index, t0, "1h"), "y": _clean(60 * n / v, 1)}
    bad = w[f"{cfg['gcr_channels'][0]}_counts"].isna().to_numpy()
    gaps, i = [], 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j < len(bad) and bad[j]:
                j += 1
            gaps.append([i, j])
            i = j
        else:
            i += 1
    panel["gaps"] = gaps
    label_hours = (w.index >= label_t0) & (w.index < label_t1)
    panel["label_coverage"] = round(float((~bad[label_hours]).mean()), 3)
    return panel


def simulated_hourly(seed: int, days: int = 28) -> pd.DataFrame:
    """Fake hourly table for the practice panel: Poisson counts at the 2025 levels and one moderate FD (no SEP), only
    to try the interface.

    Args:
        seed: random seed.
        days: length (days).
    Returns:
        Hourly table with the columns `build_panel` needs.
    """
    rng = np.random.default_rng(seed)
    t = pd.date_range("2000-01-01", periods=days * 24, freq="1h", tz="UTC")
    x = np.arange(len(t)) / 24.0
    slow = 1 + 0.015 * np.sin(2 * np.pi * x / 11)
    onset, fall_d, tau_d, depth = 15.3, 0.8, 3.5, 0.05
    dt = x - onset
    fd = np.where(dt < 0, 0, np.where(dt < fall_d, depth * dt / fall_d, depth * np.exp(-(dt - fall_d) / tau_d)))
    out = pd.DataFrame(index=t)
    out["gcr_counts"] = rng.poisson(3060 * slow * (1 - fd)).astype(float)
    out["ch8_counts"] = rng.poisson(380 * slow * (1 - fd)).astype(float)
    out["ch1_counts"] = rng.poisson(33, len(t)).astype(float)
    out["hi2_counts"] = rng.poisson(45, len(t)).astype(float)
    for col in ["n_valid_gcr", "n_valid_ch", "n_valid_hi"]:
        out[col] = 60.0
    gap = (x > 6.0) & (x < 6.9)
    out.loc[gap, ["n_valid_gcr", "n_valid_ch", "n_valid_hi"]] = 0.0
    out.loc[gap, ["gcr_counts", "ch8_counts", "ch1_counts", "hi2_counts"]] = np.nan
    return out


DATE_KEYS = ("t0", "label_t0", "label_t1", "t1")
_CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I


def blind_panels(panels: list[dict], seed: int) -> tuple[list[dict], pd.DataFrame]:
    """Shuffle the panels, give each a random code as `id` and remove the dates, so that annotators cannot recognise
    known events from the date.

    Args:
        panels: `build_panel` outputs, in chronological order.
        seed: random seed.
    Returns:
        The panels for the page, and the key table (id, quiz_position, chronological_no, dates, label_h,
        label_end_h, label_coverage); the key must not be sent with the page.
    """
    rng = np.random.default_rng(seed)
    codes: set[str] = set()
    while len(codes) < len(panels):
        codes.add("Q-" + "".join(rng.choice(list(_CODE_CHARS), 4)))
    codes = sorted(codes)
    rng.shuffle(codes)
    order = rng.permutation(len(panels))
    out, key = [], []
    for k, i in enumerate(order):
        p = panels[i]
        code = codes[k]
        key.append({"id": code, "quiz_position": k + 1, "chronological_no": int(i) + 1,
                    **{d: p[d] for d in DATE_KEYS}, "label_h": p["label_h"], "label_end_h": p["label_end_h"],
                    "label_coverage": p["label_coverage"]})
        out.append({**{k2: v for k2, v in p.items() if k2 not in DATE_KEYS}, "id": code})
    return out, pd.DataFrame(key)


def strip_dates(panel: dict) -> dict:
    """Panel without absolute dates (practice panel of the blind version).

    Args:
        panel: `build_panel` output.
    Returns:
        Copy without the DATE_KEYS.
    """
    return {k: v for k, v in panel.items() if k not in DATE_KEYS}


def render(panels: list[dict], example: dict, meta: dict, out: Path) -> Path:
    """Write the self-contained quiz page: the data are inserted as JSON into the HTML template.

    Args:
        panels: panels of the quiz; example: practice panel; meta: settings shown by the page (version, ...).
        out: output HTML file.
    Returns:
        out.
    """
    data = json.dumps({"meta": meta, "panels": panels, "example": example}, separators=(",", ":"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__QUIZ_DATA__*/null", data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
