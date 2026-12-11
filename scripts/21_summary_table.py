"""Step 21: one table with every comparison of the detector catalogues (NOTES §8 "Final table of the report").

One row per catalogue (results/tables/candidates_*.csv, the low-threshold B2 one excluded):
- real series: number of candidates and candidates per month;
- gold set of the quiz (scripts/18_gold_set.py): recall on certain / certain + probable / all events, precision
  (strict, lenient), onset lag and MAE vs the gold onsets (same code as scripts/19_gold_comparison.py);
- NASA predictions (scripts/05_nasa_comparison.py, tolerance `--nasa-tol` h): Impact predictions confirmed, the
  same fraction for the shifted prediction list (chance), p-value; share of the candidates near a prediction;
  median lag (onset - predicted arrival, hours) of the matched Impact groups, one lag per group as in
  scripts/27_nasa_lag_distribution.py, with its 95 % bootstrap interval (> 0: FD after the predicted arrival);
- synthetic V5 injections, recall corrected for chance by depth bin, all on the same windows when possible:
  M1 / LR / M2 from their out-of-fold score series on the held-out windows of the dataset builder (scripts/16, 23),
  at the threshold of the catalogue (detected = a score above the threshold in [onset - 48 h, onset + 72 h]; chance
  from the plain windows at random times); B0 / B1 / B2 from scripts/33_heldout_rules.py on the same windows, at the
  threshold of the catalogue (results/tables/heldout_rules_recall.csv), or, if that table is missing or has another
  threshold, from the 600 injections of scripts/11_threshold_calibration.py at `--synthetic-far` (another set:
  comparable in trend only). The column `synthetic_source` says which.

Usage (from the repo root), after scripts 05 (for every catalogue), 11 or 33, 16, 18 and 20:
    python scripts/21_summary_table.py
Output: results/tables/summary_comparison.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.calibration import corrected_recall  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import group_lags, load_heldout, median_ci  # noqa: E402

BINS = [(0.02, 0.03), (0.03, 0.05), (0.05, 0.08), (0.05, 1.0)]
H = pd.Timedelta("1h")


def bin_name(lo, hi):
    """Column name of the synthetic recall in the depth bin (lo, hi] (hi >= 1: above lo)."""
    return f"syn_recall_{lo * 100:g}-{hi * 100:g}%" if hi < 1 else f"syn_recall_>{lo * 100:g}%"


def nasa_lag_columns(tab: Path, name: str, tol: int, onsets) -> dict:
    """Median lag of the Impact groups matched within ±tol h (scripts/27_nasa_lag_distribution.py)."""
    f, fg = tab / f"nasa_vs_{name}_tol{tol}h.csv", tab / f"nasa_vs_{name}_groups_tol{tol}h.csv"
    if not (f.exists() and fg.exists()):
        return {}
    pp = pd.read_csv(f, parse_dates=["predicted_impact_time"])
    gl = group_lags(pp["predicted_impact_time"], pp["impact_type"], pp["group"],
                    pd.to_datetime(onsets, utc=True), tol)
    x = gl.loc[gl["matched"] & (gl["impact_type"] == "Impact"), "lag_h"]
    med, lo, hi = median_ci(x)
    return {"nasa_impact_groups_matched": len(x), "nasa_impact_lag_median_h": med,
            "nasa_impact_lag_median_lo": lo, "nasa_impact_lag_median_hi": hi}


def nasa_columns(tab: Path, name: str, tol: int) -> dict:
    """NASA columns of one catalogue from the summary of scripts/05 at tolerance `tol`.

    Args:
        tab: results/tables; name: catalogue name; tol: tolerance (hours).
    Returns:
        nasa_impact_confirmed ("k/n"), nasa_impact_frac, nasa_impact_chance (shifted lists), nasa_impact_p,
        nasa_candidates_near_pred; {} if script 05 has not been run for the catalogue.
    """
    f = tab / f"nasa_vs_{name}_summary.csv"
    if not f.exists():
        return {}
    s = pd.read_csv(f)
    s = s[s["tol_h"] == tol]
    imp = s[(s["level"] == "prediction") & (s["impact_type"] == "Impact")]
    fd = s[(s["level"] == "fd") & (s["impact_type"] == "all")]
    out = {}
    if len(imp):
        r = imp.iloc[0]
        out.update({"nasa_impact_confirmed": f"{int(r['confirmed'])}/{int(r['confirmed'] + r['not_observed'])}",
                    "nasa_impact_frac": r["confirmed_frac"], "nasa_impact_chance": r["null_shift_mean"],
                    "nasa_impact_p": r["p_shift"]})
    if len(fd):
        out["nasa_candidates_near_pred"] = fd.iloc[0]["confirmed_frac"]
    return out


def synthetic_from_script11(rec: pd.DataFrame, name: str, far: float) -> dict:
    """Synthetic recall of a B0 / B1 / B2 catalogue per depth bin, from the recall table of scripts/11 at the
    false-alarm rate `far`.

    Args:
        rec: threshold_calibration_recall.csv; name: catalogue name; far: false alarms per month.
    Returns:
        synthetic_source, synthetic_threshold and one column per depth bin; {} if the detector is not in the table
        (or is the literal B0).
    """
    det = name.replace("_gaps", "").replace("_", " ")          # B1_gcr -> "B1 gcr", B0_gaps_ch8 -> "B0 ch8"
    r = rec[(rec["detector"] == det) & np.isclose(rec["target_far"], far)]
    if r.empty or "literal" in name:
        return {}
    out = {"synthetic_source": f"script 11 at {far:g}/month", "synthetic_threshold": r["threshold"].iloc[0]}
    by = r.set_index("depth_bin")["recall_corrected"]
    for lo, hi in BINS:
        key = f"({lo}, {hi}]" if hi < 1 else f"> {lo * 100:g}%"
        out[bin_name(lo, hi)] = by.get(key, np.nan)
    return out


HELDOUT_RULES = {"B0_gaps_ch8": "B0", "B1_gcr": "B1", "B2_gcr": "B2"}   # catalogue -> detector of scripts/33


def synthetic_from_heldout(held: pd.DataFrame | None, name: str, thr) -> dict:
    """Synthetic recall of a B0 / B1 / B2 catalogue on the held-out windows of the dataset (scripts/33), if that
    table has the detector at the threshold of the catalogue.

    Args:
        held: heldout_rules_recall.csv or None; name: catalogue name; thr: threshold of the catalogue.
    Returns:
        synthetic_source, synthetic_threshold, synthetic_chance and one column per depth bin; {} otherwise.
    """
    det = HELDOUT_RULES.get(name)
    if held is None or det is None or thr is None:
        return {}
    r = held[(held["detector"] == det) & np.isclose(held["threshold"], float(thr))]
    if r.empty:
        return {}
    r = r.iloc[0]
    return {"synthetic_source": "held-out windows (script 33)", "synthetic_threshold": r["threshold"],
            "synthetic_chance": r["chance"], **{bin_name(lo, hi): r[bin_name(lo, hi)] for lo, hi in BINS}}


def m1_synthetic(scores: pd.DataFrame, events: pd.DataFrame, thr: float, seed: int = 0) -> dict:
    """Recall corrected for chance of M1 on the held-out windows at threshold thr (times as float hours)."""
    t0 = pd.Timestamp("2020-01-01", tz="UTC")
    s = scores.assign(th=(scores["time"] - t0) / H)
    ab = {w: g["th"].to_numpy() for w, g in s[s["score"] > thr].groupby("window_id")}

    def hit(w, th):
        """True if window w has an hour scored above thr within -48 / +72 h of the onset th (hours)."""
        x = ab.get(w)
        return x is not None and bool(((x - th >= -48) & (x - th <= 72)).any())

    fd = events[(events["kind"] == "fd") & events["in_visible"].astype(bool)]
    fd = fd[fd["window_id"].isin(set(s["window_id"]))]
    det = np.array([hit(w, th) for w, th in zip(fd["window_id"], (fd["onset"] - t0) / H)])
    rng = np.random.default_rng(seed)
    p0_hits = []
    for w, g in s[s["type"] == "plain"].groupby("window_id"):
        th = g["th"].to_numpy()   # scored hours = anchor hours (72 h after the span start ... 144 h before its end)
        p0_hits.append(hit(w, th[rng.integers(len(th))]))
    p0 = float(np.mean(p0_hits)) if p0_hits else np.nan
    out = {"synthetic_source": "M1 held-out windows", "synthetic_threshold": thr, "synthetic_chance": p0}
    depth = fd["depth_gcr"].to_numpy()
    for lo, hi in BINS:
        m = (depth > lo) & (depth <= hi)
        out[bin_name(lo, hi)] = corrected_recall(float(det[m].mean()), p0) if m.any() else np.nan
    return out


def load_gold(cfg: dict):
    """Gold set of the quiz (scripts/18_gold_set.py): events (onset as UTC times), panels and answer key; three
    None if it has not been built (the gold columns stay empty)."""
    gdir = REPO_ROOT / "results" / "label_quiz" / "gold"
    if not (gdir / "gold_events.csv").exists():
        print("no gold set (scripts/18_gold_set.py): gold columns empty")
        return None, None, None
    gold = pd.read_csv(gdir / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    panels = pd.read_csv(gdir / "panels.csv")
    key = gs.read_key(REPO_ROOT / "results" / "label_quiz" / f"label_quiz_{cfg['label_quiz']['version']}_key.csv")
    return gold, panels, key


def m1_data(src: str, cache: dict):
    """Held-out score series and events of the M1 run in folder src (<dataset>/<features>/<m1>), read once and
    kept in `cache` (several catalogues come from the same run); None if the run has no score file."""
    if src not in cache:
        cache[src] = load_heldout(REPO_ROOT / src)
    return cache[src]


def main():
    """One row per catalogue: gold set, NASA and synthetic recall -> summary_comparison.csv."""
    cfg = load_config()
    gc = cfg["gold"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nasa-tol", type=int, default=24)
    ap.add_argument("--synthetic-far", type=float, default=0.5)
    args = ap.parse_args()
    tab = path(cfg, "tables_dir")
    cats = sorted(p for p in tab.glob("candidates_*.csv") if not p.stem.endswith("_low"))

    gold, panels, key = load_gold(cfg)
    f11 = tab / "threshold_calibration_recall.csv"
    rec11 = pd.read_csv(f11) if f11.exists() else None
    if rec11 is None:
        print("no results/tables/threshold_calibration_recall.csv (scripts/11_threshold_calibration.py): "
              "synthetic columns of B0 / B1 / B2 empty")
    f33 = tab / "heldout_rules_recall.csv"
    held = pd.read_csv(f33) if f33.exists() else None
    m1_cache = {}
    h = pd.read_parquet(path(cfg, "psa_hourly"), columns=["in_scope"])
    months = float(h["in_scope"].astype(bool).sum()) / 730.5

    rows, missing_nasa = [], []
    for f in cats:
        c = pd.read_csv(f)
        name = f.stem.replace("candidates_", "")
        row = {"detector": name, "n_candidates": len(c), "per_month": len(c) / months}
        if gold is not None:
            r, _ = gs.compare_catalogue(name, c["onset"], gold, key, panels, gc["match_tol_h"], gc["bootstrap"],
                                        gc["seed"])
            row.update({f"gold_{k}": v for k, v in r.items() if k not in ("detector", "tol_h", "n_candidates")
                        and not k.startswith("n_gold")})
        nasa = nasa_columns(tab, name, args.nasa_tol)
        if not nasa:
            missing_nasa.append(f)
        row.update(nasa)
        row.update(nasa_lag_columns(tab, name, args.nasa_tol, c["onset"]))
        if name.startswith(("M1", "M2")) and "source" in c and "threshold" in c and len(c):
            data = m1_data(str(c["source"].iloc[0]), m1_cache)
            if data is not None:
                row.update(m1_synthetic(*data, float(c["threshold"].iloc[0]), gc["seed"]))
                row["synthetic_source"] = f"{name[:2]} held-out windows"
        else:
            thr = c["threshold"].iloc[0] if "threshold" in c and len(c) else None
            row.update(synthetic_from_heldout(held, name, thr)
                       or (synthetic_from_script11(rec11, name, args.synthetic_far) if rec11 is not None else {}))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(tab / "summary_comparison.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["detector", "n_candidates", "per_month", "gold_recall_certain", "gold_recall_probable+", "gold_recall_all",
            "gold_precision_strict", "gold_onset_mae_h", "nasa_impact_confirmed", "nasa_impact_frac",
            "nasa_impact_chance", "nasa_candidates_near_pred", "nasa_impact_lag_median_h"] + [bin_name(*b) for b in BINS] + ["synthetic_source"]
    print(out[[c for c in show if c in out]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if gold is not None:
        print(f"\ngold: {gold['level'].value_counts().to_dict()} events, match within +-{gc['match_tol_h']} h")
    for f in missing_nasa:
        print(f"NASA columns missing for {f.name}: python scripts/05_nasa_comparison.py --candidates {f.relative_to(REPO_ROOT)}")
    print(f"\n-> {tab / 'summary_comparison.csv'}")


if __name__ == "__main__":
    main()
