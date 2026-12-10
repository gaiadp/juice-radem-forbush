"""Step 32: onset errors of the detectors compared on the same gold events (NOTES §8 "Onset errors, paired").

Table I of the report gives, for every detector, the onset MAE on the certain + probable gold events it finds.
The detectors find different events, so the MAEs are not on the same events and carry no interval. Here, for the
detectors of config `report.detectors`:
- per detector: signed onset errors e = detector onset - gold onset on the certain + probable events (matching of
  scripts/19 and 21: inside the labelled parts, one-to-one within `gold.match_tol_h`); bias (mean), median, SD
  and MAE (mean square error = bias² + SD²: a constant bias can be removed by shifting the onsets, the spread
  cannot);
- the onset bias of each detector measured on synthetic FDs only (median error of the detected injections, never
  the gold set): B0 / B1 / B2 from the injections of scripts/11 at `evaluation.onset_paired.synthetic_far`, M1 /
  LR / M2 from their held-out windows at the threshold of the catalogue (peak of the score, as scripts/20), and the
  errors after subtracting it;
- per pair of detectors, on the events both find (raw and bias-corrected errors): mean of |e_a| - |e_b| with its
  bootstrap interval over the events and the exact sign test.

Usage (from the repo root), after scripts 11, 16 / 23, 18 and 20:
    python scripts/32_onset_paired.py
Input : catalogues of config report.detectors, results/label_quiz/gold/ (script 18),
        results/tables/threshold_calibration_injections.csv (script 11), held-out scores of the M1 / M2 runs
        (column `source` of their catalogues; scripts 16 / 23, `--eval-saved` for the versioned models)
Output: results/tables/gold_onset_errors.csv  one row per detector: errors on the gold set, synthetic bias,
                                              errors after the correction
        results/tables/gold_onset_paired.csv  one row per pair of detectors and kind of errors (raw / bias-corrected)
        results/tables/gold_onset_events.csv  one row per certain / probable gold event: error of every detector
"""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import (error_summary, load_heldout, paired_onset_comparison,  # noqa: E402
                                 synthetic_onset_errors)


def load_gold(cfg: dict):
    """Gold events (onset as UTC times), panels and answer key of the quiz (scripts/18_gold_set.py)."""
    gdir = REPO_ROOT / "results" / "label_quiz" / "gold"
    if not (gdir / "gold_events.csv").exists():
        sys.exit("no gold set: run scripts/18_gold_set.py first")
    gold = pd.read_csv(gdir / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    key = gs.read_key(REPO_ROOT / "results" / "label_quiz" / f"label_quiz_{cfg['label_quiz']['version']}_key.csv")
    return gold, pd.read_csv(gdir / "panels.csv"), key


def synthetic_errors(name: str, cat: pd.DataFrame, inj: pd.DataFrame | None, oc: dict) -> tuple[pd.Series, str]:
    """Onset errors (hours) of the detector of a catalogue on the detected synthetic FDs deeper than
    oc["min_depth"]: script 11 injections for B0 / B1 / B2, held-out windows of the run for M1 / M2.

    Args:
        name: catalogue name (B1_gcr, M1_m1_v4_n18_as_B2_gcr, ...); cat: the catalogue (columns source, threshold
            for M1 / M2); inj: threshold_calibration_injections.csv or None; oc: config evaluation.onset_paired.
    Returns:
        (errors of the detected FDs, description of the source); empty errors if the source is missing.
    """
    if name.startswith(("M1", "M2")):
        data = load_heldout(REPO_ROOT / str(cat["source"].iloc[0])) if "source" in cat and len(cat) else None
        if data is None:
            return pd.Series(dtype=float), "held-out scores missing"
        e = synthetic_onset_errors(*data, float(cat["threshold"].iloc[0]), oc["window_h"], oc["min_depth"])
        return e.loc[e["detected"], "err_h"], f"{name[:2]} held-out windows ({len(e)} FDs)"
    det = name.replace("_gaps", "").replace("_", " ")                # B1_gcr -> "B1 gcr"
    hit, err = f"{det}|{float(oc['synthetic_far'])}|hit", f"{det}|{float(oc['synthetic_far'])}|err_h"
    if inj is None or hit not in inj:
        return pd.Series(dtype=float), "script 11 injections missing"
    fd = inj[inj["kind"] == "FD"]
    depth = fd["depth_ch8"] if det.endswith("ch8") else fd["depth_gcr"]
    keep = (depth > oc["min_depth"]) & fd[hit].astype(bool)
    return fd.loc[keep, err].astype(float), f"script 11 at {oc['synthetic_far']:g}/month ({int((depth > oc['min_depth']).sum())} FDs)"


def detector_errors(cfg: dict, gold, panels, key) -> tuple[pd.DataFrame, dict]:
    """Errors of every detector of report.detectors on the certain + probable gold events, its synthetic bias and
    the corrected errors.

    Returns:
        (one row per detector, {label: (raw errors, corrected errors)} indexed by gold event_id)
    """
    gc, oc = cfg["gold"], cfg["evaluation"]["onset_paired"]
    f_inj = path(cfg, "tables_dir") / "threshold_calibration_injections.csv"
    inj = pd.read_csv(f_inj) if f_inj.exists() else None
    rows, lags = [], {}
    for label, d in cfg["report"]["detectors"].items():
        f = REPO_ROOT / d["catalogue"]
        if not f.exists():
            print(f"skip {label}: no {f.relative_to(REPO_ROOT)}")
            continue
        cat = pd.read_csv(f)
        name = f.stem.replace("candidates_", "")
        lag = gs.event_lags(cat["onset"], gold, key, panels, tol_h=gc["match_tol_h"])
        syn, src = synthetic_errors(name, cat, inj, oc)
        bias = float(syn.median()) if len(syn) else np.nan
        lags[label] = (lag, lag - bias)
        s, c = error_summary(lag), error_summary(lag - bias)
        rows.append({"detector": label, "catalogue": name, "n_gold": len(lag), "n_matched": s["n"],
                     "bias_h": s["mean"], "median_h": s["median"], "sd_h": s["sd"], "mae_h": s["mae"],
                     "rmse_h": s["rmse"], "syn_source": src, "syn_n_detected": len(syn), "syn_bias_h": bias,
                     "syn_err_q25_h": syn.quantile(0.25) if len(syn) else np.nan,
                     "syn_err_q75_h": syn.quantile(0.75) if len(syn) else np.nan,
                     "bias_corrected_h": c["mean"], "mae_corrected_h": c["mae"], "rmse_corrected_h": c["rmse"]})
    return pd.DataFrame(rows), lags


def paired_table(lags: dict, gc: dict) -> pd.DataFrame:
    """Paired comparison of every pair of detectors, on the raw and on the bias-corrected errors."""
    rows = []
    for (la, (a, ac)), (lb, (b, bc)) in combinations(lags.items(), 2):
        for kind, x, y in (("raw", a, b), ("bias-corrected", ac, bc)):
            r = paired_onset_comparison(x.to_numpy(), y.reindex(x.index).to_numpy(), gc["bootstrap"], gc["seed"])
            rows.append({"detector_a": la, "detector_b": lb, "errors": kind, **r})
    return pd.DataFrame(rows)


def main():
    """Per-detector errors, synthetic bias and paired comparisons -> three tables."""
    cfg = load_config()
    gold, panels, key = load_gold(cfg)
    det, lags = detector_errors(cfg, gold, panels, key)
    if det.empty:
        sys.exit("no catalogue of report.detectors found")
    pairs = paired_table(lags, cfg["gold"])
    ev = gold[gold["level"].isin(gs.LEVELS["probable+"])].set_index("event_id").sort_values("onset")
    ev = ev[["onset", "level", "depth_pct", "onset_spread_h"]].assign(**{k: v[0] for k, v in lags.items()})

    tab = path(cfg, "tables_dir")
    det.to_csv(tab / "gold_onset_errors.csv", index=False, float_format="%.2f")
    pairs.to_csv(tab / "gold_onset_paired.csv", index=False, float_format="%.3f")
    ev.to_csv(tab / "gold_onset_events.csv", float_format="%.1f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    fmt = lambda v: f"{v:.1f}"  # noqa: E731
    print(f"{len(ev)} certain + probable gold events; spread of the annotators' onsets: median "
          f"{ev['onset_spread_h'].median():.0f} h, max {ev['onset_spread_h'].max():.0f} h\n")
    print(ev.drop(columns=["depth_pct"]).to_string(float_format=fmt))
    print("\n" + det.drop(columns=["catalogue", "syn_source"]).to_string(index=False, float_format=fmt))
    print("\n" + pairs.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {tab / 'gold_onset_errors.csv'}\n-> {tab / 'gold_onset_paired.csv'}\n-> {tab / 'gold_onset_events.csv'}")


if __name__ == "__main__":
    main()
