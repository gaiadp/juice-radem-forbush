"""Step 28: a few relevant FDs in detail for the tutors (PLAN phase 3 "2-3 relevant FDs in detail", NOTES §6.4).

Usage (from the repo root, after scripts 05 (any catalogue), 18 and the catalogues of config
evaluation.fd_details.catalogues):
    python scripts/28_fd_details.py [--events "2025-01-05 23:00" ...]
Input : data/interim/radem_psa_hourly.parquet, results/label_quiz/gold/gold_events.csv (annotator onsets),
        results/tables/nasa_vs_*_tol24h.csv (the NASA predictions and their groups, as script 05), the catalogues
Output: results/figures/fd_details/fd_<YYYYMMDD>.png (one per event), results/tables/fd_details.csv

Events (config evaluation.fd_details.events) = gold-set onsets. For each: shape from the hourly gcr table
(`evaluation.fd_profile`: depth below the pre-event level, main phase, half recovery, SEP peaks before the onset),
the NASA group of predictions matched within ±24 h (strongest type, the prediction of that type closest to the onset,
lag = onset - predicted arrival), and the onsets of the detectors within ±gold.match_tol_h.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import IMPACT_RANK, fd_profile  # noqa: E402
from radem_fd.plotting import plot_fd_detail  # noqa: E402


def nearest(onsets: pd.Series, t: pd.Timestamp, tol_h: float):
    """Onset of a catalogue closest to t if within tol_h hours, else None."""
    d = (onsets - t).abs()
    return onsets.loc[d.idxmin()] if len(d) and d.min() <= pd.Timedelta(hours=tol_h) else None


def matched_group(pp: pd.DataFrame, t0: pd.Timestamp, tol_h: float):
    """Predictions of the groups with at least one prediction within ±tol_h of t0, and the reference one
    (strongest type, closest to t0)."""
    lag = (t0 - pp["predicted_impact_time"]) / pd.Timedelta("1h")
    groups = pp.loc[lag.abs() <= tol_h, "group"].unique()
    f = pp.assign(matched=pp["group"].isin(groups), lag_h=lag)
    g = f[f["matched"]]
    if not len(g):
        return f, None
    g = g[g["impact_type"].map(IMPACT_RANK) == g["impact_type"].map(IMPACT_RANK).min()]
    return f, g.loc[g["lag_h"].abs().idxmin()]


def main():
    cfg = load_config()
    fc = cfg["evaluation"]["fd_details"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", nargs="*", default=fc["events"], help="gold-set onsets, 'YYYY-MM-DD HH:MM' UTC")
    args = ap.parse_args()
    tables = path(cfg, "tables_dir")
    out_dir = path(cfg, "figures_dir") / "fd_details"
    out_dir.mkdir(parents=True, exist_ok=True)
    tol = 24

    h = pd.read_parquet(path(cfg, "psa_hourly"))
    gold = pd.read_csv(REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    f05 = [f for f in sorted(tables.glob(f"nasa_vs_*_tol{tol}h.csv")) if "groups" not in f.name][0]
    pp = pd.read_csv(f05, parse_dates=["predicted_impact_time"])
    link = pp["link"].fillna(pp.get("unformated_link")) if "unformated_link" in pp else pp["link"]
    pp = pp.assign(link=link)
    cats = {d: pd.to_datetime(pd.read_csv(REPO_ROOT / f)["onset"], utc=True) for d, f in fc["catalogues"].items()}

    rows = []
    for ev in args.events:
        t0 = pd.Timestamp(ev, tz="UTC")
        g = gold.loc[(gold["onset"] - t0).abs().idxmin()]
        if abs(g["onset"] - t0) > pd.Timedelta("1h"):
            print(f"{ev}: not a gold-set onset, skipped")
            continue
        prof = fd_profile(h, t0)
        fore, ref = matched_group(pp, t0, tol)
        det = {d: nearest(c, t0, cfg["gold"]["match_tol_h"]) for d, c in cats.items()}
        nasa_txt = (f"NASA {ref['impact_type']} forecast {ref['predicted_impact_time']:%d/%m %H:%M} UTC "
                    f"(onset {ref['lag_h']:+.0f} h)" if ref is not None else "no NASA forecast within ±24 h")
        title = (f"FD of {t0:%d/%m/%Y}: depth {100 * prof['depth']:+.1f} % ({g['level']} in the gold set) — {nasa_txt}")
        fig = plot_fd_detail(h, t0, prof, fore, det, before_d=fc["before_d"], after_d=fc["after_d"], title=title)
        fig.savefig(out_dir / f"fd_{t0:%Y%m%d}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        n_group = int(fore["matched"].sum())
        rows.append({
            "onset_gold": t0, "gold_level": g["level"], "annotators_marked": f"{g['n_marked']}/{g['n_eligible']}",
            "onset_spread_h": g["onset_spread_h"], "two_step_frac": g["two_step_frac"],
            "sep_before_frac": g["sep_before_frac"],
            "depth_pct": 100 * prof["depth"], "t_min": prof["t_min"], "main_phase_h": prof["main_phase_h"],
            "recovery_half_h": prof["recovery_half_h"], "recovery_masked_frac": prof["recovery_masked_frac"],
            "pre_level_pct": 100 * prof["pre_level"],
            "ch1_peak_x": prof.get("ch1_peak"), "hi2_peak_x": prof.get("hi2_peak"),
            "sep_flag_h_before": prof["sep_flag_h_before"],
            "nasa_type": ref["impact_type"] if ref is not None else None,
            "nasa_predicted_arrival": ref["predicted_impact_time"] if ref is not None else pd.NaT,
            "nasa_lag_h": ref["lag_h"] if ref is not None else np.nan,
            "nasa_activity_id": ref["activity_id"] if ref is not None else None,
            "nasa_link": ref["link"] if ref is not None else None, "nasa_predictions_in_group": n_group,
            **{f"{d}_onset_lag_h": ((t - t0) / pd.Timedelta("1h")) if t is not None else np.nan
               for d, t in det.items()}})
        print(f"{t0:%Y-%m-%d}: depth {100 * prof['depth']:+.1f} %, main phase {prof['main_phase_h']:.0f} h, "
              f"half recovery {prof['recovery_half_h']:.0f} h, ch1 x{prof.get('ch1_peak', np.nan):.0f}; {nasa_txt}")
    out = pd.DataFrame(rows)
    out.to_csv(tables / "fd_details.csv", index=False, float_format="%.2f")
    print(f"-> {out_dir}, {tables / 'fd_details.csv'}")


if __name__ == "__main__":
    main()
