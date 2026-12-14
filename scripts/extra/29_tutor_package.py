"""Step 29: one folder to send to the tutors: the selected figures, two summary tables and a README with the captions.

Usage (from the repo root, after scripts 21, 27 and 28):
    python scripts/extra/29_tutor_package.py [--m1 M1_m1_v4_far1]
Input : results/tables/summary_comparison.csv (script 21), nasa_lags_tol24h_stats.csv and
        nasa_good_matches_Impact_tol24h.csv (script 27), results/figures/nasa_lags/ (27), results/figures/fd_details/ (28)
Output: results/for_tutors/ (not versioned):
            figures/summary/          median NASA lags of all detectors, lags of the gold set
            figures/B1|B2|M1/         the same four figures per detector (lags all / Impact / Minor + Glancing, misses)
            figures/fd_details/       the FDs shown in detail
            detectors_summary.csv     one row per detector (B1, B2, M1; gold set as NASA reference)
            nasa_impact_matches.csv   Impact groups of NASA predictions matched within ±24 h by a detector or the
                                      gold set: predicted arrival, onsets, lags
            README.md                 contents and captions
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402

DETECTORS = {"B1": "B1_gcr", "B2": "B2_gcr"}


def fmt_time(s: pd.Series) -> pd.Series:
    """UTC times as "YYYY-MM-DD HH:MM" strings ("" for missing values)."""
    return pd.to_datetime(s, utc=True).dt.strftime("%Y-%m-%d %H:%M").fillna("")


def detectors_summary(tables: Path, names: dict) -> pd.DataFrame:
    """One row per detector (and the gold set as NASA reference) for the tutors: candidates, gold-set recall /
    precision / onset error, Impact groups matched vs chance and median NASA lag, synthetic recall.

    Args:
        tables: results/tables (summary_comparison.csv of scripts/21, nasa_lags_tol24h_stats.csv of scripts/27).
        names: {label: catalogue name}.
    Returns:
        The summary table (detectors_summary.csv).
    """
    summ = pd.read_csv(tables / "summary_comparison.csv").set_index("detector")
    lag = pd.read_csv(tables / "nasa_lags_tol24h_stats.csv")
    lag = lag[lag["set"] == "Impact"].set_index("catalogue")
    rows = []
    for label, name in list(names.items()) + [("Gold set (reference)", "Gold")]:
        s = summ.loc[name] if name in summ.index else pd.Series(dtype=object)
        g = lag.loc[name]
        rows.append(
            {
                "detector": label,
                "catalogue": name if name != "Gold" else "gold_events.csv (annotators)",
                "candidates": s.get("n_candidates"),
                "candidates_per_month": s.get("per_month"),
                "gold_recall_certain": s.get("gold_recall_certain"),
                "gold_recall_certain_probable": s.get("gold_recall_probable+"),
                "gold_precision": s.get("gold_precision_strict"),
                "onset_vs_gold_median_h": s.get("gold_onset_lag_median_h"),
                "onset_vs_gold_mae_h": s.get("gold_onset_mae_h"),
                "nasa_impact_groups_matched": f"{int(g['matched'])}/{int(g['groups'])}",
                "nasa_impact_groups_by_chance": round(g["chance_matched"], 1),
                "nasa_lag_median_h": round(g["median_lag_h"], 1),
                "nasa_lag_median_ci95_h": f"[{g['median_ci95_lo']:+.0f}, {g['median_ci95_hi']:+.0f}]",
                "nasa_lag_mae_h": round(g["mae_h"], 1),
                "synthetic_recall_depth_3_5pct": s.get("syn_recall_3-5%"),
                "synthetic_recall_depth_5_8pct": s.get("syn_recall_5-8%"),
            }
        )
    df = pd.DataFrame(rows).round(2)
    df["candidates"] = df["candidates"].astype("Int64")
    return df


def impact_matches(tables: Path) -> pd.DataFrame:
    """Impact groups of NASA predictions matched by at least one detector or the gold set, with each onset and lag.

    Args:
        tables: results/tables (nasa_good_matches_Impact_tol24h.csv of scripts/27).
    Returns:
        The table for the tutors (nasa_impact_matches.csv).
    """
    m = pd.read_csv(tables / "nasa_good_matches_Impact_tol24h.csv")
    dets = [c[: -len("_lag_h")] for c in m.columns if c.endswith("_lag_h")]
    m = m[m[[f"{d}_lag_h" for d in dets]].notna().any(axis=1)].copy()
    out = pd.DataFrame(
        {
            "first_prediction": fmt_time(m["first_prediction"]),
            "last_prediction": fmt_time(m["last_prediction"]),
            "n_predictions": m["n_predictions"],
        }
    )
    for d in dets:
        out[f"{d}_onset"] = fmt_time(m[f"{d}_onset"])
        out[f"{d}_lag_h"] = m[f"{d}_lag_h"].round(1)
    out["detectors_matched"] = m["n_detectors"]
    return out.reset_index(drop=True)


LAG_CAPTIONS = """Figures are in `figures/`: `summary/` (all detectors together), `B1/`, `B2/`, `M1/` (the same four
figures for each detector) and `fd_details/`.

**summary/median_lag_Impact.png** — Median lag (FD onset − NASA predicted arrival) of the Impact groups of predictions
matched within ±24 h, per detector and for the gold-set onsets marked by the annotators, with 95 % bootstrap intervals.
Right: median onset lag of each detector vs the gold set (B1 late, B2 early), which shifts its NASA lags by the same
amount. All medians are +2…+7 h and all intervals contain 0: no detectable systematic NASA timing error.

**summary/lags_Gold_Impact.png** — Lags of the Impact groups matched by the gold-set onsets (no detector involved).

**B1/, B2/, M1/ lags_<catalogue>_<set>.png** — Lags of the groups of predictions matched within ±24 h (one lag per
group: bursts of forecasts of one event count once): all types (`all`), `Impact`, Minor Impact + Glancing Blow
(`MinorImpact_GlancingBlow`); dashed red = expected by chance (prediction list shifted by ±7–60 days). Same y scale in
all of them. Only the Impact groups show a clear excess over chance near 0.

**B1/, B2/, M1/ misses_<catalogue>_Impact.png** — Impact groups without a matched FD: distance to the nearest detected
onset (outer bins = beyond ±7 days). Few misses have an FD just outside the tolerance; most have none within days.
"""


def fd_captions(table: Path) -> str:
    """One line per FD of the detail figures (table of script 28)."""
    if not table.exists():
        return ""
    d = pd.read_csv(table, parse_dates=["onset", "nasa_predicted_impact_time"])
    lines = []
    for _, r in d.iterrows():
        lag = lambda c: "not found" if pd.isna(r[c]) else f"{r[c]:+.0f} h"
        lines.append(
            f"**fd_{r.onset:%Y%m%d}.png** — FD with gold-set onset {r.onset:%d/%m/%Y %H:%M} UTC ({r.gold_level}, marked by "
            f"{r.gold_annotators_marked} experts), depth {r.depth_pct:.1f} %, main phase {r.main_phase_h:.0f} h. NASA "
            f"{r.nasa_impact_type} prediction of {r.nasa_predicted_impact_time:%d/%m %H:%M} UTC ({r.nasa_predictions_in_group} "
            f"forecasts in the group): FD onset {r.nasa_lag_h:+.0f} h after the predicted arrival. Detector onset minus "
            f"gold onset: B1 {lag('B1_onset_lag_h')}, B2 {lag('B2_onset_lag_h')}, M1 {lag('M1_onset_lag_h')}.\n"
        )
    return "\n".join(lines)


def main():
    """Copy the selected figures, write the two summary tables and the README of the package."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--m1", default="M1_m1_v4_far1", help="M1 catalogue name")
    args = ap.parse_args()
    tables, figs = path(cfg, "tables_dir"), path(cfg, "figures_dir")
    out = REPO_ROOT / "results" / "for_tutors"
    (out / "figures").mkdir(
        parents=True, exist_ok=True
    )  # files are overwritten, nothing is deleted

    names = {**DETECTORS, "M1": args.m1}
    detectors_summary(tables, names).to_csv(out / "detectors_summary.csv", index=False)
    impact_matches(tables).to_csv(out / "nasa_impact_matches.csv", index=False)

    lag_dir, fd_dir = figs / "nasa_lags", figs / "fd_details"
    # same figures for every detector, one subfolder each; summary and FD details in their own subfolders
    selected = {
        "summary": [
            lag_dir / "median_lag_Impact.png",
            lag_dir / "lags_Gold_Impact.png",
        ],
        "fd_details": sorted(fd_dir.glob("fd_*.png")),
    }
    for d, name in names.items():
        selected[d] = [
            lag_dir / f"lags_{name}_{k}.png"
            for k in ("all", "Impact", "MinorImpact_GlancingBlow")
        ]
        selected[d] += [lag_dir / f"misses_{name}_Impact.png"]
    n_fig = 0
    for sub, files in selected.items():
        (out / "figures" / sub).mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.exists():
                shutil.copy2(f, out / "figures" / sub / f.name)
                n_fig += 1
            else:
                print(f"missing: {f.relative_to(REPO_ROOT)} (run scripts 27 / 28)")

    fd_caps = fd_captions(Path("results/tables/fd_details.csv"))
    readme = f"""# JUICE / RADEM Forbush decreases — material for the tutors

Detectors: B1 = threshold on the combined GCR channel (`B1_gcr`), B2 = matched filter (`B2_gcr`), M1 = gradient
boosting on window features (`{args.m1}`); gold set = onsets marked by the annotators in the labelling quiz.
NASA: DONKI predicted arrivals at JUICE, grouped in bursts of 48 h; match tolerance ±24 h.

**What is counted.** The NASA lists hold 329 predictions (79 Impact, 45 Minor Impact, 205 Glancing Blow) for
01/12/2024–06/07/2026; many are the same forecast for several CMEs or forecasts of one event a few hours apart. They
are grouped in 117 groups of predictions within 48 h (44 Impact, 27 Minor Impact, 46 Glancing Blow; a group takes the
strongest type of its predictions). Groups whose ±24 h window is mostly data gap or SEP-contaminated and without a
detected FD are left out (4 for M1), hence "of 113" groups of all types and "of 44" (or 43) Impact groups in the
figures. The per-prediction numbers often quoted (e.g. Impact 16 / 77 for M1) count single predictions instead:
77 = 79 Impact predictions minus 2 undeterminable.

## Main result: does NASA predict the arrival too early or too late?
For every NASA Impact prediction matched within ±24 h, we computed the lag between the onset of the Forbush decrease
seen by RADEM and the arrival time predicted by NASA. A positive lag means the decrease started after the predicted
arrival (NASA early); a negative lag means it started before (NASA late).

The median lag is between +2 and +4 h for all three detectors (B1, B2, M1). With the onsets marked by hand by the
annotators, which do not depend on how each detector estimates the onset, it is +7 h for the Impact groups (+3.5 h
for all types). Each median is
based on only 9–14 matched events, so its 95 % confidence interval is wide (roughly ±10 h) and always includes zero. We
therefore see **no systematic tendency of NASA to predict the arrival too early or too late**: any such bias would be
smaller than about 10 h. Individual predictions are typically off by 8–10 h in either direction (mean absolute lag).

We use the median rather than the mean because it is less sensitive to single large lags and to the few matches that
are coincidences. One limitation: only lags within ±24 h are counted, so a few events that start 1–1.5 days before the
predicted arrival are not included. See `figures/summary/median_lag_Impact.png`.

## Tables
- `detectors_summary.csv` — one row per detector: candidates, recall / precision / onset error on the gold set, Impact
  groups matched (and expected by chance), median NASA lag with 95 % interval, recall on synthetic FDs by depth.
- `nasa_impact_matches.csv` — Impact groups matched by at least one detector: onset and lag (onset − predicted
  arrival, hours) per detector and for the gold set.

## Figures: NASA lags
{LAG_CAPTIONS}
## Figures: FDs in detail (fd_details/fd_YYYYMMDD.png)
{fd_caps}"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"-> {out}: {n_fig} figures, 2 tables, README.md")


if __name__ == "__main__":
    main()
