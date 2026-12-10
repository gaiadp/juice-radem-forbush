"""Step 27: good matches and lag histograms of the NASA groups of predictions, per detector (PLAN phase 3,
"good matches + lag histogram for the tutors"; NOTES §6.4).

Usage (from the repo root, after scripts/05_nasa_comparison.py on each catalogue):
    python scripts/27_nasa_lag_distribution.py [--names B1_gcr B2_gcr M1_m1_v4_far1] [--tol 24]
Input : results/tables/candidates_<name>.csv and nasa_vs_<name>_{tol<T>h,groups_tol<T>h}.csv (script 05)
Output: results/figures/nasa_lags/ (all the figures, one folder):
            lags_<name>_all.png, lags_<name>_Impact.png, lags_<name>_MinorImpact_GlancingBlow.png
                lag = FD onset - NASA predicted arrival of the groups matched within ±T (one lag per group)
            misses_<name>_Impact.png   nearest FD onset of the Impact groups without a match
            median_lag_Impact.png      median lag of the matched Impact groups per catalogue, 95 % interval
        The gold set (onsets marked by the annotators, all levels; --gold) is added as a reference catalogue:
        its onsets carry no detector onset bias (B1 late, B2 early, see gold_onset_lag_median_h of script 21).
        results/tables/nasa_good_matches_Impact_tol<T>h.csv  Impact groups x detectors: onset, arrival, lag
        results/tables/nasa_lags_tol<T>h_stats.csv           per detector and set: counts, chance, median lag with
                                                             its bootstrap interval and sign test, MAE, spread

Does NASA predict the arrival too early or too late? Read the **median** lag, not the mean: with 9-16 matched
groups a single lag of ±20 h moves the mean by ~1.5 h, and a few of the matches are chance coincidences spread
over the whole ±24 h window (outliers by construction). Median > 0 = the FD starts after the predicted arrival
(NASA early). Its bootstrap interval and the sign test (how many lags are positive) say whether the shift is
distinguishable from 0 at all.

One lag per group of predictions (groups of 48 h, as script 05): bursts of forecasts of one event (often several
CMEs with the very same predicted arrival) count once. Lag of a matched group = onset of the nearest FD minus the
prediction of the group closest to it (`evaluation.group_lags`); group type = strongest type of the group.
Undeterminable groups (script 05: no FD and > 50 % of the window without data / SEP) are left out.
Chance level: the prediction list shifted by ±7–60 d (config evaluation.nasa, as script 05), same rules.
The detector never sees NASA: this script only reads the catalogues and the output of script 05.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.config import REPO_ROOT  # noqa: E402
from radem_fd.evaluation import (candidates_near, group_lags, group_table, median_ci,  # noqa: E402
                                 prediction_status, shift_circular, sign_test_p)
from radem_fd.plotting import plot_lag_histogram, plot_median_lags, plot_miss_histogram  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

SETS = {"all": ["Impact", "Minor Impact", "Glancing Blow"], "Impact": ["Impact"],
        "MinorImpact_GlancingBlow": ["Minor Impact", "Glancing Blow"]}
TITLES = {"all": "All NASA groups", "Impact": "Impact groups",
          "MinorImpact_GlancingBlow": "Minor Impact + Glancing Blow groups"}
MISS_EDGES = np.arange(-168, 169, 12)          # ±7 days, overflow in the outer bins


def detector_label(name: str) -> str:
    """Name of a catalogue in the figure titles (B1_gcr -> B1, Gold -> the gold set)."""
    return {"B1": "B1", "B2": "B2", "M1": "M1", "Gold": "the gold set"}.get(name.split("_")[0], name)


def load_catalogue(name, tables, tol, gold_file):
    """Onsets of a catalogue and the per-prediction table of script 05 (any catalogue's: the predictions, groups
    and bad_frac do not depend on it). name "Gold": onsets of the gold set (all levels)."""
    if name == "Gold":
        onsets = pd.to_datetime(pd.read_csv(gold_file)["onset"], utc=True)
        f = sorted(tables.glob(f"nasa_vs_*_tol{tol}h.csv"))
        f = [x for x in f if "groups" not in x.name][0]
    else:
        onsets = pd.read_csv(tables / f"candidates_{name}.csv", parse_dates=["onset"])["onset"]
        f = tables / f"nasa_vs_{name}_tol{tol}h.csv"
    pp = pd.read_csv(f, parse_dates=["predicted_impact_time"])
    return onsets, pp


def impact_misses(gl: pd.DataFrame) -> pd.Series:
    """Lag of the nearest FD onset (hours, NaN dropped) for the Impact groups without a matched FD."""
    return gl.loc[(gl["impact_type"] == "Impact") & ~gl["matched"], "lag_h"].dropna()


def miss_histogram(miss: pd.Series) -> np.ndarray:
    """Counts of `impact_misses` on MISS_EDGES; lags beyond the edges go in the outer bins."""
    x = np.clip(miss, MISS_EDGES[0] + 1e-6, MISS_EDGES[-1] - 1e-6)
    return np.histogram(x, MISS_EDGES)[0]


def analyse(name, onsets, pp, tables, tol, max_bad, offsets, start, end, edges):
    """Lags of one catalogue and their chance level (shifted prediction lists)."""
    st = prediction_status(candidates_near(onsets, pp["predicted_impact_time"], tol)[0], pp["bad_frac"], max_bad)
    gt = group_table(pp.assign(status=st))
    f05 = tables / f"nasa_vs_{name}_groups_tol{tol}h.csv"
    if f05.exists():                                      # same group statuses as script 05
        same = (pd.read_csv(f05)["status"].to_numpy() == gt["status"].to_numpy()).all()
        print(f"{name}: {len(onsets)} onsets, {len(gt)} groups, statuses = script 05: {same}")
    gl = group_lags(pp["predicted_impact_time"], pp["impact_type"], pp["group"], onsets, tol)
    gl = gl.merge(gt[["group", "first_prediction", "last_prediction", "n_predictions", "status"]], on="group")
    gl = gl[gl["status"] != "undeterminable"].reset_index(drop=True)
    usable = set(gl["group"])

    null = {k: [] for k in SETS}
    null_miss = []
    for off in offsets:
        ts = shift_circular(pp["predicted_impact_time"], off, start, end)
        g0 = group_lags(ts, pp["impact_type"], pp["group"], onsets, tol)
        g0 = g0[g0["group"].isin(usable)]
        for k, types in SETS.items():
            m = g0["impact_type"].isin(types) & g0["matched"]
            null[k].append(np.histogram(g0.loc[m, "lag_h"], edges)[0])
        miss = impact_misses(g0)
        null_miss.append(miss_histogram(miss) / max(len(miss), 1))
    return gl, {k: np.array(v) for k, v in null.items()}, np.array(null_miss)


def stats_rows(name, gl, null, null_miss, tol):
    """Lag statistics of one catalogue (outputs of `analyse`): per set of impact types, matched groups vs chance,
    median lag with its 95 % CI and sign test, MAE vs the chance MAE tol / 2 of a uniform lag; then the nearest
    onsets of the missed Impact groups (within 48 h vs chance)."""
    rows = []
    for k, types in SETS.items():
        g = gl[gl["impact_type"].isin(types)]
        x = g.loc[g["matched"], "lag_h"].to_numpy()
        med, lo, hi = median_ci(x)
        rows.append({"catalogue": name, "set": k, "groups": len(g), "matched": len(x),
                     "matched_frac": len(x) / len(g) if len(g) else np.nan,
                     "chance_matched": null[k].sum(1).mean(),
                     "median_lag_h": med, "median_ci95_lo": lo, "median_ci95_hi": hi,
                     "sign_test_p": sign_test_p(x),
                     "mean_lag_h": x.mean() if len(x) else np.nan,
                     "mae_h": np.abs(x).mean() if len(x) else np.nan, "chance_mae_h": tol / 2,
                     "std_h": x.std(ddof=1) if len(x) > 1 else np.nan,
                     "within_6h": int((np.abs(x) <= 6).sum()), "fd_after_prediction": int((x > 0).sum())})
    miss = impact_misses(gl).abs()
    in48 = (MISS_EDGES[:-1] >= -48) & (MISS_EDGES[1:] <= 48)
    rows.append({"catalogue": name, "set": "Impact_misses", "groups": len(miss),
                 "median_lag_h": miss.median(), "within_48h": int((miss <= 48).sum()),
                 "chance_within_48h": float(null_miss[:, in48].sum(1).mean() * len(miss))})
    return rows


def good_matches_table(res: dict) -> pd.DataFrame:
    """Impact groups x catalogues: NASA arrival, matched onset and lag, or the lag of the nearest onset when
    there is no match; n_detectors = detectors (not the gold set) that match the group."""
    wide = None
    for n, (gl, _, _) in res.items():
        g = gl[gl["impact_type"] == "Impact"].copy()
        d = "Gold" if n == "Gold" else detector_label(n)
        g[f"{d}_onset"] = g["fd_onset"].where(g["matched"])
        g[f"{d}_lag_h"] = g["lag_h"].where(g["matched"]).round(1)
        g[f"{d}_nearest_miss_h"] = g["lag_h"].where(~g["matched"]).round(1)
        g = g.rename(columns={"ref_time": f"{d}_nasa_arrival"})
        cols = ["group", "first_prediction", "last_prediction", "n_predictions",
                f"{d}_nasa_arrival", f"{d}_onset", f"{d}_lag_h", f"{d}_nearest_miss_h"]
        g = g[cols]
        wide = g if wide is None else wide.merge(g, on=["group", "first_prediction", "last_prediction",
                                                        "n_predictions"], how="outer")
    lag_cols = [c for c in wide.columns if c.endswith("_lag_h") and not c.startswith("Gold")]
    wide["n_detectors"] = wide[lag_cols].notna().sum(1)
    return wide


def y_limits(res: dict, edges: np.ndarray) -> tuple[float, float]:
    """Common y limits of the lag and of the miss histograms (same scale across detectors and sets, so the
    figures can be compared side by side), with 45 % headroom for the text box."""
    ymax = max(max(np.histogram(gl.loc[gl["matched"] & gl["impact_type"].isin(t), "lag_h"], edges)[0].max(),
                   nl[k].mean(0).max())
               for gl, nl, _ in res.values() for k, t in SETS.items()) * 1.45
    ymax_m = 0
    for gl, _, nm in res.values():
        miss = impact_misses(gl)
        ymax_m = max(ymax_m, miss_histogram(miss).max(), (nm.mean(0) * len(miss)).max())
    return ymax, ymax_m * 1.45


def lag_figures(res: dict, stats: pd.DataFrame, edges, tol: int, out_dir: Path):
    """Per catalogue: lag histogram of the matched groups for every set of impact types (lags_<name>_<set>.png)
    and, except for the gold set, where the nearest onsets of the missed Impact groups fall
    (misses_<name>_Impact.png)."""
    ymax, ymax_m = y_limits(res, edges)
    for n, (gl, nl, nm) in res.items():
        d = detector_label(n)
        for k, types in SETS.items():
            g = gl[gl["impact_type"].isin(types)]
            m = g[g["matched"]]
            st = stats[(stats.catalogue == n) & (stats.set == k)].iloc[0]
            note = (f"{len(m)} of {len(g)} groups matched (chance {st.chance_matched:.0f})\n"
                    f"median {st.median_lag_h:+.1f} h "
                    f"[{st.median_ci95_lo:+.0f}, {st.median_ci95_hi:+.0f}]\n"
                    f"sign test p = {st.sign_test_p:.2f}\nMAE {st.mae_h:.1f} h (chance {tol / 2:.0f} h)")
            fig = plot_lag_histogram({ty: m.loc[m["impact_type"] == ty, "lag_h"] for ty in types}, edges,
                                     chance=nl[k].mean(0),
                                     title=f"{TITLES[k]} matched by {d} within ±{tol} h", note=note, ymax=ymax)
            save_figure(fig, out_dir / f"lags_{n}_{k}", dpi=170, exts=("png",))
        if n == "Gold":
            continue
        miss = impact_misses(gl)
        st = stats[(stats.catalogue == n) & (stats.set == "Impact_misses")].iloc[0]
        fig = plot_miss_histogram(miss, MISS_EDGES, tol, chance=nm.mean(0) * len(miss),
                                  title=f"Impact groups missed by {d}: where is the nearest FD onset?",
                                  note=f"within ±48 h: {int(st.within_48h)} of {len(miss)}\n"
                                       f"(chance {st.chance_within_48h:.1f})", ymax=ymax_m)
        save_figure(fig, out_dir / f"misses_{n}_Impact", dpi=170, exts=("png",))


def median_lag_figure(stats: pd.DataFrame, names: list, tables: Path, tol: int, out_dir: Path):
    """Summary: median lag of the matched Impact groups per catalogue, with the onset bias of each catalogue vs
    the gold set (from scripts/21, if its table exists)."""
    imp = stats[stats["set"] == "Impact"].set_index("catalogue").loc[names]
    fsum = tables / "summary_comparison.csv"
    bias = (pd.read_csv(fsum).set_index("detector")["gold_onset_lag_median_h"] if fsum.exists() else pd.Series())
    fig = plot_median_lags([f"{detector_label(n).replace('the ', '')}  (n = {int(imp.loc[n, 'matched'])})" for n in names],
                           imp["median_lag_h"], imp["median_ci95_lo"], imp["median_ci95_hi"],
                           [bias.get(n, np.nan) for n in names],
                           title=f"Impact groups: median lag FD onset − NASA predicted arrival (±{tol} h)")
    save_figure(fig, out_dir / "median_lag_Impact", dpi=170, exts=("png",))


def main():
    """Lags, good matches and misses of every catalogue against the NASA groups; tables and figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["B1_gcr", "B2_gcr", "M1_m1_v4_far1"],
                    help="catalogue names, as in candidates_<name>.csv (default: the catalogues of config "
                         "evaluation.fd_details.catalogues)")
    ap.add_argument("--tol", type=int, default=24)
    ap.add_argument("--gold", type=Path, default=REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv",
                    help="gold events (scripts/18_gold_set.py): reference onsets marked by the annotators")
    ap.add_argument("--bin", type=float, default=6, help="bin width of the lag histograms (hours)")
    args = ap.parse_args()

    cfg = load_config()
    ev, per = cfg["evaluation"]["nasa"], cfg["period"]
    tables = path(cfg, "tables_dir")
    out_dir = path(cfg, "figures_dir") / "nasa_lags"
    out_dir.mkdir(parents=True, exist_ok=True)
    tol = args.tol
    edges = np.arange(-tol, tol + 1e-9, args.bin)
    start, end = pd.Timestamp(per["start"], tz="UTC"), pd.Timestamp(per["end"], tz="UTC")
    rng = np.random.default_rng(ev["seed"])
    d0, d1 = ev["null_shift_d"]
    offsets = rng.uniform(d0 * 24, d1 * 24, ev["null_shifts"]) * rng.choice([-1, 1], ev["null_shifts"])

    names = list(args.names) + (["Gold"] if args.gold.exists() else [])
    res = {}
    for n in names:
        onsets, pp = load_catalogue(n, tables, tol, args.gold)
        res[n] = analyse(n, onsets, pp, tables, tol, ev["max_bad_frac"], offsets, start, end, edges)

    # stats
    stats = pd.DataFrame([r for n, (gl, nl, nm) in res.items() for r in stats_rows(n, gl, nl, nm, tol)])
    stats.to_csv(tables / f"nasa_lags_tol{tol}h_stats.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 1):
        print(stats.to_string(index=False))

    # good matches: Impact groups x detectors
    wide = good_matches_table(res)
    wide.sort_values("first_prediction").to_csv(tables / f"nasa_good_matches_Impact_tol{tol}h.csv", index=False)
    print(f"Impact groups matched by at least one detector: {(wide.n_detectors > 0).sum()} of {len(wide)}")

    lag_figures(res, stats, edges, tol, out_dir)
    median_lag_figure(stats, names, tables, tol, out_dir)
    print("figures in", out_dir)


if __name__ == "__main__":
    main()
