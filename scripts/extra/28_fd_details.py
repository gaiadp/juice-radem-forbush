"""Step 28: FDs in detail (PLAN phase 3 "2-3 relevant FDs in detail", NOTES §6.4).

Usage (from the repo root, after scripts 05 (any catalogue), 18 and the catalogues of config
evaluation.fd_details.catalogues):
    python scripts/extra/28_fd_details.py [--events "2025-01-05 23:00" ...]   # chosen gold-set events (default)
    python scripts/extra/28_fd_details.py --catalogue M1                       # every M1 FD with a NASA forecast
Input : data/interim/radem_psa_hourly.parquet, results/label_quiz/gold/gold_events.csv (annotator onsets),
        results/tables/nasa_vs_*_tol24h.csv (the NASA predictions and their groups, as script 05), the catalogues
Output: default: results/figures/fd_details/fd_<YYYYMMDD>.png, results/tables/fd_details.csv;
        --catalogue X: results/figures/fd_details_X/{in_gold_set,not_in_gold_set}/fd_<YYYYMMDD>.png,
        results/tables/fd_details_X.csv

Two kinds of events:
- default: the gold-set onsets of config evaluation.fd_details.events (reference onset = annotators);
- --catalogue X (a key of evaluation.fd_details.catalogues): every onset of that catalogue with at least one NASA
  prediction, of any type, within ±24 h (reference onset = detector X; the gold-set onset, if any within
  ±gold.match_tol_h, is drawn as one more line).
For each event: shape from the hourly gcr table (`evaluation.fd_profile`: depth below the pre-event level, main phase,
half recovery, SEP peaks), the NASA group of predictions matched within ±24 h (strongest type, the prediction of that
type closest to the onset, lag = onset - predicted arrival), and the other onsets within ±gold.match_tol_h.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import IMPACT_RANK, fd_profile  # noqa: E402
from radem_fd.plotting import plot_fd_detail  # noqa: E402

TOL_H = 24      # NASA match tolerance (main tolerance of script 05, NOTES §6.4)


def nearest(onsets: pd.Series, t: pd.Timestamp, tol_h: float):
    """Onset of a catalogue closest to t if within tol_h hours, else None."""
    d = (onsets - t).abs()
    return onsets.loc[d.idxmin()] if len(d) and d.min() <= pd.Timedelta(hours=tol_h) else None


def matched_group(pp: pd.DataFrame, t0: pd.Timestamp, tol_h: float):
    """Predictions of the groups with at least one prediction within ±tol_h of t0, and the reference one: strongest
    type among the predictions within ±tol_h (not the whole group, which spans up to 48 h), then closest to t0."""
    lag = (t0 - pp["predicted_impact_time"]) / pd.Timedelta("1h")
    near = lag.abs() <= tol_h
    f = pp.assign(matched=pp["group"].isin(pp.loc[near, "group"].unique()), lag_h=lag)
    g = f[near]
    if not len(g):
        return f, None
    g = g[g["impact_type"].map(IMPACT_RANK) == g["impact_type"].map(IMPACT_RANK).min()]
    return f, g.loc[g["lag_h"].abs().idxmin()]


def load_inputs(cfg: dict) -> dict:
    """Hourly table, gold events, NASA predictions with their groups (any script-05 table: they do not depend on
    the catalogue) and the onsets of the catalogues of config evaluation.fd_details."""
    tables = path(cfg, "tables_dir")
    gold = pd.read_csv(REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    f05 = [f for f in sorted(tables.glob(f"nasa_vs_*_tol{TOL_H}h.csv")) if "groups" not in f.name][0]
    pp = pd.read_csv(f05, parse_dates=["predicted_impact_time"])
    if "unformated_link" in pp:                  # the 2025 list has the DONKI link in another column
        pp["link"] = pp["link"].fillna(pp["unformated_link"])
    cats = {d: pd.to_datetime(pd.read_csv(REPO_ROOT / f)["onset"], utc=True)
            for d, f in cfg["evaluation"]["fd_details"]["catalogues"].items()}
    return {"h": pd.read_parquet(path(cfg, "psa_hourly")), "gold": gold, "pp": pp, "cats": cats}


def select_events(inp: dict, catalogue: str | None, events: list) -> list:
    """Reference onsets: the given gold-set onsets, or every onset of `catalogue` with a NASA prediction within
    ±TOL_H."""
    if catalogue is None:
        return [pd.Timestamp(e, tz="UTC") for e in events]
    t = inp["pp"]["predicted_impact_time"]
    return [o for o in inp["cats"][catalogue] if ((t - o).abs() <= pd.Timedelta(hours=TOL_H)).any()]


def other_onsets(inp: dict, t0: pd.Timestamp, catalogue: str | None, tol_h: float) -> dict:
    """Onsets of the other catalogues (and of the gold set, when the reference is a detector) within tol_h."""
    out = {d: nearest(c, t0, tol_h) for d, c in inp["cats"].items() if d != catalogue}
    if catalogue is not None:
        out["Gold"] = nearest(inp["gold"]["onset"], t0, tol_h)
    return out


def event_row(inp: dict, t0, prof: dict, ref, n_group: int, others: dict, tol_h: float) -> dict:
    """One row of the output table: gold-set information (nearest gold event within tol_h), FD shape, NASA reference
    prediction and the lags of the other onsets."""
    g = inp["gold"]
    gi = (g["onset"] - t0).abs().idxmin()
    has_gold = abs(g.loc[gi, "onset"] - t0) <= pd.Timedelta(hours=tol_h)
    row = {"onset": t0, "gold_level": g.loc[gi, "level"] if has_gold else "not in gold set",
           "gold_annotators_marked": f"{g.loc[gi, 'n_marked']}/{g.loc[gi, 'n_eligible']}" if has_gold else "",
           **{f"gold_{k}": g.loc[gi, k] if has_gold else np.nan
              for k in ("onset_spread_h", "two_step_frac", "sep_before_frac")},
           "measurable": prof["measurable"], "depth_pct": 100 * prof["depth"], "t_min": prof["t_min"], "main_phase_h": prof["main_phase_h"],
           "recovery_half_h": prof["recovery_half_h"], "recovery_masked_frac": prof["recovery_masked_frac"],
           "pre_level_pct": 100 * prof["pre_level"], "ch1_peak_x": prof.get("ch1_peak"),
           "hi2_peak_x": prof.get("hi2_peak"), "sep_flag_h_before": prof["sep_flag_h_before"],
           "nasa_predictions_in_group": n_group}
    for k in ("impact_type", "predicted_impact_time", "lag_h", "activity_id", "link"):
        row[f"nasa_{k}"] = ref[k] if ref is not None else None
    row.update({f"{d}_onset_lag_h": (t - t0) / pd.Timedelta("1h") if t is not None else np.nan
                for d, t in others.items()})
    return row


def plot_event(inp: dict, t0, prof: dict, fore, ref, others: dict, catalogue: str | None, fc: dict, out: Path,
               gold_level: str):
    """Detail figure of one event (plotting.plot_fd_detail), saved as fd_<YYYYMMDD>.png in `out`; with a catalogue,
    in out/in_gold_set/ or out/not_in_gold_set/ (gold-set events are confirmed by the annotators, the others are
    to be checked: false alarms or events missed by the quiz)."""
    nasa = (f"NASA {ref['impact_type']} forecast {ref['predicted_impact_time']:%d/%m %H:%M} UTC "
            f"(onset {ref['lag_h']:+.0f} h)" if ref is not None else "no NASA forecast within ±24 h")
    who = "" if catalogue is None else f"{catalogue} "
    depth = f"depth {100 * prof['depth']:+.1f} %" if prof["measurable"] else "depth not measured (data gap)"
    gold = f"gold set: {gold_level}" if gold_level != "not in gold set" else "not in gold set"
    title = f"{who}FD of {t0:%d/%m/%Y}: {depth} ({gold}) — {nasa}"
    if catalogue is not None:
        out = out / ("not_in_gold_set" if gold_level == "not in gold set" else "in_gold_set")
        out.mkdir(parents=True, exist_ok=True)
    label = "onset (annotators, gold set)" if catalogue is None else f"{catalogue} onset (this event)"
    fig = plot_fd_detail(inp["h"], t0, prof, fore, others, before_d=fc["before_d"], after_d=fc["after_d"],
                         title=title, onset_label=label)
    fig.savefig(out / f"fd_{t0:%Y%m%d}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    """Detail figure and profile row of every chosen FD."""
    cfg = load_config()
    fc = cfg["evaluation"]["fd_details"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", nargs="*", default=fc["events"], help="gold-set onsets, 'YYYY-MM-DD HH:MM' UTC")
    ap.add_argument("--catalogue", default=None, choices=list(fc["catalogues"]),
                    help="show every FD of this catalogue with a NASA forecast within ±24 h instead")
    args = ap.parse_args()
    suffix = "" if args.catalogue is None else f"_{args.catalogue}"
    out = path(cfg, "figures_dir") / f"fd_details{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    tol_other = cfg["gold"]["match_tol_h"]

    inp = load_inputs(cfg)
    rows = []
    for t0 in select_events(inp, args.catalogue, args.events):
        prof = fd_profile(inp["h"], t0)
        fore, ref = matched_group(inp["pp"], t0, TOL_H)
        others = other_onsets(inp, t0, args.catalogue, tol_other)
        rows.append(event_row(inp, t0, prof, ref, int(fore["matched"].sum()), others, tol_other))
        plot_event(inp, t0, prof, fore, ref, others, args.catalogue, fc, out, rows[-1]["gold_level"])
        depth = f"{100 * prof['depth']:+.1f} %" if prof["measurable"] else "not measured (data gap)"
        print(f"{t0:%Y-%m-%d %H:%M}: depth {depth}, {rows[-1]['gold_level']}, "
              f"NASA {rows[-1]['nasa_impact_type']} {rows[-1]['nasa_lag_h']:+.0f} h")
    table = path(cfg, "tables_dir") / f"fd_details{suffix}.csv"
    pd.DataFrame(rows).to_csv(table, index=False, float_format="%.2f")
    print(f"-> {out} ({len(rows)} figures), {table}")


if __name__ == "__main__":
    main()
