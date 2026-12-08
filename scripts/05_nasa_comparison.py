"""Step 5: compare an FD catalogue with the NASA predictions of the analysis period (config `period`,
NOTES §6.4).

Usage (from the repo root):
    python scripts/05_nasa_comparison.py [--candidates results/tables/candidates_B1_gcr.csv]
Input : an FD catalogue with a column `onset` (any detector: B1 from scripts/02_baseline_detection.py,
        later B0, B2, M1; optional columns channel, depth, onset_in_sep_tail),
        data/interim/radem_psa_hourly.parquet (which hours can be judged), the NASA lists in data/raw/nasa/
Output (results/tables/, <name> = candidate file name without "candidates_", e.g. B1_gcr):
    nasa_vs_<name>_tol<T>h.csv         one row per prediction: group, status, candidates in the window,
                                       nearest onset and lag, bad_frac of the window
    nasa_vs_<name>_groups_tol<T>h.csv  one row per group of predictions
    nasa_vs_<name>_summary.csv         per tolerance, level and impact type: counts per status, confirmed
                                       fraction, the same fraction under the two null models, ratio, p-value
    nasa_vs_<name>_pairs.csv           all candidate-prediction pairs within +-72 h (lag distribution)

The detector never sees NASA: this script only reads its output.

Levels:
- prediction: confirmed if at least one FD onset is within +-T (many-to-one: one FD can confirm all the
  predictions of a burst); otherwise undeterminable if more than half of the window is a gap, has no
  baseline or is SEP-contaminated (`sep_gcr`); otherwise not_observed;
- group: predictions within 48 h of the first one of a group count once (config evaluation.nasa);
- fd: share of the FD candidates with at least one prediction within +-T.
Confirmed fraction = confirmed / (confirmed + not_observed). Null models, with the same rules:
- uniform: random times over the period instead of the predictions;
- shift: the whole prediction list shifted by +-7 to 60 days, wrapped around inside the period. It keeps
  the bursts and the mix of impact types (predictions and FDs both cluster in active periods).
  p_shift = share of the shifts with a fraction >= the observed one.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.evaluation import (IMPACT_RANK, candidate_prediction_pairs, candidates_near,  # noqa: E402
                                 confirmed_fraction, group_table, nasa_comparison, prediction_status,
                                 shift_circular, window_bad_fraction)
from radem_fd.io import load_nasa_predictions  # noqa: E402


def statuses(onsets, times, tol, bad, max_bad):
    """Status (confirmed / not_observed / undeterminable) of every time in `times` against the FD onsets."""
    n, _, _ = candidates_near(onsets, times, tol)
    return prediction_status(n, window_bad_fraction(bad, times, tol), max_bad)


def fractions(status, types, groups, group_types, type_list):
    """Confirmed fraction per impact type, at prediction and at group level."""
    s = pd.Series(status)
    conf = s.eq("confirmed").groupby(groups).any().to_numpy()
    usable = s.eq("not_observed").groupby(groups).any().to_numpy()
    gstatus = np.where(conf, "confirmed", np.where(usable, "not_observed", "undeterminable"))
    out = {}
    for ty in type_list:
        m = np.ones(len(s), bool) if ty == "all" else (types == ty)
        gm = np.ones(len(gstatus), bool) if ty == "all" else (group_types == ty)
        out[("prediction", ty)] = confirmed_fraction(s[m])
        out[("group", ty)] = confirmed_fraction(gstatus[gm])
    return out


def load_candidates(arg: str | None, tables: Path):
    """FD catalogue to compare (default candidates_B1_gcr.csv).

    Returns:
        src: catalogue file; name: its name without "candidates_" (used in the output file names);
        cand: the catalogue with `onset` as UTC times; channel: its detection channel (column `channel`, else gcr).
    """
    src = Path(arg) if arg else tables / "candidates_B1_gcr.csv"
    if not src.exists():
        raise SystemExit(f"{src} not found: run scripts/02_baseline_detection.py --channel gcr first")
    name = src.stem.removeprefix("candidates_")
    cand = pd.read_csv(src)
    cand["onset"] = pd.to_datetime(cand["onset"], utc=True)
    channel = str(cand["channel"].iloc[0]) if "channel" in cand and len(cand) else "gcr"
    return src, name, cand, channel


def unjudgeable_hours(cfg: dict, channel: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """True for the hours that cannot be judged: no data or no baseline (x_rel NaN), or SEP contamination of the
    GCR channel (sep_gcr; not sep_flag, which covers whole FD days, NOTES §2.5). Hourly grid from 3 days before
    the period to 3 days after it; hours outside the hourly table count as bad."""
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    bad = h[f"{channel}_xrel"].isna() | h["sep_gcr"].astype(bool)
    grid = pd.date_range(start - pd.Timedelta("3D"), end + pd.Timedelta("3D"), freq="1h", inclusive="left")
    return bad.reindex(grid, fill_value=True)


def null_draws(ev: dict, bad: pd.Series, start: pd.Timestamp, end: pd.Timestamp):
    """Random draws of the two null models (seeded by config evaluation.nasa.seed, same for every catalogue).

    Returns:
        uni: uniform random times over the period; uni_ok: those on hours that can be judged;
        offsets: shifts of the whole prediction list (hours, +-null_shift_d days).
    """
    rng = np.random.default_rng(ev["seed"])
    span_s = int((end - start).total_seconds())
    uni = pd.to_datetime(start.value // 10**9 + rng.integers(0, span_s, ev["null_times"]), unit="s", utc=True)
    uni_ok = uni[~bad.reindex(uni.floor("h")).to_numpy(dtype=bool)]
    d0, d1 = ev["null_shift_d"]
    offsets = rng.uniform(d0 * 24, d1 * 24, ev["null_shifts"]) * rng.choice([-1, 1], ev["null_shifts"])
    return uni, uni_ok, offsets


def summary_row(tol, level, ty, status, frac, null_shift, null_uniform) -> dict:
    """One row of the summary table: counts per status, confirmed fraction and the two null models.

    p_shift = (1 + shifts with a fraction >= the observed one) / (1 + shifts): the +1 keeps the p-value above 0
    with a finite number of shifts. NaN fractions of the shifted lists (nothing judgeable) are left out.
    """
    st = pd.Series(status)
    null_shift = np.asarray(null_shift, dtype=float)
    ok = ~np.isnan(null_shift)
    mean = float(null_shift[ok].mean()) if ok.any() else np.nan
    return {"tol_h": tol, "level": level, "impact_type": ty, "n": len(st),
            "confirmed": int((st == "confirmed").sum()),
            "not_observed": int((st == "not_observed").sum()),
            "undeterminable": int((st == "undeterminable").sum()),
            "confirmed_frac": frac, "null_uniform": null_uniform, "null_shift_mean": mean,
            "null_shift_p95": float(np.quantile(null_shift[ok], 0.95)) if ok.any() else np.nan,
            "ratio_shift": frac / mean if mean else np.nan,
            "p_shift": float((1 + (null_shift[ok] >= frac - 1e-12).sum()) / (1 + ok.sum()))
            if ok.any() else np.nan}


def compare_at_tolerance(cand, nasa, tol, bad, ev, type_list, nulls, span, tables: Path, name: str) -> list:
    """Comparison at one tolerance: writes the per-prediction and per-group tables and returns the summary rows
    (levels prediction and group per impact type, then fd).

    Args:
        cand: FD catalogue; nasa: predictions of the period, sorted by time.
        tol: tolerance (hours); bad: `unjudgeable_hours`; ev: config evaluation.nasa.
        type_list: "all" + the impact types, strongest first.
        nulls: (uni, uni_ok, offsets) of `null_draws`; span: (start, end) of the period, inside which the
            shifted prediction lists are wrapped around.
        tables, name: output folder and catalogue name (nasa_vs_<name>_*.csv).
    Returns:
        List of `summary_row` dicts.
    """
    uni, uni_ok, offsets = nulls
    pp = nasa_comparison(cand, nasa, tol, bad, ev["max_bad_frac"], ev["group_span_h"], ev["group_rule"])
    gt = group_table(pp)
    pp.to_csv(tables / f"nasa_vs_{name}_tol{tol}h.csv", index=False)
    gt.to_csv(tables / f"nasa_vs_{name}_groups_tol{tol}h.csv", index=False)
    types = nasa["impact_type"].to_numpy()
    groups = pp["group"].to_numpy()
    group_types = gt["impact_type"].to_numpy()

    # null models: uniform random times, and the prediction list shifted in time
    null_u = confirmed_fraction(statuses(cand.onset, uni, tol, bad, ev["max_bad_frac"]))
    n_fd_u, _, _ = candidates_near(nasa.predicted_impact_time, uni_ok, tol)
    null_fd_u = float((n_fd_u > 0).mean())
    shifted, shifted_fd = [], []
    for off in offsets:
        ts = shift_circular(nasa.predicted_impact_time, off, *span)
        shifted.append(fractions(statuses(cand.onset, ts, tol, bad, ev["max_bad_frac"]),
                                 types, groups, group_types, type_list))
        n_fd, _, _ = candidates_near(ts, cand.onset, tol)
        shifted_fd.append(float((n_fd > 0).mean()) if len(cand) else np.nan)
    shifted = pd.DataFrame(shifted)

    rows = []
    for ty in type_list:
        m = np.ones(len(pp), bool) if ty == "all" else (pp["impact_type"] == ty).to_numpy()
        rows.append(summary_row(tol, "prediction", ty, pp.loc[m, "status"],
                                confirmed_fraction(pp.loc[m, "status"]), shifted[("prediction", ty)], null_u))
        gm = np.ones(len(gt), bool) if ty == "all" else (gt["impact_type"] == ty).to_numpy()
        rows.append(summary_row(tol, "group", ty, gt.loc[gm, "status"],
                                confirmed_fraction(gt.loc[gm, "status"]), shifted[("group", ty)], null_u))
    n_fd, _, _ = candidates_near(nasa.predicted_impact_time, cand.onset, tol)
    fd_status = np.where(n_fd > 0, "confirmed", "not_observed")           # = with / without a prediction
    rows.append(summary_row(tol, "fd", "all", fd_status, confirmed_fraction(fd_status), shifted_fd, null_fd_u))
    return rows


def main():
    """Match one FD catalogue with the NASA predictions at every tolerance and write the tables."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=None,
                    help="FD catalogue with an `onset` column (default results/tables/candidates_B1_gcr.csv)")
    args = ap.parse_args()

    cfg = load_config()
    ev = cfg["evaluation"]["nasa"]
    tables = path(cfg, "tables_dir")
    src, name, cand, channel = load_candidates(args.candidates, tables)
    per = cfg["period"]
    start = pd.Timestamp(per["start"], tz="UTC")
    end = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")
    bad = unjudgeable_hours(cfg, channel, start, end)

    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa.predicted_impact_time >= start) & (nasa.predicted_impact_time < end)]
    nasa = nasa.sort_values("predicted_impact_time").reset_index(drop=True)
    type_list = ["all"] + sorted(nasa["impact_type"].unique(), key=lambda x: IMPACT_RANK.get(x, 99))
    print(f"{len(cand)} FD candidates in {src.name} (channel {channel}); {len(nasa)} NASA predictions "
          f"in {per['start']} -> {per['end']} ({nasa.predicted_impact_time.nunique()} distinct times)")

    nulls = null_draws(ev, bad, start, end)
    rows = []
    for tol in ev["tolerances_h"]:
        rows += compare_at_tolerance(cand, nasa, tol, bad, ev, type_list, nulls, (start, end), tables, name)
    summary = pd.DataFrame(rows)
    summary.to_csv(tables / f"nasa_vs_{name}_summary.csv", index=False)
    pairs = candidate_prediction_pairs(cand, nasa, ev["lag_window_h"])
    pairs.to_csv(tables / f"nasa_vs_{name}_pairs.csv", index=False)

    show = summary[(summary.level == "fd") | (summary.impact_type != "all") | (summary.level == "group")]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show[["tol_h", "level", "impact_type", "n", "confirmed", "not_observed", "undeterminable",
                    "confirmed_frac", "null_uniform", "null_shift_mean", "ratio_shift", "p_shift"]]
              .round(3).to_string(index=False))
    print("level fd: confirmed = candidates with a prediction within the tolerance; null_uniform = share of "
          "the usable hours with a prediction within the tolerance")
    print(f"Tables in {tables}: nasa_vs_{name}_tol*h.csv, _groups_tol*h.csv, _summary.csv, _pairs.csv")


if __name__ == "__main__":
    main()
