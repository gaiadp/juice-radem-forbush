"""Step 4: quick-look figures of the B1, B2 or M1 candidates (layout of the tutors' plots, NOTES §7).

Usage (from the repo root):
    python scripts/extra/04_plot_candidates.py [--detector B1|B2] [--channel gcr] [--before-d 5] [--after-d 10]
    python scripts/extra/04_plot_candidates.py --detector M1 --tag m1_v4_n18_as_B2_gcr
Input : results/tables/candidates_<detector>_<channel>.csv (B1: scripts/02_baseline_detection.py,
        B2: scripts/12_b2_catalogue.py) or results/tables/candidates_M1_<tag>.csv (scripts/20_m1_catalogue.py,
        with the score series null_scores.parquet of its `source` folder), data/interim/radem_psa_hourly.parquet,
        the NASA lists in data/raw/nasa/
Output: results/figures/candidates_<detector>_<channel>/ (M1: candidates_M1_<tag>/) NN_<YYYYMMDD_HH>.png, one
        per candidate, and
        index.csv (candidate, nearest NASA prediction, lag, file). Not versioned; the PNG files of a
        previous run in that folder are removed first, so the folder always matches the current table.

Each figure has three panels: (1) ch1 and hi2 relative to their typical level (SEP context); SEP flags,
data gaps and NASA predictions (±24 h band) are drawn on top of all panels.
B1 (plotting.plot_psa_event): (2) rate of the channel with 6 h rate and baseline, (3) x_rel and the B1
    curve with threshold, onset and minimum. The B1 parameters (threshold, smoothing, SEP mask) are
    read from the candidate table.
B2 (plotting.plot_b2_event): (2) rate with the phase-2 fit (FD model and background) and its depth,
    and the phase-1 depths of ch8 and of the electron part with their coherence (if in the table),
    (3) phase-1 score T (best template of the bank) with the threshold and the peak of the candidate;
    onset of the catalogue (solid) and the other estimate (dashed), phase-2 profile intervals (green
    bands, too narrow: NOTES §7 B2). The score is recomputed on the whole table with the settings stored
    in the candidate table (threshold, sep_mask, scan_phi).
M1 (plotting.plot_m1_event): (2) rate of gcr with 6 h rate and baseline, and the onsets of the B1 / B2 gcr
    catalogues nearby, (3) cross-fitted M1 score with the threshold of the catalogue and its peak. The title
    says whether the candidate is near a known event (`near_real` of the null data) and the lag to the nearest
    B1 / B2 candidate within --match-h; index.csv has the same columns.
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

from radem_fd.calibration import PHI, group_of  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.detection import fd_model_rate, matched_filter_bank  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402
from radem_fd.plotting import plot_b2_event, plot_m1_event, plot_psa_event  # noqa: E402

B2_TIMES = ["onset", "onset_p1", "onset_p2", "onset_lo68", "onset_hi68", "onset_lo95", "onset_hi95",
            "fit_start", "fit_end"]
B2_FIT_COLS = ["bg_rate", "bg_slope_d", "fit_start", "fit_end"]


def nearest_prediction(onset: pd.Timestamp, nasa: pd.DataFrame):
    """Nearest NASA prediction, onset − prediction in hours, and a line of text for the title."""
    if not len(nasa):
        return None, float("nan"), ""
    lag = (onset - nasa.predicted_impact_time) / pd.Timedelta("1h")
    near = nasa.loc[lag.abs().idxmin()]
    lag_h = float(lag.loc[near.name])
    txt = (f"nearest NASA prediction {near.predicted_impact_time:%d/%m %H:%M} ({near.impact_type}), "
           f"onset − prediction = {lag_h:+.0f} h")
    return near, lag_h, txt


def b1_figures(cand, h, nasa, args):
    """Quick-look figures of the B1 candidates (plotting.plot_psa_event).

    Args:
        cand: B1 catalogue; h: hourly table; nasa: NASA predictions of the period; args: command-line arguments.
    Yields:
        figure, onset, row of the index table, nearest prediction and its lag (hours), per candidate.
    """
    for i, c in enumerate(cand.itertuples(), start=1):
        onset = pd.Timestamp(c.onset)
        sep_mask = getattr(c, "sep_mask", "sep_gcr")
        sep_mask = None if sep_mask in (None, "none") or pd.isna(sep_mask) else sep_mask
        tail = bool(getattr(c, "onset_in_sep_tail", False))
        near, lag_h, near_txt = nearest_prediction(onset, nasa)
        title = (f"B1 candidate {i} on {args.channel}: onset {onset:%d/%m/%Y %H:%M} UTC, depth "
                 f"{100 * c.depth:+.1f}%" + ("  (onset in SEP tail: uncertain)" if tail else "")
                 + (f"\n{near_txt}" if near_txt else ""))
        fig = plot_psa_event(
            h, onset, channel=args.channel, before_d=args.before_d, after_d=args.after_d, onset=onset,
            t_min=pd.Timestamp(c.t_min), depth=c.depth, onset_in_sep_tail=tail, predictions=nasa,
            threshold=getattr(c, "threshold", -0.03), smooth_h=int(getattr(c, "smooth_h", 24)),
            sep_mask=sep_mask, title=title)
        row = {"n": i, "onset": onset, "t_min": c.t_min, "depth": c.depth, "onset_in_sep_tail": tail}
        yield fig, onset, row, near, lag_h


def b2_figures(cand, h, nasa, args):
    """Quick-look figures of the B2 candidates (plotting.plot_b2_event): phase-1 score recomputed on the whole series,
    phase-2 fit redrawn from the catalogue columns, both onset estimates and the profile-likelihood intervals.

    Args:
        cand: B2 catalogue (scripts/12_b2_catalogue.py); h, nasa, args: as in `b1_figures`.
    Yields:
        As `b1_figures`.
    """
    ch = args.channel
    missing = [k for k in B2_FIT_COLS if k not in cand]
    if missing:
        raise SystemExit(f"columns {missing} missing in the B2 table: rerun scripts/12_b2_catalogue.py "
                         f"--channel {ch}")
    sep_mask = cand["sep_mask"].iloc[0] if "sep_mask" in cand and len(cand) else "sep_gcr"
    phi = float(cand["scan_phi"].iloc[0]) if "scan_phi" in cand and len(cand) else PHI.get(ch, 1.0)
    mask = h[sep_mask].astype("boolean").fillna(False).astype(bool) if sep_mask in h else None
    score = matched_filter_bank(h[f"{ch}_counts"], h[f"n_valid_{group_of(ch)}"], mask=mask, phi=phi)["T"]
    for i, c in enumerate(cand.itertuples(), start=1):
        onset = pd.Timestamp(c.onset)
        fit_ok = bool(c.fit_ok)
        reliable = bool(c.reliable) if pd.notna(c.reliable) else False
        tail = bool(getattr(c, "onset_in_sep_tail", False))
        model = None
        if fit_ok and pd.notna(c.bg_rate):
            idx = pd.date_range(c.fit_start, c.fit_end, freq="1h", inclusive="left")
            model = fd_model_rate(idx, c.onset_p2, -c.depth, c.fall_h, c.tau_d, c.bg_rate, c.bg_slope_d)
        if c.onset_source == "p2":
            other, other_label = c.onset_p1, "phase-1 onset (peak of T)"
        else:
            other, other_label = (c.onset_p2 if fit_ok else None), "phase-2 onset (fit not reliable)"
        near, lag_h, near_txt = nearest_prediction(onset, nasa)
        note = None
        if pd.notna(getattr(c, "coherence_z", np.nan)):
            note = (f"phase 1, same template: ch8 {100 * c.p1_depth_ch8:+.1f} ± {100 * c.p1_depth_err_ch8:.1f}%, "
                    f"electrons {100 * c.p1_depth_electrons:+.1f} ± {100 * c.p1_depth_err_electrons:.1f}%, "
                    f"coherence z {c.coherence_z:+.1f}")
        src = "phase 2" if c.onset_source == "p2" else ("phase 1: fit not reliable" if fit_ok else
                                                         "phase 1: no fit")
        line2 = "; ".join(t for t in ("onset in an SEP tail (uncertain)" if tail else "", near_txt) if t)
        title = (f"B2 candidate {i} on {ch}: onset {onset:%d/%m/%Y %H:%M} UTC ({src}), depth "
                 f"{100 * c.depth:+.1f}%, T = {c.score:.1f}" + (f"\n{line2}" if line2 else ""))
        fig = plot_b2_event(
            h, onset, channel=ch, before_d=args.before_d, after_d=args.after_d, onset=onset,
            onset_other=other, onset_other_label=other_label, score=score, threshold=c.threshold,
            peak=(c.onset_p1, c.score), model=model, depth=-c.depth if fit_ok else None,
            depth_err=c.depth_err if fit_ok else None, fall_h=c.fall_h if fit_ok else None,
            tau_d=c.tau_d if fit_ok else None, note=note,
            interval68=(c.onset_lo68, c.onset_hi68) if fit_ok else None,
            interval95=(c.onset_lo95, c.onset_hi95) if fit_ok else None,
            onset_in_sep_tail=tail, predictions=nasa, title=title)
        row = {"n": i, "onset": onset, "onset_source": c.onset_source, "depth": c.depth, "score": c.score,
               "reliable": reliable, "onset_in_sep_tail": tail}
        yield fig, onset, row, near, lag_h


def nearest_lag(onset: pd.Timestamp, onsets: pd.Series, max_h: float) -> float:
    """onset − nearest onset of another catalogue in hours, NaN if none within max_h."""
    if not len(onsets):
        return float("nan")
    lag = (onset - onsets) / pd.Timedelta("1h")
    best = float(lag.loc[lag.abs().idxmin()])
    return best if abs(best) <= max_h else float("nan")


def m1_figures(cand, h, nasa, args, tables: Path):
    """Quick-look figures of the M1 candidates (plotting.plot_m1_event), with the cross-fitted score series of the M1
    run of the catalogue and the nearest B1 / B2 onsets.

    Args:
        cand: M1 catalogue (scripts/20_m1_catalogue.py); h, nasa, args: as in `b1_figures`.
        tables: folder of the B1 / B2 catalogues.
    Yields:
        As `b1_figures`.
    """
    if not len(cand):
        return
    src = REPO_ROOT / str(cand["source"].iloc[0])
    f = src / "null_scores.parquet"
    if not f.exists():
        raise SystemExit(f"{f} not found: run scripts/16_train_m1.py for this M1 version first")
    s = pd.read_parquet(f, columns=["time", "score"])
    score = s.set_index(pd.to_datetime(s["time"], utc=True))["score"].astype(float).sort_index()
    others = {}
    for det in ("B1", "B2"):
        p = tables / f"candidates_{det}_gcr.csv"
        if p.exists():
            others[f"{det} gcr"] = pd.to_datetime(pd.read_csv(p)["onset"], utc=True, format="ISO8601")
    for i, c in enumerate(cand.itertuples(), start=1):
        onset = pd.Timestamp(c.onset)
        lags = {k: nearest_lag(onset, v, args.match_h) for k, v in others.items()}
        match = ", ".join(f"{k} {v:+.0f} h" if np.isfinite(v) else f"no {k}" for k, v in lags.items())
        near, lag_h, near_txt = nearest_prediction(onset, nasa)
        known = "near a known event" if bool(c.near_real) else "far from known events"
        title = (f"M1 candidate {i} ({args.tag}): onset {onset:%d/%m/%Y %H:%M} UTC, score {c.score:.3f}, "
                 f"{known}\nwithin ±{args.match_h:g} h: {match}" + (f"\n{near_txt}" if near_txt else ""))
        fig = plot_m1_event(h, onset, channel="gcr", before_d=args.before_d, after_d=args.after_d, onset=onset,
                            score=score, threshold=float(c.threshold), others=others, predictions=nasa,
                            title=title)
        row = {"n": i, "onset": onset, "score": c.score, "fold": c.fold, "near_real": bool(c.near_real)}
        row.update({f"lag_{k.replace(' ', '_')}_h": v for k, v in lags.items()})
        yield fig, onset, row, near, lag_h


def main():
    """Quick-look figure of every candidate of the chosen detector, plus the index table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="B1", choices=["B1", "B2", "M1"], help="candidate table (default B1)")
    ap.add_argument("--channel", default="gcr", help="channel of the candidate table (default gcr; B1 / B2 only)")
    ap.add_argument("--tag", default=None,
                    help="M1 only: catalogue candidates_M1_<tag>.csv (default <m1.version>_far0.5)")
    ap.add_argument("--match-h", type=float, default=48,
                    help="M1 only: B1 / B2 onsets within this many hours count as the same event (default 48)")
    ap.add_argument("--before-d", type=float, default=5, help="days shown before the onset")
    ap.add_argument("--after-d", type=float, default=10, help="days shown after the onset")
    args = ap.parse_args()

    cfg = load_config()
    tables = path(cfg, "tables_dir")
    if args.detector == "M1":
        args.tag = args.tag or f"{cfg['m1']['version']}_far0.5"
        name = f"candidates_M1_{args.tag}"
    else:
        name = f"candidates_{args.detector}_{args.channel}"
    src = tables / f"{name}.csv"
    if not src.exists():
        step = {"B1": "02_baseline_detection.py", "B2": "12_b2_catalogue.py", "M1": "20_m1_catalogue.py"}
        raise SystemExit(f"{src} not found: run scripts/{step[args.detector]} first")
    if args.detector == "B1":
        cand = pd.read_csv(src, parse_dates=["onset", "t_min"])
    elif args.detector == "M1":
        cand = pd.read_csv(src)
        cand["onset"] = pd.to_datetime(cand["onset"], utc=True, format="ISO8601")
    else:
        cand = pd.read_csv(src)
        for k in B2_TIMES:
            if k in cand:
                cand[k] = pd.to_datetime(cand[k], utc=True, format="ISO8601")
    h = pd.read_parquet(path(cfg, "psa_hourly"))

    per = cfg["period"]
    lo = pd.Timestamp(per["warmup_start"], tz="UTC")
    hi = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")
    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa.predicted_impact_time >= lo) & (nasa.predicted_impact_time < hi)]

    out = path(cfg, "figures_dir") / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    if args.detector == "M1":
        gen = m1_figures(cand, h, nasa, args, tables)
    else:
        gen = (b1_figures if args.detector == "B1" else b2_figures)(cand, h, nasa, args)
    rows = []
    for fig, onset, row, near, lag_h in gen:
        fname = f"{row['n']:02d}_{onset:%Y%m%d_%H}.png"
        fig.savefig(out / fname, dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        row.update({"nearest_prediction": near.predicted_impact_time if near is not None else pd.NaT,
                    "impact_type": near.impact_type if near is not None else "", "lag_h": lag_h, "file": fname})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"{len(rows)} figures in {out} (index.csv lists the nearest NASA prediction of each candidate)")


if __name__ == "__main__":
    main()
