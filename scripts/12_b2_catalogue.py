"""Step 12: catalogue of B2 on the real series (NOTES §7 B2): phase 1 (matched-filter bank, candidates
above the threshold) + phase 2 (Poisson fit of each candidate: onset with 68 % / 95 % profile-likelihood
interval, depth, main-phase duration, recovery time).

Usage (from the repo root):
    python scripts/12_b2_catalogue.py [--channel gcr] [--threshold T | --target-far F] [--out FILE]
Input : data/interim/radem_psa_hourly.parquet. Threshold: --threshold, else with --target-far the one at
        F false alarms per month of results/tables/threshold_calibration_thresholds.csv
        (scripts/11_threshold_calibration.py), else the calibrated one of config `detection.b2`
        (0.5 per month: gcr 9.5, ch8 4.5, NOTES §7.4)
Output: results/tables/candidates_B2_<channel>.csv (or --out): one row per candidate, onsets in scope.
        Columns read by scripts/05_nasa_comparison.py and by the dataset builder (`dataset.exclude_catalogues`):
        onset, depth (NEGATIVE fraction, same sign as B1); onset = phase 2 when its fit is reliable, else
        phase 1 (column onset_source; rule checked on V5 injections, NOTES §7 B2: mean absolute onset error
        11 h vs 14 h for phase 2 alone and 16 h for phase 1); plus onset_p2, onset_lo68 / hi68 / lo95 / hi95
        (profile-likelihood intervals of phase 2: too narrow, see NOTES), depth_err, fall_h, tau_d, lr, phi,
        phase-1 values (onset_p1, score, p1_depth, p1_fall_h, p1_tau_d), flags reliable, fall_at_bound,
        ci_at_edge, onset_in_sep_tail, masked_frac_ci68, fit_ok; fitted background (bg_rate, bg_slope_d)
        and fit window (fit_start, fit_end), and the scan settings (sep_mask, scan_phi), read by
        scripts/extra/04_plot_candidates.py --detector B2 to redraw the fit and the score. On gcr also the
        phase-1 depths of ch8 and of the electron part with the same template (p1_depth_ch8,
        p1_depth_err_ch8, p1_depth_electrons, p1_depth_err_electrons; negative) and their coherence
        coherence_z (calibration.b2_parts: ~N(0, 1) for a real FD, |z| > 3 = the two detector heads
        disagree).
For the dataset builder: --threshold 6 --out results/tables/candidates_B2_gcr_low.csv (config
`dataset.exclude_catalogues` with labels_only: true = ignore labels only, NOTES §6.3).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.calibration import PHI, b2_parts  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.detection import b2_candidates, matched_filter_bank, poisson_fd_fit  # noqa: E402

H = pd.Timedelta("1h")


def threshold_from_calibration(tables: Path, channel: str, target: float) -> float | None:
    """B2 threshold of the calibration table of scripts/11 at a target false-alarm rate.

    Args:
        tables: results/tables; channel: gcr or ch8; target: false alarms per month.
    Returns:
        The threshold, None if the table, the row or a finite value is missing.
    """
    f = tables / "threshold_calibration_thresholds.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    r = t[(t["detector"] == f"B2 {channel}") & np.isclose(t["target_far"], target)]
    return float(r["threshold"].iloc[0]) if len(r) and np.isfinite(r["threshold"].iloc[0]) else None


def resolve_threshold(args, cfg: dict, tables: Path, c: str) -> tuple[float, str]:
    """B2 score threshold and where it comes from: --threshold, else the calibration table at --target-far,
    else config detection.b2."""
    thr, src = args.threshold, "--threshold"
    if thr is None and args.target_far is not None:
        thr = threshold_from_calibration(tables, c, args.target_far)
        if thr is None:
            raise SystemExit(f"no B2 {c} threshold at {args.target_far} per month in "
                             f"{tables / 'threshold_calibration_thresholds.csv'}: run scripts/11 first")
        src = f"calibration table at {args.target_far}/month"
    if thr is None:
        thr = float(cfg["detection"]["b2"][c])
        src = f"config detection.b2, {cfg['detection'].get('target_far', '?')}/month"
    return thr, src


def candidate_row(p1: pd.Series, fit: dict, c: str, thr: float, h: pd.DataFrame) -> dict:
    """One row of the catalogue: phase-1 values, phase-2 fit (if it converged) and the onset kept: phase 2 when
    its fit is reliable, phase 1 otherwise (`poisson_fd_fit`). Depths are reported positive (decrease)."""
    row = {"channel": c, "method": "B2", "threshold": thr, "sep_mask": "sep_gcr", "scan_phi": PHI.get(c, 1.0),
           "onset_p1": p1["onset"], "score": p1["score"],
           "p1_depth": -p1["depth"], "p1_fall_h": p1["fall_h"], "p1_tau_d": p1["tau_d"], "fit_ok": fit["ok"]}
    if "coherence_z" in p1:
        row.update({"p1_depth_ch8": -p1["depth_ch8"], "p1_depth_err_ch8": p1["depth_err_ch8"],
                    "p1_depth_electrons": -p1["depth_electrons"],
                    "p1_depth_err_electrons": p1["depth_err_electrons"], "coherence_z": p1["coherence_z"]})
    if fit["ok"]:
        row.update({k: fit[k] for k in ("onset_lo68", "onset_hi68", "onset_lo95", "onset_hi95",
                                        "depth_err", "fall_h", "tau_d", "lr", "phi", "masked_frac_ci68",
                                        "ci_at_edge", "ci68_contiguous", "fall_at_bound", "reliable",
                                        "bg_rate", "bg_slope_d", "fit_start", "fit_end")})
        row["onset_p2"] = fit["onset"]
        row["depth"] = -fit["depth"]
    else:
        row.update({"depth": -p1["depth"], "reliable": False})
    row["onset_source"] = "p2" if row["reliable"] else "p1"
    row["onset"] = row["onset_p2"] if row["reliable"] else p1["onset"]
    on = pd.Timestamp(row["onset"]).floor("h")
    row["onset_in_sep_tail"] = bool(h["sep_tail"].loc[on - 6 * H:on + 6 * H].astype(bool).any()) \
        if "sep_tail" in h else False
    return row


def print_phase2_summary(out: pd.DataFrame):
    """Console summary of phase 2: onset shift vs phase 1, interval widths, onset source, depths, coherence."""
    ok = out[out["fit_ok"]]
    w68 = (ok["onset_hi68"] - ok["onset_lo68"]) / H
    shift = (ok["onset_p2"] - ok["onset_p1"]) / H
    print(f"  onset phase 2 - phase 1: median {shift.median():+.0f} h (10-90 %: {shift.quantile(0.1):+.0f} / "
          f"{shift.quantile(0.9):+.0f} h); 68 % interval width: median {w68.median():.0f} h")
    print(f"  onset from phase 2 (reliable fit): {int((out['onset_source'] == 'p2').sum())}, "
          f"from phase 1: {int((out['onset_source'] == 'p1').sum())}")
    print(f"  depth: {(-out['depth']).min():.3f} - {(-out['depth']).max():.3f}; onset in an SEP tail: "
          f"{int(out['onset_in_sep_tail'].sum())}; interval at the edge of the search: "
          f"{int(ok['ci_at_edge'].sum())}")
    if "coherence_z" in out:
        zc = out["coherence_z"]
        print(f"  coherence ch8 / electrons: |z| > 3 for {int((zc.abs() > 3).sum())} candidates "
              f"(range {zc.min():+.1f} / {zc.max():+.1f})")


def main():
    """B2 catalogue of one channel: phase 1 candidates, phase 2 onset fit, CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="gcr", choices=["gcr", "ch8"])
    ap.add_argument("--threshold", type=float, default=None, help="B2 score threshold (overrides --target-far)")
    ap.add_argument("--target-far", type=float, default=None,
                    help="false alarms per month: threshold from the calibration table of scripts/11 "
                         "(default: config detection.b2)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    tables = path(cfg, "tables_dir")
    c = args.channel
    thr, src = resolve_threshold(args, cfg, tables, c)
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    nv = h["n_valid_gcr"] if c == "gcr" else h["n_valid_ch"]
    mask = h["sep_gcr"].astype("boolean").fillna(False).astype(bool)
    scope = h["in_scope"].astype(bool)
    print(f"B2 on {c}: threshold T > {thr:g} ({src}); sep_gcr hours masked ({mask[scope].mean():.1%} in scope)")

    scan = matched_filter_bank(h[f"{c}_counts"], nv, mask=mask, phi=PHI.get(c, 1.0))
    if c == "gcr":  # coherence of the two detector heads, same template
        scan = scan.join(b2_parts(h, scan, mask))
    cand = b2_candidates(scan[scope], thr)
    print(f"Phase 1: {len(cand)} candidates")
    rows, t_start = [], time.time()
    for _, p1 in cand.iterrows():
        fit = poisson_fd_fit(h[f"{c}_counts"], nv, p1["onset"], mask=mask,
                             start={"depth": p1["depth"], "fall_h": p1["fall_h"], "tau_h": 24 * p1["tau_d"]})
        rows.append(candidate_row(p1, fit, c, thr, h))
    out = pd.DataFrame(rows)
    if len(out):
        out = out[scope.reindex(pd.DatetimeIndex(out["onset"]).floor("h"), fill_value=False).to_numpy()]
        out = out.sort_values("onset").reset_index(drop=True)
    dest = Path(args.out) if args.out else tables / f"candidates_B2_{c}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"Phase 2: {int(out['fit_ok'].sum()) if len(out) else 0} fits ok in {time.time() - t_start:.0f} s")
    if len(out):
        print_phase2_summary(out)
    print(f"Saved {dest} ({len(out)} candidates). NASA comparison: "
          f"python scripts/05_nasa_comparison.py --candidates {dest}")


if __name__ == "__main__":
    main()
