"""Step 13: variants of the SEP flags and of B2 compared at the same false-alarm rate (NOTES §7.4), with the
method of scripts/11_threshold_calibration.py: thresholds from the mirror test, recall on V5 injections.
Every variant sees the SAME injected windows (paired comparison). No label is used: neither NASA nor
the tutors' tables.

Usage (from the repo root):
    python scripts/extra/13_b2_variants.py [--n-fd 600] [--n-null 300] [--n-sep 300] [--targets 0.25 0.5 1]
                                     [--only TEXT ...] [--tag NAME]
    --only: run only the configurations whose label contains one of the texts (the references B1 gcr |
    current and B2 gcr | current are always run); the injected windows are the same as in a full run.
    --tag: outputs b2_variants_<tag>_*.csv instead of b2_variants_*.csv.
Input : data/interim/radem_psa_hourly.parquet; results/tables/candidates_B1_gcr.csv (hosts of the
        injector, as scripts/09 and 11); config `synthetic`, `psa.sep`
Output: results/tables/b2_variants_thresholds.csv (threshold, mirror and real counts per variant and
        target), b2_variants_recall.csv (recall corrected for chance by depth, with / without an SEP
        before the onset, slow main phases, SEP-only false detections, FDs gained / lost against the
        reference of the same detector), b2_variants_real.csv (candidates on the real series in the
        normal configuration), b2_variants_injections.csv (one row per injected window)

Flag variants (config psa.sep, preprocessing.derive_hourly), recomputed on the whole table (mirror test,
real candidates) and on every injected window:
  current         flags of the config (fallback reference on since 29/11)
  no-fallback     without the fallback reference where the causal baseline is missing
  ch1x3           + sep_gcr extended forward while the 6 h mean of ch1 > 3 x its reference
  ch1x2           + the same with 2 x
Detectors: B1 gcr and B2 gcr with every flag variant; with the current flags, B2 gcr variants: bank with
the 100 h main phase as well (default until 29/11), shape filter (best template falls longer than it
recovers), sep_flag masked as well as sep_gcr, quadratic local background, coherence veto (candidates whose ch8 and
electron depths disagree, |coherence_z| > 3 or > 4, calibration.b2_parts), whitened (noise model of the slow
GCR variations in the fit, config detection.b2_noise, scripts/extra/26_b2_noise_model.py; finer threshold grid,
its T being ~N(0, 1) on quiet hours).
Run of 29/11 (with the previous defaults as reference, NOTES §7 B2): fallback = no change on the
injections, one real candidate less (19/01/2026); no 100 h = better or equal at every rate; ch1
extension, sep_flag mask, shape filter, quadratic background = more FDs lost than gained.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import calibration as cal  # noqa: E402
from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.preprocessing import derive_hourly  # noqa: E402
from radem_fd.utils import load_script  # noqa: E402

H = pd.Timedelta("1h")
FLAGS = ("sep_flag", "sep_gcr", "sep_tail")
FLAG_VARIANTS = {
    "current": {},
    "no-fallback": {"fallback_reference": False},
    "ch1x3": {"decay_x": 3.0},
    "ch1x2": {"decay_x": 2.0},
}
# T of the whitened B2 is ~N(0, 1) on quiet hours (robust std 0.92 instead of 3.8): a finer grid at low values
WHITENED_THRESHOLDS = tuple(np.round(np.arange(2.0, 15.01, 0.25), 2))
COMBINED_THRESHOLDS = tuple(np.round(np.arange(1.5, 12.01, 0.1), 2))   # in units of the robust std of each score
B1 = cal.Detector("B1 gcr", "B1", "gcr", cal.B1_THRESHOLDS, mask=("sep_gcr",))
B2 = cal.Detector("B2 gcr", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",))
CONFIGS = ([(B1, v) for v in FLAG_VARIANTS] + [(B2, v) for v in FLAG_VARIANTS] + [
    (cal.Detector("B2 gcr +100h", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",),
                  bank_fall_h=(3.0, 10.0, 30.0, 100.0)), "current"),
    (cal.Detector("B2 gcr shape", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",), shape_filter=True),
     "current"),
    (cal.Detector("B2 gcr mask sep_flag", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr", "sep_flag")),
     "current"),
    (cal.Detector("B2 gcr quadratic", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",), quadratic=True),
     "current"),
    (cal.Detector("B2 gcr coherence 3", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",), coherence_max=3.0),
     "current"),
    (cal.Detector("B2 gcr coherence 4", "B2", "gcr", cal.B2_THRESHOLDS, mask=("sep_gcr",), coherence_max=4.0),
     "current"),
    # whitened: noise model of the slow GCR variations in the fit (config detection.b2_noise, NOTES §7 B2)
    (cal.Detector("B2 gcr whitened", "B2", "gcr", WHITENED_THRESHOLDS, mask=("sep_gcr",), whiten=True), "current"),
    # B2 OR whitened B2: max of the two scores in units of their robust std on quiet hours
    (cal.Detector("B2 gcr or whitened", "B2", "gcr", COMBINED_THRESHOLDS, mask=("sep_gcr",), combine_whitened=True),
     "current"),
])
DEPTH_BINS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.14, 0.30]


def label(det, variant):
    """Name of a (detector, flag variant) configuration in the output tables."""
    return f"{det.name} | {variant}"


def script11():
    """scripts/11_threshold_calibration.py as a module (same injected windows for every variant)."""
    return load_script("11_threshold_calibration.py", "s11")


def variant_cfg(cfg, variant):
    """Copy of the config with the SEP-flag options of `variant` (config psa.sep overridden)."""
    c = copy.deepcopy(cfg)
    c["psa"]["sep"].update(FLAG_VARIANTS[variant])
    return c


def with_flags(h, cfg):
    """The hourly table with its SEP flags recomputed with `cfg` (preprocessing.derive_hourly)."""
    seg = h["config_id"].ffill().bfill() if "config_id" in h else None
    d, _ = derive_hourly(h, cfg, ["ch8", "hi2", "gcr"], {"ch8": "ch", "hi2": "hi", "gcr": "gcr"},
                         segments=seg, in_scope=h["in_scope"].astype(bool))
    out = h.copy()
    for c in FLAGS:
        out[c] = d[c].astype(bool)
    return out


def recall_rows(inj, thr_tab, targets):
    """Recall per configuration and target false-alarm rate, corrected for chance (hits on the NULL windows),
    per depth bin and per kind of FD (with / without SEP, slow), onset errors, and the FDs > 3 % gained or lost
    against the reference configuration of the same detector (flags "current"); joined with the thresholds."""
    fd, null, sep = (inj[inj["kind"] == k] for k in ("FD", "NULL", "SEP"))
    depth = fd["depth_gcr"]
    rows = []
    for det, v in CONFIGS:
        name = label(det, v)
        ref = label(B1 if det.kind == "B1" else B2, "current")
        for target in targets:
            col, rcol = f"{name}|{target}|hit", f"{ref}|{target}|hit"
            if col not in inj:
                continue
            p0 = float(null[col].mean())
            r = {"config": name, "detector": det.name, "flags": v, "target_far": target,
                 "chance": p0, "sep_only_false": float(sep[col].mean())}
            for lo, hi_ in zip(DEPTH_BINS[1:-1], DEPTH_BINS[2:]):
                g = fd[(depth > lo) & (depth <= hi_)]
                r[f"recall_{lo:g}-{hi_:g}"] = cal.corrected_recall(float(g[col].mean()), p0)
            for nm, sel in (("gt5", depth > 0.05), ("gt3", depth > 0.03),
                            ("gt3_sep", (depth > 0.03) & fd["has_sep"]),
                            ("gt3_nosep", (depth > 0.03) & ~fd["has_sep"]),
                            ("gt3_slow", (depth > 0.03) & fd["slow"].astype(bool))):
                g = fd[sel]
                r[f"recall_{nm}"] = cal.corrected_recall(float(g[col].mean()), p0)
                r[f"n_{nm}"] = len(g)
            g = fd[depth > 0.03]
            err = g.loc[g[col].astype(bool), f"{name}|{target}|err_h"]
            r["onset_err_median_h"], r["onset_err_mae_h"] = err.median(), err.abs().mean()
            if rcol in inj and rcol != col:  # FDs > 3 % found by this variant and not by the reference
                a, b = g[col].astype(bool), g[rcol].astype(bool)
                r["gained_vs_ref"], r["lost_vs_ref"] = int((a & ~b).sum()), int((~a & b).sum())
            rows.append(r)
    out = pd.DataFrame(rows)
    return out.merge(thr_tab, on=["config", "target_far"], how="left")


def mirror_thresholds(tabs: dict, cfgs: dict, scope: pd.Series, args):
    """1. Threshold of every configuration at each target false-alarm rate (mirror test, with the SEP hours of
    its flag variant removed), and its candidates on the real series at that threshold.

    Returns:
        thresholds table, real candidates table, {configuration: {target: threshold}}.
    """
    trows, real_rows, thresholds = [], [], {}
    for v in FLAG_VARIANTS:
        dets = [d for d, vv in CONFIGS if vv == v]
        t = tabs[v]
        sep_any = t[list(FLAGS)].any(axis=1)
        far = cal.far_table(t, dets, cfgs[v], sep_any, args.ref_days)
        for det in dets:
            f = far[far["detector"] == det.name].reset_index(drop=True)
            name = label(det, v)
            thresholds[name] = {}
            score = cal.detector_score(det, t, cal.normal_mask(det, t), cfgs[v])
            for target in args.targets:
                thr = cal.threshold_at_far(f["threshold"], f["far_per_month"], target)
                thresholds[name][target] = thr
                r = f[f["threshold"] == thr]
                on = cal.detector_onsets(det, score, thr if np.isfinite(thr) else np.inf, cfgs[v])
                on = on[scope.reindex(on.dt.floor("h"), fill_value=False).to_numpy()]
                months = scope.sum() / 24 / 30.44
                trows.append({"config": name, "target_far": target, "threshold": thr,
                              "n_mirror": int(r["n_mirror"].iloc[0]) if len(r) else np.nan,
                              "n_real_sep_removed": int(r["n_real"].iloc[0]) if len(r) else np.nan,
                              "months": f["months"].iloc[0], "real_per_month": len(on) / months})
                real_rows += [{"config": name, "target_far": target, "threshold": thr, "onset": o} for o in on]
        print(f"  mirror test done for the flags {v}")
    return pd.DataFrame(trows), pd.DataFrame(real_rows), thresholds


def injection_hits(h, cfg, cfgs: dict, thresholds: dict, args) -> pd.DataFrame:
    """2. Hit and onset error of every configuration on the SAME injected windows (those of scripts/11), so that
    the variants are compared on identical events."""
    s11 = script11()
    sigma = syn.quiet_gcr_sigma(h)
    rows, t_start = [], time.time()
    n = args.n_fd + args.n_null + args.n_sep
    for i, (row, wi) in enumerate(s11.injected_windows(h, cfg, args.n_fd, args.n_null, args.n_sep)):
        for v in FLAG_VARIANTS:
            wr = syn.rederive(wi, cfgs[v], sigma)
            for det in [d for d, vv in CONFIGS if vv == v]:
                name = label(det, v)
                score = cal.detector_score(det, wr, cal.normal_mask(det, wr), cfgs[v])
                for target, thr in thresholds[name].items():
                    if np.isfinite(thr):
                        ok, err = cal.hit(cal.detector_onsets(det, score, thr, cfgs[v]), row["onset"])
                        row[f"{name}|{target}|hit"] = ok
                        row[f"{name}|{target}|err_h"] = err
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} ({time.time() - t_start:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def main():
    """Thresholds and recall of every SEP-flag / B2 variant on the same injections."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fd", type=int, default=600)
    ap.add_argument("--n-null", type=int, default=300)
    ap.add_argument("--n-sep", type=int, default=300)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--ref-days", type=float, default=27, help="window of the mirror reference (days)")
    ap.add_argument("--only", nargs="+", default=None, help="run only the configurations containing these texts")
    ap.add_argument("--tag", default=None, help="suffix of the output files")
    args = ap.parse_args()
    global CONFIGS, FLAG_VARIANTS
    if args.only:
        keep = {label(B1, "current"), label(B2, "current")}
        CONFIGS = [(d, v) for d, v in CONFIGS if label(d, v) in keep or any(o in label(d, v) for o in args.only)]
        FLAG_VARIANTS = {v: o for v, o in FLAG_VARIANTS.items() if any(vv == v for _, vv in CONFIGS)}
    out_name = f"b2_variants_{args.tag}" if args.tag else "b2_variants"
    cfg = load_config()
    tables = path(cfg, "tables_dir")
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    scope = h["in_scope"].astype(bool)
    cfgs = {v: variant_cfg(cfg, v) for v in FLAG_VARIANTS}
    tabs = {v: with_flags(h, cfgs[v]) for v in FLAG_VARIANTS}
    for v, t in tabs.items():
        print(f"flags {v:15s}: sep_gcr {t['sep_gcr'][scope].mean():.2%}, sep_tail {t['sep_tail'][scope].mean():.2%} "
              f"of the in-scope hours")

    # 1. thresholds (mirror test, SEP hours of the variant removed) and real candidates
    thr_tab, real, thresholds = mirror_thresholds(tabs, cfgs, scope, args)
    thr_tab.to_csv(tables / f"{out_name}_thresholds.csv", index=False)
    real.to_csv(tables / f"{out_name}_real.csv", index=False)

    # 2. recall on the same injected windows for every variant
    inj = injection_hits(h, cfg, cfgs, thresholds, args)
    inj.to_csv(tables / f"{out_name}_injections.csv", index=False)
    rec = recall_rows(inj, thr_tab, args.targets)
    rec.to_csv(tables / f"{out_name}_recall.csv", index=False)

    show = ["config", "threshold", "n_mirror", "real_per_month", "recall_0.02-0.03", "recall_0.03-0.05",
            "recall_0.05-0.08", "recall_gt5", "recall_gt3_sep", "recall_gt3_nosep", "recall_gt3_slow",
            "sep_only_false", "onset_err_median_h", "gained_vs_ref", "lost_vs_ref"]
    for target in args.targets:
        print(f"\nAt {target:g} false alarms per month (recall corrected for chance):")
        print(rec[rec["target_far"] == target][show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nTables: {tables}/{out_name}_*.csv")


if __name__ == "__main__":
    main()
