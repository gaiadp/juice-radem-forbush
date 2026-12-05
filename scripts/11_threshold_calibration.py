"""Step 11: detection thresholds at a fixed false-alarm rate (mirror test), and recall of every detector at
that rate on injected FDs (NOTES §7.4). No label is used: neither NASA nor the tutors' tables
(calibration.py). Label-free cross-check of the operating point set on the null data of the dataset.

Usage (from the repo root):
    python scripts/11_threshold_calibration.py [--n-fd 600] [--n-null 300] [--n-sep 300]
                                               [--targets 0.25 0.5 1] [--no-plot]
Input : data/interim/radem_psa_hourly.parquet; results/tables/candidates_B1_gcr.csv (hosts of the
        injector, as scripts/09_injector_study.py); config `synthetic`, `b0`
Output: results/tables/threshold_calibration_{far,thresholds,injections,recall}.csv,
        report/figures/threshold_calibration.{png,pdf}

Detectors (calibration.DETECTORS): B0 on ch8 (gaps version), B1 and B2 on gcr and on ch8.
1. False alarms: mirror test on the whole table, SEP hours (sep_flag | sep_gcr | sep_tail) removed in
   the real and in the mirrored run. Threshold of each detector at each target rate (per month).
2. Recall: injections with the frozen injector (variant V5 of scripts/09: v2 FD shapes with 30% slow
   main phases, SEP before the onset with p 0.5, any background, second FD with p 0.15), detectors in
   their normal configuration (B1, B2: sep_gcr hours masked; B0: no mask), baselines and flags
   recomputed on the window (synthetic.rederive). Also the same kind of hosts without injection (chance
   coincidences with real candidates) and SEP episodes without FD (false detections caused by SEPs).
   Detected = a candidate with onset in [t - 48 h, t + 72 h] (calibration.hit).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import calibration as cal  # noqa: E402
from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402

from radem_fd.utils import load_script, save_figure  # noqa: E402

H = pd.Timedelta("1h")
DEPTH_BINS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.14, 0.30]


def injector_study():
    """scripts/09_injector_study.py as a module (host selection and window columns of the injector)."""
    return load_script("09_injector_study.py", "s09")


def normal_mask(det: cal.Detector, w: pd.DataFrame):
    """Mask of the detector in its normal configuration (calibration.normal_mask)."""
    return cal.normal_mask(det, w)


def candidates_per_month(h, cfg, thresholds) -> dict:
    """Real candidates per month in the normal configuration, at the calibrated thresholds."""
    scope = h["in_scope"].astype(bool)
    months = scope.sum() / 24 / 30.44
    out = {}
    for det in cal.DETECTORS:
        score = cal.detector_score(det, h, normal_mask(det, h), cfg)
        for target, thr in thresholds[det.name].items():
            if np.isfinite(thr):
                on = cal.detector_onsets(det, score, thr, cfg)
                out[(det.name, target)] = scope.reindex(on.dt.floor("h"), fill_value=False).sum() / months
    return out


def injected_windows(h, cfg, n_fd, n_null, n_sep):
    """V5 injections in a fixed random order (seed of the config): n_fd FDs (SEP before the onset with
    the probability of the config, second FD), n_null hosts without injection, n_sep SEP episodes
    without FD. Yields (row, window): row = kind, onset, has_sep and the FD parameters; window = the
    host window with the injected counts (baselines and flags still to recompute: synthetic.rederive)."""
    s09 = injector_study()
    sc, hc = cfg["synthetic"], cfg["synthetic"]["hosts"]
    hosts = s09.host_hours(h, cfg, "any")
    before, after = hc["window_before_d"] * 24 * H, hc["window_after_d"] * 24 * H
    episodes = syn.sep_episodes(h)
    if sc["sep"].get("exclude_gold", True):
        gold = [pd.Timestamp(e["start"], tz="UTC") for e in cfg["channel_selection"]["reference_fds"]]
        episodes = syn.sep_pool(episodes, gold, days=14)
    print(f"Injections: {len(hosts)} possible onset hours, {len(episodes)} SEP episodes in the pool")
    rng = np.random.default_rng(sc["seed"] + 100)
    plan = ["FD"] * n_fd + ["NULL"] * n_null + ["SEP"] * n_sep
    for kind in plan:
        t = hosts[int(rng.integers(len(hosts)))]
        w = h.loc[t - before:t + after, s09.COLS + ["in_scope"]]
        fd = syn.sample_fd_v2(rng, sc["fd"]) if kind == "FD" else None
        sep = None
        if kind == "SEP" or (kind == "FD" and rng.random() < sc["sep"]["prob"]):
            sep = syn.sample_sep_v2(rng, sc["sep"], episodes)
        wi = syn.inject_v2(w, t, fd, sep, rng) if (fd is not None or sep is not None) else w
        if fd is not None and rng.random() < sc["second_fd_prob"]:
            t2 = t + float(rng.uniform(*sc["second_fd_after_h"])) * H
            fd2 = syn.sample_fd_v2(rng, sc["fd"])
            fd2["depth"] = fd["depth"] * float(rng.uniform(*sc["second_fd_depth_ratio"]))
            wi = syn.inject_v2(wi, t2, fd2, None, rng)
        row = {"kind": kind, "onset": t, "has_sep": sep is not None}
        if fd is not None:
            row.update(depth_ch8=fd["depth"], depth_gcr=syn.combined_depth(w, fd), fall_h=fd["fall_h"],
                       slow=fd["slow"], tau_d=fd["tau_d"], two_step=fd["two_step"])
        yield row, wi


def run_injections(h, cfg, sigma, thresholds, n_fd, n_null, n_sep) -> pd.DataFrame:
    """Every detector in its normal configuration on the same injected windows (`injected_windows`), at the
    thresholds of every target false-alarm rate.

    Args:
        h: real hourly table; cfg: configuration; sigma: `synthetic.quiet_gcr_sigma`.
        thresholds: {detector: {target: threshold}}.
        n_fd, n_null, n_sep: windows with an FD, without anything, with an SEP only.
    Returns:
        One row per window with its injected parameters and, per detector and target, hit and onset error.
    """
    rows, t_start = [], time.time()
    n = n_fd + n_null + n_sep
    for i, (row, wi) in enumerate(injected_windows(h, cfg, n_fd, n_null, n_sep)):
        wr = syn.rederive(wi, cfg, sigma)
        for det in cal.DETECTORS:
            score = cal.detector_score(det, wr, normal_mask(det, wr), cfg)
            for target, thr in thresholds[det.name].items():
                if np.isfinite(thr):
                    ok, err = cal.hit(cal.detector_onsets(det, score, thr, cfg), row["onset"])
                    row[f"{det.name}|{target}|hit"] = ok
                    row[f"{det.name}|{target}|err_h"] = err
        rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n} ({time.time() - t_start:.0f} s)")
    return pd.DataFrame(rows)


def recall_table(inj: pd.DataFrame, thresholds, per_month) -> pd.DataFrame:
    """Recall per detector, target rate and depth bin, corrected for chance with the NULL windows; SEP-only windows
    give the false detections caused by an SEP alone.

    Args:
        inj: `run_injections`; thresholds: {detector: {target: threshold}}.
        per_month: {(detector, target): real candidates per month} (`candidates_per_month`).
    Returns:
        One row per detector, target and depth bin (plus "> 5%" and "all").
    """
    fd, null, sep = (inj[inj["kind"] == k] for k in ("FD", "NULL", "SEP"))
    rows = []
    for det in cal.DETECTORS:
        depth = fd["depth_ch8"] if det.channel == "ch8" else fd["depth_gcr"]
        bins = pd.cut(depth, DEPTH_BINS)
        for target, thr in thresholds[det.name].items():
            col = f"{det.name}|{target}|hit"
            if col not in inj:
                continue
            p0 = float(null[col].mean())
            base = {"detector": det.name, "target_far": target, "threshold": thr,
                    "real_per_month": per_month.get((det.name, target), np.nan), "chance": p0,
                    "sep_only_false": float(sep[col].mean())}
            for b, g in fd.groupby(bins, observed=False):
                p = float(g[col].mean()) if len(g) else np.nan
                err = g.loc[g[col].astype(bool), f"{det.name}|{target}|err_h"]
                rows.append({**base, "depth_bin": str(b), "n": len(g), "recall": p,
                             "recall_corrected": cal.corrected_recall(p, p0),
                             "onset_err_median_h": err.median(),
                             "onset_err_iqr_h": err.quantile(0.75) - err.quantile(0.25)})
            for lo, name in ((0.05, "> 5%"), (0.0, "all")):
                g = fd[depth > lo]
                p = float(g[col].mean())
                rows.append({**base, "depth_bin": name, "n": len(g), "recall": p,
                             "recall_corrected": cal.corrected_recall(p, p0)})
    return pd.DataFrame(rows)


def plot(far: pd.DataFrame, rec: pd.DataFrame, target: float, out_base: Path):
    """Figure of the calibration: (a) real candidates vs mirror false alarms per month over the threshold scan, (b)
    corrected recall per depth bin at the target rate.

    Args:
        far: mirror-test table; rec: `recall_table`; target: false-alarm rate of panel (b).
        out_base: output path without extension (PNG and PDF).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"B0": "#2a78d6", "B1": "#eb6834", "B2": "#1baf7a"}  # one hue per method
    style = {"gcr": dict(ls="-", marker="o"), "ch8": dict(ls="--", marker="s")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    for det in cal.DETECTORS:
        f = far[far["detector"] == det.name]
        a.plot(f["far_per_month"], f["real_per_month"], color=color[det.kind], lw=1.8, ms=4,
               label=det.name, **style[det.channel])
        r = rec[(rec["detector"] == det.name) & (rec["target_far"] == target)
                & rec["depth_bin"].str.startswith("(")]
        if len(r):
            x = np.arange(len(r))
            b.plot(x, r["recall_corrected"], color=color[det.kind], lw=1.8, ms=6, label=det.name,
                   **style[det.channel])
            b.set_xticks(x, [s.replace("(", "").replace("]", "").replace(", ", "-") for s in r["depth_bin"]])
    lim = max(far["far_per_month"].max(), 1)
    a.plot([0, lim], [0, lim], color="#8a8985", lw=1, ls=":", label="real = mirror")
    a.set_xlim(0, min(lim, 4))
    a.set_ylim(0, None)
    a.set_xlabel("false alarms per month (mirror test)")
    a.set_ylabel("candidates per month on the real data")
    a.set_title("(a) threshold scan, SEP hours removed", loc="left", fontsize=10)
    b.set_ylim(-0.05, 1.0)
    b.set_xlabel("injected depth of the detector's channel")
    b.set_ylabel("recall, corrected for chance coincidences")
    b.set_title(f"(b) recall at {target:g} false alarms per month", loc="left", fontsize=10)
    for ax in (a, b):
        ax.grid(color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, out_base, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fd", type=int, default=600)
    ap.add_argument("--n-null", type=int, default=300)
    ap.add_argument("--n-sep", type=int, default=300)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.25, 0.5, 1.0],
                    help="false alarms per month")
    ap.add_argument("--ref-days", type=float, default=27, help="window of the mirror reference (days)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    tables = path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    flags = [c for c in ("sep_flag", "sep_gcr", "sep_tail") if c in h]
    sep_any = h[flags].astype("boolean").fillna(False).any(axis=1)
    scope = h["in_scope"].astype(bool)
    print(f"Hourly table {h.index[0]:%Y-%m-%d} -> {h.index[-1]:%Y-%m-%d}; SEP hours removed for the mirror "
          f"test: {sep_any[scope].mean():.1%} ({' | '.join(flags)})")

    far = cal.far_table(h, cal.DETECTORS, cfg, sep_any, args.ref_days)
    far.to_csv(tables / "threshold_calibration_far.csv", index=False)
    thresholds, trows = {}, []
    for det in cal.DETECTORS:
        f = far[far["detector"] == det.name].reset_index(drop=True)
        thresholds[det.name] = {}
        for target in args.targets:
            thr = cal.threshold_at_far(f["threshold"], f["far_per_month"], target)
            thresholds[det.name][target] = thr
            r = f[f["threshold"] == thr]
            trows.append({"detector": det.name, "target_far": target, "threshold": thr,
                          "n_mirror": int(r["n_mirror"].iloc[0]) if len(r) else np.nan,
                          "n_real": int(r["n_real"].iloc[0]) if len(r) else np.nan,
                          "months": f["months"].iloc[0]})
    thr_tab = pd.DataFrame(trows)
    thr_tab["excess"] = thr_tab["n_real"] - thr_tab["n_mirror"]
    thr_tab.to_csv(tables / "threshold_calibration_thresholds.csv", index=False)
    print("\nThresholds at the target false-alarm rates (mirror test, SEP hours removed):")
    print(thr_tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    sigma = syn.quiet_gcr_sigma(h)
    inj = run_injections(h, cfg, sigma, thresholds, args.n_fd, args.n_null, args.n_sep)
    inj.to_csv(tables / "threshold_calibration_injections.csv", index=False)
    rec = recall_table(inj, thresholds, candidates_per_month(h, cfg, thresholds))
    rec.to_csv(tables / "threshold_calibration_recall.csv", index=False)
    show = rec[rec["depth_bin"].isin(["(0.02, 0.03]", "(0.03, 0.05]", "(0.05, 0.08]", "> 5%"])]
    print("\nRecall (corrected for chance) by depth, normal configuration:")
    print(show.pivot_table(index=["target_far", "detector"], columns="depth_bin", values="recall_corrected")
          .to_string(float_format=lambda v: f"{v:.2f}"))
    if not args.no_plot:
        out = path(cfg, "report_figures_dir") / "threshold_calibration"
        plot(far, rec, 0.5 if 0.5 in args.targets else args.targets[0], out)
        print(f"Figure: {out}.png/.pdf")


if __name__ == "__main__":
    main()
