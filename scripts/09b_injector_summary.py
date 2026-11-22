"""Summary of scripts/09_injector_study.py (called with --summary): table and figures.

Output: results/tables/injector_study_summary.csv, report/figures/injector_study_recall.{png,pdf},
        report/figures/injector_study_coverage.{png,pdf}, report/figures/injector_examples.{png,pdf}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import path  # noqa: E402

VARS = ["V0", "V1", "V2", "V3", "V4", "V4G", "V5"]
COLORS = {"V0": "#9aa6b2", "V1": "#6b7480", "V2": "#7fb1e8", "V3": "#2a78d6", "V4": "#14202e", "V4G": "#e0a57f", "V5": "#c4501f"}
BG, INK, MUTE, REAL = "#f6f4ef", "#1b2733", "#6b7480", "#c4501f"
H = pd.Timedelta("1h")


def _feat(x):
    return np.column_stack([np.log(np.clip(x["det_obs_depth"], 0.005, None)),
                            np.log1p(np.clip(x["det_obs_tmin_h"], 0, None)), np.log1p(x["det_obs_rec_h"]),
                            np.log10(np.clip(x["det_sep_ratio"], 1, None))])


def _style(ax):
    ax.set_facecolor(BG)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25)


def _save(fig, cfg, name):
    d = path(cfg, "report_figures_dir")
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", facecolor=BG, dpi=170)
    plt.close(fig)


def summary(cfg):
    T = path(cfg, "tables_dir")
    d = {v: pd.read_csv(T / f"injector_study_{v}.csv") for v in VARS + ["REAL", "NULL", "SEPONLY"]
         if (T / f"injector_study_{v}.csv").exists()}
    vars_ = [v for v in VARS if v in d]
    R = d["REAL"]
    allf = np.vstack([_feat(d[v][d[v]["detected"]].dropna(subset=["det_obs_depth", "det_sep_ratio"])) for v in vars_]
                     + [_feat(R)])
    mu = np.nanmedian(allf, 0)
    sd = np.nanpercentile(allf, 75, 0) - np.nanpercentile(allf, 25, 0)
    rng = np.random.default_rng(0)
    rows = []
    for v in vars_:
        s = d[v]
        det = s[s["detected"]].dropna(subset=["det_obs_depth", "det_sep_ratio"])
        S = (_feat(det) - mu) / sd
        nn = {}
        for lab, sel in [("all", np.ones(len(R), bool)), ("ge4", (R["det_obs_depth"] >= 0.04).to_numpy())]:
            Rr = (_feat(R[sel]) - mu) / sd
            res = []
            for _ in range(30):
                sub = S[rng.choice(len(S), min(200, len(S)), replace=False)]
                dr = np.sqrt(((Rr[:, None, :] - sub[None]) ** 2).sum(-1)).min(1)
                res.append([np.median(dr), (dr < 0.5).mean(), dr.max()])
            nn[lab] = np.mean(res, 0)
        deep = s["depth_gcr"] > 0.05
        rows.append({
            "variant": v, "n": len(s), "recall_all": s["detected"].mean(),
            "recall_gcr_depth_3_5pct": s.loc[s["depth_gcr"].between(0.03, 0.05), "detected"].mean(),
            "recall_gcr_depth_gt5pct": s.loc[deep, "detected"].mean(),
            "recall_gt5pct_with_sep": s.loc[deep & s["has_sep"], "detected"].mean() if s["has_sep"].any() else np.nan,
            "onset_err_median_h": det["onset_err_h"].median(),
            "onset_err_iqr_h": det["onset_err_h"].quantile(0.75) - det["onset_err_h"].quantile(0.25),
            "real_nn_median_all": nn["all"][0], "real_covered_all": nn["all"][1], "real_nn_worst_all": nn["all"][2],
            "real_nn_median_ge4pct": nn["ge4"][0], "real_covered_ge4pct": nn["ge4"][1],
            "real_nn_worst_ge4pct": nn["ge4"][2],
            "det_onset_in_sep_tail": det["det_onset_in_tail"].astype(float).mean(),
            "det_sep_flag_before": det["det_sep_flag_before"].astype(float).mean(),
            "det_masked_hours": (det["det_masked_frac"] > 0).mean(),
            "det_tmin_gt60h": (det["det_obs_tmin_h"] > 60).mean()})
    rows.append({"variant": "REAL", "n": len(R),
                 "det_onset_in_sep_tail": R["det_onset_in_tail"].astype(float).mean(),
                 "det_sep_flag_before": R["det_sep_flag_before"].astype(float).mean(),
                 "det_masked_hours": (R["det_masked_frac"] > 0).mean(),
                 "det_tmin_gt60h": (R["det_obs_tmin_h"] > 60).mean()})
    for v in ("NULL", "SEPONLY"):
        if v in d:
            rows.append({"variant": v, "n": len(d[v]), "recall_all": d[v]["detected"].mean(),
                         "b1_candidate_within_-2d_+4d": (d[v]["n_b1_near"] > 0).mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(T / "injector_study_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(tab.round(3).to_string(index=False))

    # F1: recall of B1 vs injected depth (the difficulty spectrum of each injector)
    bins = np.array([0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3])
    mid = np.sqrt(bins[1:] * bins[:-1]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    fig.patch.set_facecolor(BG)
    for v in vars_:
        s = d[v]
        r = s.groupby(pd.cut(s["depth_gcr"], bins))["detected"].mean().to_numpy()
        axes[0].plot(mid, r, "-o", ms=4, color=COLORS[v], label=v, lw=1.8)
    s = d["V5"] if "V5" in d else d[vars_[-1]]
    for lab, sel, ls in [("no SEP, fast", ~s["has_sep"] & ~s["slow"].fillna(False).astype(bool), "-"),
                         ("SEP before", s["has_sep"], "--"), ("slow main phase", s["slow"].fillna(False).astype(bool), ":")]:
        q = s[sel]
        axes[1].plot(mid, q.groupby(pd.cut(q["depth_gcr"], bins))["detected"].mean().to_numpy(), ls, marker="o",
                     ms=4, color=INK, label=lab)
    for ax, t in zip(axes, ["B1 recall per injector", "V5 (chosen): recall per kind of event"]):
        _style(ax)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
        ax.set_xlabel("injected depth of the combined channel (%)", color=INK)
        ax.set_ylabel("B1 recall (onset within ±24 h)", color=INK)
        ax.set_ylim(0, 1.02)
        ax.set_title(t, loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, cfg, "injector_study_recall")

    # F2: coverage of the real candidates by the detected synthetic events
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.patch.set_facecolor(BG)
    for v, alpha in [("V0", 0.35), ("V5", 0.35)]:
        if v not in d:
            continue
        q = d[v][d[v]["detected"]]
        axes[0].scatter(q["det_obs_tmin_h"].clip(lower=0.5), q["det_obs_depth"] * 100, s=9, alpha=alpha,
                        color=COLORS[v], label=f"{v} synthetic (detected)")
        axes[1].scatter(q["det_sep_ratio"].clip(lower=1), q["det_obs_depth"] * 100, s=9, alpha=alpha,
                        color=COLORS[v], label=f"{v} synthetic (detected)")
    for ax, x in zip(axes, ["det_obs_tmin_h", "det_sep_ratio"]):
        ref = R["reference_fd"].astype(bool)
        xv = R[x].clip(lower=0.5 if x == "det_obs_tmin_h" else 1)
        ax.scatter(xv[~ref], R.loc[~ref, "det_obs_depth"] * 100, s=40, marker="D", color=REAL,
                   edgecolor="white", label="real B1 candidates")
        ax.scatter(xv[ref], R.loc[ref, "det_obs_depth"] * 100, s=70, marker="*", color=REAL, edgecolor=INK,
                   lw=0.6, label="real, near a reference FD")
        _style(ax)
        ax.set_xscale("log")
        ax.set_ylabel("observed depth (%)", color=INK)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].set_xlabel("onset → minimum (h)", color=INK)
    axes[1].set_xlabel("SEP before: peak ch1 / quiet ch1", color=INK)
    axes[0].set_title("Shape: duration of the main phase", loc="left", color=INK, fontsize=11)
    axes[1].set_title("Context: SEP before the onset", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, cfg, "injector_study_coverage")
    _examples(cfg)


def _examples(cfg):
    """Six V5 injections of different kinds, through the real pipeline (x_rel of gcr, flags)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("s9", Path(__file__).with_name("09_injector_study.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    from radem_fd.preprocessing import robust_std
    sigma = robust_std(h["gcr_z"][h["in_scope"].astype(bool) & ~h["sep_flag"].astype(bool)])
    episodes = pd.read_csv(path(cfg, "tables_dir") / "injector_sep_episodes.csv", parse_dates=["start"])
    hosts = m.host_hours(h, cfg, "quiet")
    sc = cfg["synthetic"]
    base = {**sc["fd"], "slow_prob": 0.0}
    rng = np.random.default_rng(11)
    kinds = [("one step, 8 %", dict(depth=0.08, two_step=False, plateau_prob=0, pre_prob=0), None, False),
             ("two steps, 12 %", dict(depth=0.12, two_step=True, plateau_prob=0), None, False),
             ("slow main phase, 6 %", dict(depth=0.06, slow=True, plateau_prob=0), None, False),
             ("SEP before, 10 %", dict(depth=0.10, plateau_prob=0), "big", False),
             ("plateau + small SEP, 5 %", dict(depth=0.05, plateau=True), "small", False),
             ("two FDs in a row, 7 % + 5 %", dict(depth=0.07, plateau_prob=0), None, True)]
    big = episodes.loc[[episodes["gcr_pk"].idxmax()]] if len(episodes) else episodes
    small = episodes[episodes["ch1_pk"].between(5, 40)]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), sharey=True)
    fig.patch.set_facecolor(BG)
    for ax, (title, over, sepk, second), k in zip(axes.flat, kinds, range(6)):
        t = hosts[int(rng.integers(len(hosts)))]
        w = h.loc[t - 21 * 24 * H:t + 14 * 24 * H, m.COLS + ["in_scope"]]
        fd = syn.sample_fd_v2(rng, base)
        fd["depth"] = over["depth"]
        if "two_step" in over:
            fd["two_step"] = over["two_step"]
            fd["step_frac"], fd["step_delay_h"] = 0.45, 14.0
        if over.get("slow"):
            fd["fall_h"], fd["two_step"] = 90.0, False
        if over.get("plateau"):
            fd["plateau_h"] = 30.0
        if over.get("plateau_prob") == 0 and not over.get("plateau"):
            fd["plateau_h"] = 0.0
        fd["pre_depth"] = 0.0
        sep = None
        if sepk is not None:
            sep = syn.sample_sep_v2(rng, {**sc["sep"], "jitter_ln": 0.0}, big if sepk == "big" else small)
            sep["lead_h"] = 30.0 if sepk == "big" else 18.0
        wi = syn.inject_v2(w, t, fd, sep, rng)
        if second:
            fd2 = dict(fd, depth=0.05, plateau_h=0.0)
            wi = syn.inject_v2(wi, t + 72 * H, fd2, None, rng)
        wr = syn.rederive(wi, cfg, sigma)
        wr0 = syn.rederive(w, cfg, sigma)
        a, b = t - 5 * 24 * H, t + 10 * 24 * H
        z = wr.loc[a:b]
        for flag, col in [("sep_flag", "#e9b9a4"), ("sep_gcr", "#c4501f")]:
            f = z[flag].astype(bool)
            g = (f != f.shift()).cumsum()
            for _, run in f[f].groupby(g[f]):
                ax.axvspan(run.index[0], run.index[-1] + H, color=col, alpha=0.35 if flag == "sep_gcr" else 0.45, lw=0)
        y0 = wr0.loc[a:b, "gcr_xrel"].rolling(6, center=True, min_periods=3).mean() * 100
        y = z["gcr_xrel"].where(~z["sep_gcr"].astype(bool)).rolling(6, center=True, min_periods=3).mean() * 100
        ax.plot(y0.index, y0, color="#9aa6b2", lw=1.2, label="real data")
        ax.plot(y.index, y, color="#2a78d6", lw=2, label="after injection (masked hours removed)")
        ax.axvline(t, color=INK, lw=1)
        ax.axhline(0, color=MUTE, lw=0.6)
        _style(ax)
        ax.set_ylim(-18, 12)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    for ax in axes[:, 0]:
        ax.set_ylabel("gcr deviation, 6 h mean (%)", color=INK)
    from matplotlib.patches import Patch
    hd, lb = axes[0, 0].get_legend_handles_labels()
    hd += [Patch(color="#e9b9a4", alpha=0.6), Patch(color="#c4501f", alpha=0.45)]
    lb += ["SEP context (sep_flag)", "SEP contamination of gcr (masked)"]
    fig.legend(hd, lb, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, cfg, "injector_examples")
