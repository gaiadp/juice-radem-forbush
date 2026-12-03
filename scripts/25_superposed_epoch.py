"""Step 25: superposed epoch analysis of the gcr rate around the NASA predicted arrivals (NOTES §6.4, §8).

Question: only ~1/3 of the Impact predictions have a detected FD within +-24 h (scripts/05). For the others, is there a
small FD hidden in the hourly noise (the average around the arrivals dips), or no FD at JUICE (flat average)?
For every group of predictions (scripts/05 grouping; strongest type of the group; time = mean of its predictions of
that type): the gcr rate (counts per valid minute; gaps and sep_gcr hours left out) from t - `--before-h` to
t + `--after-h`, relative to the median of the valid hours in [t - 72 h, t). Median across events hour by hour, with a
bootstrap 95 % band (events resampled), per type and for the Impact groups with / without a detected FD (candidate of
the --catalogues within +-`--tol-h`). Chance: the same median for `--n-random` sets of random in-scope times of the
same size. Window statistic: per event the mean relative rate in [+12, +48) h, then the median across events;
p = share of the random sets with a median as low or lower (one-sided: a decrease).
Minority check (the median can hide a few small FDs): number of events with a window mean below -`--dip-pct` %,
against the share of random times that do the same (p_dip = share of the random sets with as many or more). The
dipping events without a detected FD are listed with the nearest candidate: one beyond +-`--tol-h` is an FD seen
late or early (a timing error), none is a possible FD below the detection threshold.
The arrival times are uncertain by 15-20 h (tutors' reference): the average smears the decrease (Cane 2000), so the
mean dip is shallower and wider than a single FD: read it as "a decrease or not", not as an FD depth.

Usage (from the repo root):
    python scripts/25_superposed_epoch.py [--catalogues results/tables/candidates_B1_gcr.csv ...] [--n-random 500]
Output: report/figures/superposed_epoch.png / .pdf, results/tables/superposed_epoch.csv (one row per set of events)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.evaluation import (candidates_near, epoch_curves, epoch_median, prediction_groups,  # noqa: E402
                                 window_means)
from radem_fd.io import load_nasa_predictions  # noqa: E402

H = pd.Timedelta("1h")
TYPES = ["Impact", "Minor Impact", "Glancing Blow"]


def boot_band(curves, n, rng, min_events=3):
    k = len(curves)
    if k < min_events:
        return np.full(curves.shape[1], np.nan), np.full(curves.shape[1], np.nan)
    meds = np.array([epoch_median(curves[rng.integers(0, k, k)], min_events) for _ in range(n)])
    with np.errstate(all="ignore"):
        return np.nanpercentile(meds, 2.5, axis=0), np.nanpercentile(meds, 97.5, axis=0)


def main():
    cfg = load_config()
    ev = cfg["evaluation"]["nasa"]
    tab = path(cfg, "tables_dir")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalogues", type=Path, nargs="*",
                    default=[tab / "candidates_B1_gcr.csv", tab / "candidates_M1_m1_v4_n18_as_B2_gcr.csv"],
                    help="detected FDs for the split with / without (any of them within --tol-h)")
    ap.add_argument("--tol-h", type=float, default=24)
    ap.add_argument("--before-h", type=int, default=72)
    ap.add_argument("--after-h", type=int, default=168)
    ap.add_argument("--window", type=float, nargs=2, default=[12, 48], help="hours after t for the statistic")
    ap.add_argument("--dip-pct", type=float, default=1.5, help="window mean below -dip-pct %% = a dipping event")
    ap.add_argument("--n-random", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    h = pd.read_parquet(path(cfg, "psa_hourly"), columns=["gcr_counts", "n_valid_gcr", "sep_gcr", "in_scope"])
    idx = pd.date_range(h.index.min(), h.index.max(), freq="1h")
    h = h.reindex(idx)
    bad = h["sep_gcr"].astype("boolean").fillna(True).astype(bool) | ~(h["n_valid_gcr"] > 0)
    rate = (h["gcr_counts"] / h["n_valid_gcr"]).where(~bad)
    scope = h["in_scope"].astype("boolean").fillna(False).astype(bool)
    start, end = idx[scope.to_numpy()].min(), idx[scope.to_numpy()].max()

    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa["predicted_impact_time"] >= start) & (nasa["predicted_impact_time"] <= end)]
    g = prediction_groups(nasa, ev["group_span_h"], ev["group_rule"])
    hours = np.arange(-args.before_h, args.after_h)
    curves = epoch_curves(rate, g["time"], args.before_h, args.after_h)
    g["usable"] = np.isfinite(curves).any(axis=1)

    det = []
    for f in args.catalogues:
        if Path(f).exists():
            det.append(pd.to_datetime(pd.read_csv(f)["onset"], utc=True, format="ISO8601"))
        else:
            print(f"missing {f}: left out of the split with / without a detected FD")
    g["with_fd"] = False
    g["nearest_lag_h"] = np.nan
    for on in det:
        n, _, lag = candidates_near(on.sort_values(), g["time"], args.tol_h)
        g["with_fd"] |= n > 0
        closer = ~(np.abs(g["nearest_lag_h"]) <= np.abs(lag))
        g.loc[closer, "nearest_lag_h"] = lag[closer.to_numpy()]

    sets = {ty: g["impact_type"].eq(ty) & g["usable"] for ty in TYPES}
    sets["Impact, with a detected FD"] = sets["Impact"] & g["with_fd"]
    sets["Impact, without a detected FD"] = sets["Impact"] & ~g["with_fd"]

    # chance: random in-scope times with a pre-level
    pool_t = idx[scope.to_numpy()]
    rand_t = pool_t[rng.integers(0, len(pool_t), 6000)]
    rc = epoch_curves(rate, rand_t, args.before_h, args.after_h)
    rc = rc[np.isfinite(rc).any(axis=1)]
    rw = window_means(rc, hours, *args.window)
    rw = rw[np.isfinite(rw)]
    thr = -args.dip_pct / 100
    chance_dip = float(np.mean(rw < thr))
    g["window_mean"] = window_means(curves, hours, *args.window)

    rows, plot = [], {}
    for name, m in sets.items():
        c = curves[m.to_numpy()]
        k = len(c)
        med = epoch_median(c)
        lo, hi = boot_band(c, args.n_boot, rng)
        w = window_means(c, hours, *args.window)
        stat = float(np.nanmedian(w)) if np.isfinite(w).any() else np.nan
        draws = np.array([np.nanmedian(rw[rng.integers(0, len(rw), k)]) for _ in range(args.n_random)]) if k else np.array([np.nan])
        bmed = [np.nanmedian(w[rng.integers(0, k, k)]) for _ in range(args.n_boot)] if k else [np.nan]
        wf = w[np.isfinite(w)]
        n_dip = int(np.sum(wf < thr))
        dip_draws = np.array([np.sum(rw[rng.integers(0, len(rw), len(wf))] < thr) for _ in range(args.n_random)])
        cmeds = np.array([epoch_median(rc[rng.integers(0, len(rc), k)]) for _ in range(min(args.n_random, 200))]) if k >= 3 else None
        plot[name] = (med, lo, hi, cmeds)
        rows.append({"events": name, "n_groups": k, "window_h": f"{args.window[0]:g}-{args.window[1]:g}",
                     "median_rel_rate_pct": 100 * stat,
                     "ci95_lo_pct": 100 * float(np.nanpercentile(bmed, 2.5)), "ci95_hi_pct": 100 * float(np.nanpercentile(bmed, 97.5)),
                     "chance_median_pct": 100 * float(np.nanmedian(draws)),
                     "chance_p05_pct": 100 * float(np.nanpercentile(draws, 5)), "chance_p95_pct": 100 * float(np.nanpercentile(draws, 95)),
                     "p_decrease": float((1 + np.sum(draws <= stat)) / (1 + len(draws))) if np.isfinite(stat) else np.nan,
                     "n_dip": n_dip, "n_valid": len(wf), "chance_n_dip": chance_dip * len(wf),
                     "p_dip": float((1 + np.sum(dip_draws >= n_dip)) / (1 + len(dip_draws))) if len(wf) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(tab / "superposed_epoch.csv", index=False, float_format="%.3f")
    print(f"{len(g)} groups of predictions in scope ({int(g['usable'].sum())} with a pre-level), "
          f"{int((g['usable'] & g['with_fd'] & g['impact_type'].eq('Impact')).sum())} Impact groups with a detected FD "
          f"within +-{args.tol_h:g} h ({', '.join(Path(f).stem.replace('candidates_', '') for f in args.catalogues)})")
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\ndip = window mean below -{args.dip_pct:g} % ({100 * chance_dip:.1f} % of the random times)")
    d = g[sets["Impact, without a detected FD"] & (g["window_mean"] < thr)].sort_values("time")
    if len(d):
        d = d.assign(window_mean_pct=100 * d["window_mean"],
                     candidate=np.where(np.abs(d["nearest_lag_h"]) <= 72, "within +-72 h (timing)", "none (below threshold?)"))
        print("Impact without a detected FD, dipping events (nearest candidate lag = onset - predicted time):")
        print(d[["time", "n_predictions", "window_mean_pct", "nearest_lag_h", "candidate"]]
              .to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = hours / 24
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colours = {"Impact": "#c0392b", "Minor Impact": "#e67e22", "Glancing Blow": "#2471a3",
               "Impact, with a detected FD": "#c0392b", "Impact, without a detected FD": "#7d3c98"}
    smooth = lambda v: pd.Series(v).rolling(6, center=True, min_periods=3).mean().to_numpy()  # noqa: E731
    for ax, names in zip(axs, (TYPES, ["Impact, with a detected FD", "Impact, without a detected FD"])):
        ref = names[0] if ax is axs[0] else names[1]
        cm = plot[ref][3]
        if cm is not None:
            with np.errstate(all="ignore"):
                ax.fill_between(x, 100 * smooth(np.nanpercentile(cm, 5, axis=0)), 100 * smooth(np.nanpercentile(cm, 95, axis=0)),
                                color="0.85", lw=0, label=f"chance, 5-95 % ({len(curves[sets[ref].to_numpy()])} random times)")
        for nm in names:
            med, lo, hi, _ = plot[nm]
            n = int(sets[nm].sum())
            ax.fill_between(x, 100 * smooth(lo), 100 * smooth(hi), color=colours[nm], alpha=0.15, lw=0)
            ax.plot(x, 100 * smooth(med), color=colours[nm], lw=1.8, label=f"{nm} (n = {n})")
        ax.axvline(0, color="0.3", lw=0.8, ls="--")
        ax.axhline(0, color="0.3", lw=0.6)
        ax.axvspan(args.window[0] / 24, args.window[1] / 24, color="0.5", alpha=0.08, lw=0)
        ax.set_xlabel("days from the NASA predicted arrival")
        ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    axs[0].set_ylabel("gcr rate relative to the 72 h before (%)")
    axs[0].set_title("Median by prediction type", fontsize=10)
    axs[1].set_title("Impact predictions: with / without a detected FD", fontsize=10)
    fig.tight_layout()
    fdir = path(cfg, "report_figures_dir")
    fdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"superposed_epoch.{ext}", dpi=150)
    print(f"\n-> {tab / 'superposed_epoch.csv'}\n-> {fdir / 'superposed_epoch.png'} (.pdf)")


if __name__ == "__main__":
    main()
