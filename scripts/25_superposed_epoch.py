"""Step 25: superposed epoch analysis of the gcr rate around the NASA predicted arrivals at JUICE (NOTES §6.4).

Question: only ~1/3 of the Impact predictions have a detected FD near them. For the others, either (A) a small FD
is there but below the detection limit, or (B) there is no FD at JUICE. One event cannot tell; the average over
many events can: the noise averages out, a decrease that follows every arrival stays.

Events = groups of predictions (config evaluation.nasa.group_span_h, as scripts/05_nasa_comparison.py), reference
time = earliest prediction of the strongest type of the group. For each event, x(tau) = rate(t + tau) / level - 1,
level = median of the 72 h before t without SEP-flag hours; gaps and sep_gcr hours left out after t
(--strict-sep: every SEP flag). Curves = median (and mean) over the events, per impact type, and for the Impact
events with / without an onset of a catalogue within +-T (config evaluation.epoch.split_catalogues, split_tol_h).
W = mean of the curve from +12 h to +48 h; 95 % interval by bootstrap over the events; chance level from the same
construction on the event list shifted by +-7 to 60 days (keeps the clustering) and on uniform random times.
The detectors never see NASA: this script only reads the predictions and the catalogues.

Usage (from the repo root):
    python scripts/25_superposed_epoch.py [--strict-sep] [--no-figure]
Input : data/interim/radem_psa_hourly.parquet, the NASA lists in data/raw/nasa/, the catalogues of config
        evaluation.epoch.split_catalogues (missing ones are skipped)
Output: results/tables/superposed_epoch_summary.csv  one row per set of events: number of events, W (median and
                                                     mean curve) with bootstrap 95 % interval, chance band of W
                                                     (shifted lists) and one-sided p-values (shifted, uniform)
        results/tables/superposed_epoch_curves.csv   curves (median, quartiles, mean, chance band) per set and lag
        results/figures/superposed_epoch.{png,pdf}    (unless --no-figure)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import epoch as ep  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

TYPES = ["Impact", "Minor Impact", "Glancing Blow"]
SEP_FLAGS = ["sep_flag", "sep_gcr", "sep_tail"]
# categorical slots 1-3 of the reference palette (dataviz skill, validated all-pairs in light and dark mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#1f1f1f", "#5f5f5f", "#e6e6e6", "#d9d9d9"
SMOOTH_H = 6   # running mean of the curves for the figure (the null band is computed on the same smoothed curves)


def smooth(a: np.ndarray, k: int = SMOOTH_H) -> np.ndarray:
    """Centred running mean over k lags along the last axis (NaN-aware, at least k // 2 + 1 values)."""
    a2 = np.atleast_2d(a)
    out = pd.DataFrame(a2.T).rolling(k, center=True, min_periods=k // 2 + 1).mean().to_numpy().T
    return out if np.ndim(a) == 2 else out[0]


def short(name: str) -> str:
    """Set names for the figure: 'Impact with B1_gcr' -> 'Impact, with FD (B1)'."""
    for key, lab in (("B1_gcr", "B1"), ("M1_", "M1")):
        if key in name:
            kind = "without" if " without " in name else "with"
            return f"Impact, {kind} FD ({lab})"
    return name


def flags(h: pd.DataFrame, cols) -> np.ndarray:
    """Union of the flag columns present in h (missing columns and NaN count as False)."""
    m = np.zeros(len(h), dtype=bool)
    for c in cols:
        if c in h:
            m |= h[c].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return m


def analyse(name, times, rate, mk, ec, offsets, start, end, rng):
    """Curves, W, bootstrap and the two nulls for one set of reference times."""
    X, lags = ep.epoch_matrix(rate, times, **mk)
    win = tuple(ec["window_h"])
    row = {"set": name, "n_events": len(times), "n_with_level": int(np.isfinite(X).any(axis=1).sum())}
    curves = {"lag_h": lags}
    for st in ("median", "mean"):
        c = ep.superposed_curve(X, st, ec["min_frac"])
        curves[st] = c["center"].to_numpy()
        if st == "median":
            curves["q25"], curves["q75"], curves["n_valid"] = c["q25"].to_numpy(), c["q75"].to_numpy(), c["n_valid"]
        w = ep.window_statistic(X, lags, win, st, ec["min_frac"])
        boot = ep.bootstrap_window(X, lags, win, st, ec["n_boot"], rng)
        row.update({f"W_{st}": w, f"W_{st}_lo95": np.nanpercentile(boot, 2.5),
                    f"W_{st}_hi95": np.nanpercentile(boot, 97.5)})
    nulls = {"shift": ep.null_distribution(rate, times, offsets_h=offsets, start=start, end=end, window_h=win,
                                           stats=("median", "mean"), min_frac=ec["min_frac"], **mk),
             "uniform": ep.null_distribution(rate, times, n_uniform=ec["n_uniform"], start=start, end=end,
                                             window_h=win, stats=("median", "mean"), min_frac=ec["min_frac"],
                                             rng=rng, **mk)}
    for st in ("median", "mean"):
        for nm, d in nulls.items():
            row[f"p_{nm}_{st}"] = ep.p_lower(row[f"W_{st}"], d[st][1])
        wn = nulls["shift"][st][1]
        row.update({f"null_W_{st}_p05": np.nanpercentile(wn, 5), f"null_W_{st}_p50": np.nanpercentile(wn, 50),
                    f"null_W_{st}_p95": np.nanpercentile(wn, 95)})
    band = nulls["shift"]["median"][0]
    curves["null_p05"], curves["null_p95"] = np.nanpercentile(band, 5, axis=0), np.nanpercentile(band, 95, axis=0)
    sb = smooth(band)
    curves[f"median_{SMOOTH_H}h"] = smooth(curves["median"])
    curves[f"null_{SMOOTH_H}h_p05"] = np.nanpercentile(sb, 5, axis=0)
    curves[f"null_{SMOOTH_H}h_p95"] = np.nanpercentile(sb, 95, axis=0)
    curves = pd.DataFrame(curves)
    curves.insert(0, "set", name)
    return row, curves


CURVE_COLS = (f"median_{SMOOTH_H}h", f"null_{SMOOTH_H}h_p05", f"null_{SMOOTH_H}h_p95")   # smoothed median, chance band


def curves_ylim(curves: pd.DataFrame, names) -> float:
    """Symmetric y limit (%) of the curve panels of the sets `names`."""
    c = curves[curves["set"].isin(names)]
    return np.nanmax(np.abs(c[list(CURVE_COLS)].to_numpy())) * 100 * 1.15


def frame(ax, title: str, ymax: float, window_h) -> None:
    """Axes of a curve panel: zero lines, window of the statistic W shaded, -3 ... +7 days."""
    lo, hi = window_h
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.axvspan(lo / 24, hi / 24, color="#f3f3f3", zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(-ymax, ymax)
    ax.set_xlim(-3, 7)
    ax.set_xticks(range(-3, 8))
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("days from the predicted arrival")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def type_panels(axes, curves: pd.DataFrame, summ: pd.DataFrame, ec) -> None:
    """Top row: median curve of each impact type against the chance band."""
    med, n05, n95 = CURVE_COLS
    y_top = curves_ylim(curves, TYPES)
    for ax, ty in zip(axes, TYPES):
        c = curves[curves["set"] == ty]
        n = int(summ.loc[summ["set"] == ty, "n_with_level"].iloc[0])
        frame(ax, f"{ty}: {n} events", y_top, ec["window_h"])
        d = c["lag_h"] / 24
        ax.fill_between(d, c[n05] * 100, c[n95] * 100, color=BAND, lw=0, label="chance (shifted lists, 5–95 %)")
        ax.plot(d, c[med] * 100, color=BLUE, lw=2, label="median of the events")
    axes[0].set_ylabel(f"gcr rate vs level before the arrival (%, {SMOOTH_H} h mean)")
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)


def split_panels(axes, curves: pd.DataFrame, summ: pd.DataFrame, split_names, ec) -> None:
    """Bottom row, first two panels: Impact events with / without a detected FD (unused panels hidden)."""
    med, n05, n95 = CURVE_COLS
    y_bot = curves_ylim(curves, [s for pair in split_names for s in pair])
    for ax, (s_with, s_without) in zip(axes[:2], split_names):
        cw, co = curves[curves["set"] == s_with], curves[curves["set"] == s_without]
        nw = int(summ.loc[summ["set"] == s_with, "n_with_level"].iloc[0])
        no = int(summ.loc[summ["set"] == s_without, "n_with_level"].iloc[0])
        lab = short(s_with).split("(")[1].rstrip(")")
        frame(ax, f"Impact, split by {lab} (onset within ±{ec['split_tol_h'][0]} h)", y_bot, ec["window_h"])
        d = co["lag_h"] / 24
        ax.fill_between(d, co[n05] * 100, co[n95] * 100, color=BAND, lw=0, label="chance for 'without' (5–95 %)")
        ax.plot(cw["lag_h"] / 24, cw[med] * 100, color=BLUE, lw=2, label=f"with a detected FD: {nw}")
        ax.plot(d, co[med] * 100, color=ORANGE, lw=2, label=f"without: {no}")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel(f"gcr rate vs level before the arrival (%, {SMOOTH_H} h mean)")
    for ax in axes[len(split_names):2]:
        ax.set_visible(False)


def w_panel(ax, summ: pd.DataFrame, split_names, ec) -> None:
    """Bottom right: statistic W of every set with its bootstrap interval, against the chance interval."""
    lo, hi = ec["window_h"]
    rows = summ[summ["set"].isin(TYPES + [s for pair in split_names for s in pair])].iloc[::-1]
    y = np.arange(len(rows))
    ax.barh(y, (rows["null_W_median_p95"] - rows["null_W_median_p05"]) * 100, left=rows["null_W_median_p05"] * 100,
            height=0.55, color=BAND, label="chance (5–95 %)")
    ax.errorbar(rows["W_median"] * 100, y, xerr=[(rows["W_median"] - rows["W_median_lo95"]) * 100,
                                                 (rows["W_median_hi95"] - rows["W_median"]) * 100],
                fmt="o", ms=5, color=INK, ecolor=INK2, elinewidth=1.2, capsize=0, label="W, 95 % interval")
    ax.set_yticks(y, [f"{short(s)}  p={p:.3f}" for s, p in zip(rows["set"], rows["p_shift_median"])], fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel(f"W: median curve averaged over +{lo}…+{hi} h (%)")
    ax.set_title("W per set of events", fontsize=10, loc="left")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot(curves: pd.DataFrame, summ: pd.DataFrame, split_names, ec, out_base: Path, subtitle: str):
    """Figure of the superposed epoch analysis: curves per impact type and with / without a detected FD against
    the chance band of the shifted prediction lists, and the window statistic W with its bootstrap interval.

    Args:
        curves, summ: curve and summary tables of `analyse`; split_names: sets with / without a detected FD.
        ec: config evaluation.superposed_epoch; out_base: output path without extension; subtitle: figure note.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(13, 7.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1)          # rows laid out independently (long labels of the W panel)
    axes = np.array([top.subplots(1, 3), bottom.subplots(1, 3, width_ratios=[1, 1, 1.15])])
    type_panels(axes[0], curves, summ, ec)
    split_panels(axes[1], curves, summ, split_names, ec)
    w_panel(axes[1, 2], summ, split_names, ec)
    fig.suptitle("Superposed epoch analysis of the RADEM gcr rate around the NASA predicted arrivals at JUICE"
                 + (f" ({subtitle})" if subtitle else ""), fontsize=11, x=0.01, ha="left")
    save_figure(fig, out_base, dpi=150)


def main():
    """Superposed epoch analysis of every set of predictions, tables and (unless --no-figure) figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sep", action="store_true", help="also leave out the sep_flag / sep_tail hours after t")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    ev, ec = cfg["evaluation"]["nasa"], cfg["evaluation"]["epoch"]
    tables = path(cfg, "tables_dir")
    per = cfg["period"]
    start = pd.Timestamp(per["start"], tz="UTC")
    end = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")

    h = pd.read_parquet(path(cfg, "psa_hourly")).asfreq("1h")
    rate = h["gcr_counts"] / h["n_valid_gcr"].where(h["n_valid_gcr"] > 0)
    level_mask = flags(h, SEP_FLAGS)
    post_mask = flags(h, SEP_FLAGS if args.strict_sep else ["sep_gcr"])
    mk = {"pre_h": ec["pre_h"], "post_h": ec["post_h"], "level_mask": level_mask, "post_mask": post_mask,
          "min_level_h": ec["min_level_h"]}

    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa.predicted_impact_time >= start) & (nasa.predicted_impact_time < end)]
    events = ep.group_epochs(nasa, ev["group_span_h"], ev["group_rule"])
    print(f"{len(nasa)} predictions in {per['start']} -> {per['end']}, {len(events)} groups: "
          + ", ".join(f"{t} {int((events['impact_type'] == t).sum())}" for t in TYPES))

    rng = np.random.default_rng(ev["seed"])
    d0, d1 = ev["null_shift_d"]
    offsets = rng.uniform(d0 * 24, d1 * 24, ev["null_shifts"]) * rng.choice([-1, 1], ev["null_shifts"])

    sets = [(t, events.loc[events["impact_type"] == t, "epoch"]) for t in TYPES] + [("all", events["epoch"])]
    imp = events.loc[events["impact_type"] == "Impact", "epoch"]
    split_names = []
    for f in ec["split_catalogues"]:
        p = Path(f) if Path(f).is_absolute() else REPO_ROOT / f
        if not p.exists():
            print(f"  {f} not found: split skipped")
            continue
        cat = p.stem.removeprefix("candidates_")
        on = pd.to_datetime(pd.read_csv(p)["onset"], utc=True, format="ISO8601")
        for k, tol in enumerate(ec["split_tol_h"]):
            near = ep.with_onset_near(imp, on, tol)
            suffix = "" if k == 0 else f" (±{tol} h)"
            s_with, s_without = f"Impact with {cat}{suffix}", f"Impact without {cat}{suffix}"
            sets += [(s_with, imp[near]), (s_without, imp[~near])]
            if k == 0:
                split_names.append((s_with, s_without))
                print(f"  split by {cat} within ±{tol} h: {int(near.sum())} with, {int((~near).sum())} without")

    rows, curves = [], []
    for name, times in sets:
        row, c = analyse(name, pd.DatetimeIndex(times), rate, mk, ec, offsets, start, end, rng)
        rows.append(row)
        curves.append(c)
    summ = pd.DataFrame(rows)
    curves = pd.concat(curves, ignore_index=True)
    tag = "_strict_sep" if args.strict_sep else ""
    summ.to_csv(tables / f"superposed_epoch_summary{tag}.csv", index=False, float_format="%.5f")
    curves.to_csv(tables / f"superposed_epoch_curves{tag}.csv", index=False, float_format="%.5f")

    show = summ[["set", "n_with_level", "W_median", "W_median_lo95", "W_median_hi95", "null_W_median_p05",
                 "null_W_median_p95", "p_shift_median", "p_uniform_median", "W_mean", "p_shift_mean"]].copy()
    for c in show.columns[2:]:
        if c.startswith(("W_", "null_")):
            show[c] = (show[c] * 100).round(2)
    print(f"\nW = mean of the curve in [+{ec['window_h'][0]}, +{ec['window_h'][1]}) h, in % (median curve unless "
          "stated); chance = shifted lists 5-95 %; p one-sided (decrease)")
    print(show.to_string(index=False))
    if not args.no_figure:
        out = path(cfg, "figures_dir") / f"superposed_epoch{tag}"
        sub = "SEP-flag hours left out after the arrival" if args.strict_sep else ""
        plot(curves, summ, split_names, ec, out, sub)
        print(f"Figure: {out}.png/.pdf")
    print(f"Saved {tables / f'superposed_epoch_summary{tag}.csv'} and _curves ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
