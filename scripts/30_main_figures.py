"""Step 30: the main figures, drawn at their printed size (two-column page: 3.5 in / 7.16 in wide).

Only reads outputs of earlier steps; nothing is recomputed, so every number in a figure is also in a table.

Figures (config `figures`):
  fig_overview   (a) gcr and ch8 relative to their causal baseline over the whole scope, gold-set events and NASA
                 Impact predictions; (b) one FD in detail: SEP channel, gcr around the onset, onsets of the
                 annotators and of the detectors, NASA arrival
                 <- data/interim/radem_psa_hourly.parquet (script 01), gold set (script 18), NASA lists,
                    catalogues of config figures.event_catalogues (scripts 02, 12, 20)
  fig_detectors  detectors at the same number of candidates: synthetic recall by depth, gold-set recall and
                 precision, NASA Impact predictions confirmed vs chance
                 <- results/tables/summary_comparison.csv (script 21)
  fig_epoch      superposed epoch of gcr around the NASA Impact predictions, with / without a detected FD
                 <- results/tables/superposed_epoch_curves.csv (script 25)

Usage (from the repo root):
    python scripts/30_main_figures.py [--only overview detectors epoch]
Output: results/figures/main/fig_<name>.{pdf,png} (config paths.figures_main_dir)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

COL_W, PAGE_W = 3.5, 7.16       # column and page width of a two-column page (in)
SIZES = (8, 7, 6.5)             # base (labels, titles), legend / annotation, ticks (pt)
GREY, BAND = "#6b6b6b", "#dcdcdc"
LEVELS = {"certain": "v", "probable": "v"}


def apply_style() -> None:
    """Matplotlib settings shared by all main figures (sizes in print, open frame, no grid)."""
    base, small, tick = SIZES
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base, "legend.fontsize": small,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0, "legend.frameon": False,
        "legend.handlelength": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def letter(ax, s: str, dx: float = -0.12, dy: float = 1.03) -> None:
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=SIZES[0] + 1, va="bottom", ha="right")


def detectors(rc: dict) -> pd.DataFrame:
    """Detector table of the main figures: key, label, colour, marker, catalogue name (config figures.detectors)."""
    return pd.DataFrame([{"key": k, **v} for k, v in rc["detectors"].items()])


def masked_rel(h: pd.DataFrame, ch: str, mask_cols, bin_h: int) -> pd.Series:
    """x_rel of a channel (causal baseline) in % on bin_h-hour means, SEP-contaminated hours left out."""
    x = h[f"{ch}_xrel"].astype(float).copy()
    for c in mask_cols:
        x[h[c].astype("boolean").fillna(False).to_numpy(dtype=bool)] = np.nan
    return 100 * x.resample(f"{bin_h}h").mean().where(x.resample(f"{bin_h}h").count() >= bin_h // 2)


def onsets(file: Path) -> pd.Series:
    """Onset times of a catalogue (column onset, UTC)."""
    return pd.to_datetime(pd.read_csv(file)["onset"], utc=True, format="ISO8601")


def overview_panel(ax, h, gold, impacts, rc, period) -> None:
    """(a) the whole scope: ch8 and gcr relative to their baseline, gold events, NASA Impact predictions."""
    mask = rc["sep_mask"]
    t0, t1 = period
    for ch, col, lw in (("ch8", BAND, 0.5), ("gcr", "#1f4e79", 0.6)):
        x = masked_rel(h, ch, mask, rc["overview_bin_h"]).loc[t0:t1]
        ax.plot(x.index, x.to_numpy(), color=col, lw=lw)
    ax.axhline(0, color=GREY, lw=0.5)
    ylo, yhi = rc["overview_ylim"]
    ax.set_ylim(ylo, yhi)
    g = gold[gold["level"].isin(["certain", "probable"])]
    ax.plot(g["onset"], np.full(len(g), yhi - 1.2), "v", ms=3.5, color="black", lw=0,
            )
    ax.plot(impacts, np.full(len(impacts), ylo + 1.0), "|", ms=4, mew=0.7, color="#c05000", lw=0)
    ax.set_xlim(t0 - pd.Timedelta(days=3), t1 + pd.Timedelta(days=3))
    ax.set_ylabel("rate vs causal baseline (%)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.set_title("Whole period (6 h means, SEP hours removed)")


def event_panels(ax_sep, ax_gcr, h, gold, impacts, dets, rc) -> None:
    """(b) one FD: ch1 (SEP) on top, gcr relative to the pre-onset level below, with every onset marked."""
    ev = rc["event"]
    t_on = pd.Timestamp(ev["onset"], tz="UTC")
    lo, hi = t_on - pd.Timedelta(days=ev["before_d"]), t_on + pd.Timedelta(days=ev["after_d"])
    w = h.loc[lo:hi]
    days = (w.index - t_on) / pd.Timedelta("1D")
    ax_sep.semilogy(days, 60 * w["ch1_rate"], color="#7a5195", lw=0.7)
    ax_sep.set_ylabel("ch1 (h$^{-1}$)")
    ax_sep.set_yticks([1e2, 1e4])
    ax_sep.minorticks_off()
    ax_sep.tick_params(labelbottom=False)
    rate = w["gcr_rate"].astype(float)
    pre = rate[(w.index < t_on) & (w.index >= t_on - pd.Timedelta(hours=72))]
    pre_flags = w.loc[pre.index, rc["sep_mask"] + ["sep_flag"]].astype("boolean").fillna(False).any(axis=1)
    level = pre[~pre_flags.to_numpy(dtype=bool)].median()
    rel = 100 * (rate / level - 1)
    contaminated = w[rc["sep_mask"]].astype("boolean").fillna(False).any(axis=1).to_numpy(dtype=bool)
    rel_ok = rel.where(~contaminated)
    ax_gcr.plot(days, rel_ok, color=BAND, lw=0.5)
    ax_gcr.plot(days, rel_ok.rolling(6, center=True, min_periods=3).mean(), color="#1f4e79", lw=1.0)
    ax_gcr.axhline(0, color=GREY, lw=0.5)
    ax_gcr.set_ylim(*ev["ylim"])
    top = ev["ylim"][1]
    for _, d in dets.iterrows():
        if not d.get("event_marker", False):
            continue
        on = onsets(REPO_ROOT / d["catalogue"])
        on = on[(on >= lo) & (on <= hi)]
        ax_gcr.plot((on - t_on) / pd.Timedelta("1D"), np.full(len(on), top - 1.0), d["marker"], color=d["color"],
                    ms=4, mec="white", mew=0.4, lw=0)
    for ax in (ax_sep, ax_gcr):
        ax.axvline(0, color="black", lw=0.8)
        for t in impacts[(impacts >= lo) & (impacts <= hi)]:
            ax.axvline((t - t_on) / pd.Timedelta("1D"), color="#c05000", lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(-ev["before_d"], ev["after_d"])
    ax_gcr.set_xlabel(f"days from the annotators' onset ({t_on:%d %b %Y})")
    ax_gcr.set_ylabel("gcr vs pre-onset level (%)")
    ax_sep.set_title(ev["title"])


def fig_overview(cfg: dict):
    """Figure 1 (page width): the data and one FD."""
    rc = cfg["figures"]
    h = pd.read_parquet(path(cfg, "psa_hourly")).asfreq("1h")
    period = (pd.Timestamp(cfg["period"]["start"], tz="UTC"), pd.Timestamp(cfg["period"]["end"], tz="UTC"))
    gold = pd.read_csv(REPO_ROOT / cfg["figures"]["gold_events"])
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True, format="ISO8601")
    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    imp = pd.DatetimeIndex(nasa.loc[nasa["impact_type"] == "Impact", "predicted_impact_time"].sort_values().unique())
    imp = imp[(imp >= period[0]) & (imp <= period[1] + pd.Timedelta("1D"))]
    fig = plt.figure(figsize=(PAGE_W, 2.65))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[1, 2.0], wspace=0.34, hspace=0.2)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_s, ax_g = fig.add_subplot(gs[0, 1]), None
    ax_g = fig.add_subplot(gs[1, 1], sharex=ax_s)
    overview_panel(ax_a, h, gold, imp, rc, period)
    event_panels(ax_s, ax_g, h, gold, imp, detectors(rc), rc)
    letter(ax_a, "a", dx=-0.07)
    letter(ax_s, "b", dx=-0.2, dy=1.08)
    fig.align_ylabels([ax_s, ax_g])
    handles = [Line2D([], [], color=BAND, lw=1.2, label="ch8 alone"),
               Line2D([], [], color="#1f4e79", lw=1.2, label="combined channel gcr"),
               Line2D([], [], marker="v", color="black", lw=0, ms=4, label="gold-set FD (certain / probable)"),
               Line2D([], [], color="#c05000", lw=0.8, ls=(0, (3, 2)), label="NASA Impact arrival"),
               Line2D([], [], color="black", lw=0.8, label="annotators' onset")]
    handles += [Line2D([], [], color=d["color"], marker=d["marker"], lw=0, ms=4, label=f"{d['key']} onset")
                for _, d in detectors(rc).iterrows() if d.get("event_marker", False)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4,
               handletextpad=0.3, columnspacing=0.9)
    return fig


def fig_detectors(cfg: dict):
    """Figure 2 (page width): every detector at the same number of candidates on the real series."""
    rc = cfg["figures"]
    dets = detectors(rc)
    s = pd.read_csv(path(cfg, "tables_dir") / "summary_comparison.csv").set_index("detector")
    missing = [n for n in dets["summary_row"] if n not in s.index]
    if missing:
        raise SystemExit(f"rows missing in summary_comparison.csv: {missing} (run scripts 19-21)")
    s = s.loc[dets["summary_row"]]
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.05), gridspec_kw={"width_ratios": [1.2, 1, 1], "wspace": 0.38})
    # (a) synthetic recall by depth
    bins = rc["depth_bins"]
    ax = axs[0]
    for (_, d), (_, r) in zip(dets.iterrows(), s.iterrows()):
        y = [r[f"syn_recall_{b}"] for b in bins]
        # open markers and dashed lines only for the other injections (script 11), not the held-out windows
        held_out = "held-out" in str(r["synthetic_source"])
        ax.plot(range(len(bins)), y, marker=d["marker"], color=d["color"], ms=4 if d["key"] != "M1" else 5,
                lw=1.4 if d["key"] == "M1" else 0.9, ls="-" if held_out else (0, (3, 2)),
                mfc=d["color"] if held_out else "white", label=d["key"])
    ax.set_xticks(range(len(bins)), [b.replace("%", " %") for b in bins])
    ax.set_xlabel("depth of the injected FD")
    ax.set_ylabel("recall on synthetic FDs")
    ax.set_ylim(0, 1)
    ax.margins(x=0.08)
    ax.set_title("Detection limit (synthetic)")
    ax.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
    # (b) gold set: recall on certain + probable FDs and strict precision, 95 % bootstrap intervals
    ax = axs[1]
    ypos = np.arange(len(dets))[::-1]
    for y, (_, d), (_, r) in zip(ypos, dets.iterrows(), s.iterrows()):
        rec, plo, phi = r["gold_recall_probable+"], r["gold_recall_probable+_lo"], r["gold_recall_probable+_hi"]
        pre, qlo, qhi = r["gold_precision_strict"], r["gold_precision_strict_lo"], r["gold_precision_strict_hi"]
        ax.errorbar(rec, y + 0.15, xerr=[[rec - plo], [phi - rec]], fmt="o", color=d["color"], ms=4, lw=0.8,
                    capsize=0)
        ax.errorbar(pre, y - 0.15, xerr=[[pre - qlo], [qhi - pre]], fmt="s", color=d["color"], mfc="white",
                    ms=3.5, lw=0.8, capsize=0)
    ax.set_yticks(ypos, dets["key"])
    ax.set_ylim(-1.2, len(dets) - 0.5)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("fraction (95 % interval)")
    ax.set_title("Expert gold set (real data)")
    ax.legend(handles=[Line2D([], [], marker="o", color=GREY, lw=0, ms=4, label="recall"),
                       Line2D([], [], marker="s", color=GREY, mfc="white", lw=0, ms=3.5, label="precision")],
              loc="lower right", ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    # (c) NASA Impact predictions confirmed within +-24 h vs chance
    ax = axs[2]
    for y, (_, d), (_, r) in zip(ypos, dets.iterrows(), s.iterrows()):
        ax.plot([r["nasa_impact_chance"], r["nasa_impact_frac"]], [y, y], color=BAND, lw=1.5, zorder=1)
        ax.plot(r["nasa_impact_chance"], y, "|", color=GREY, ms=7, mew=1.2, zorder=2)
        ax.plot(r["nasa_impact_frac"], y, d["marker"], color=d["color"], ms=4.5, zorder=3)
        ax.text(r["nasa_impact_frac"] + 0.02, y, r["nasa_impact_confirmed"], va="center", fontsize=SIZES[2],
                color=GREY)
    ax.set_yticks(ypos, dets["key"])
    ax.set_ylim(-1.2, len(dets) - 0.5)
    ax.set_xlim(0, 0.45)
    ax.set_xlabel("Impact predictions with an FD (±24 h)")
    ax.set_title("NASA predictions vs chance")
    ax.legend(handles=[Line2D([], [], marker="|", color=GREY, lw=0, ms=7, mew=1.2, label="chance (shifted lists)")],
              loc="lower right", handletextpad=0.3, borderaxespad=0.1)
    for ax, l in zip(axs, "abc"):
        letter(ax, l, dx=-0.17 if l == "a" else -0.12)
    return fig


def fig_epoch(cfg: dict):
    """Figure 3 (column width): average gcr profile after the NASA Impact predictions."""
    rc = cfg["figures"]["epoch"]
    c = pd.read_csv(path(cfg, "tables_dir") / "superposed_epoch_curves.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    w0, w1 = cfg["evaluation"]["epoch"]["window_h"]
    ax.axvspan(w0 / 24, w1 / 24, color="#f2f2f2", lw=0, zorder=0)
    ref = c[c["set"] == rc["band_set"]]
    ax.fill_between(ref["lag_h"] / 24, 100 * ref["null_6h_p05"], 100 * ref["null_6h_p95"], color=BAND, lw=0,
                    zorder=1, label="chance, 5–95 %")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.axvline(0, color=GREY, lw=0.5, ls=":")
    for name, (label, color) in rc["sets"].items():
        d = c[c["set"] == name]
        if d.empty:
            raise SystemExit(f"set '{name}' missing in superposed_epoch_curves.csv (run script 25)")
        ax.plot(d["lag_h"] / 24, 100 * d["median_6h"], color=color, lw=1.1, label=label, zorder=3)
    ax.set_xlim(-3, 7)
    ax.set_ylim(*rc["ylim"])
    ax.set_xlabel("days from the predicted arrival")
    ax.set_ylabel("gcr vs pre-arrival level (%)")
    ax.set_title("A decrease follows only the Impacts with a detected FD")
    ax.legend(loc="lower right", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
    return fig


FIGURES = {"overview": fig_overview, "detectors": fig_detectors, "epoch": fig_epoch}


def main():
    """Draw the requested main figures into results/figures/main (PDF + PNG)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = ap.parse_args()
    cfg = load_config()
    apply_style()
    out = path(cfg, "figures_main_dir")
    for name in args.only:
        save_figure(FIGURES[name](cfg), out / f"fig_{name}", dpi=400)
        print(f"-> {out / f'fig_{name}'}.{{pdf,png}}")


if __name__ == "__main__":
    main()
