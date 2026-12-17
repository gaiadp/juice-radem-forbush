"""Step 36: the case figures of the report appendix, drawn at their printed size.

Usage (from the repo root):
    python scripts/36_report_case_figures.py
Output: results/figures/main/fig_case_{m1,dec2024,punch}.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.text import Annotation  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import fd_profile  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402
from radem_fd.plotting import plot_fd_detail  # noqa: E402

SIZE = (6.8, 3.7)    # inches: 0.95 of the page width, so fonts keep their size in print
FONT = 8
PUNCH_ARRIVAL = pd.Timestamp("2025-09-01 10:00", tz="UTC")


def onset_near(file: Path, t0: pd.Timestamp, tol_h: float):
    """Onset of a catalogue closest to t0 within tol_h hours, or None."""
    on = pd.to_datetime(pd.read_csv(file)["onset"], utc=True, format="ISO8601")
    d = (on - t0).abs()
    return on.loc[d.idxmin()] if len(d) and d.min() <= pd.Timedelta(hours=tol_h) else None


def restyle(fig, extra_handles=()) -> None:
    """Print-size fonts, one NASA label per cluster of forecasts, three-column legend."""
    fig.set_size_inches(*SIZE)
    fig.suptitle("")
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    ax_sep, ax_gcr = fig.axes[:2]

    labels = sorted((t for t in ax_sep.texts if isinstance(t, Annotation)), key=lambda t: t.xy[0])
    clusters = []
    for t in labels:
        x = matplotlib.dates.date2num(t.xy[0])
        if clusters and x - clusters[-1][-1][0] < 0.6:
            clusters[-1].append((x, t))
        else:
            clusters.append([(x, t)])
    for group in clusters:
        types = sorted({k for _, t in group for k in t.get_text().replace("NASA ", "").split("+")})
        group[0][1].set_text("NASA " + "+".join(types))
        group[0][1].set_position((-10, -3))
        for _, t in group[1:]:
            t.remove()

    for t in ax_gcr.texts:
        t.set_text(t.get_text().lstrip("+-"))
        t.set_bbox({"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1})
        t.set_zorder(8)
    ax_sep.set_ylabel("SEP channels /\ntypical level")
    ax_gcr.set_ylabel("gcr vs 14-day baseline (%)")
    fig.align_ylabels([ax_sep, ax_gcr])
    for ax in (ax_sep, ax_gcr):
        ax.tick_params(labelsize=FONT - 0.5, which="both")
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontsize(FONT)

    old = fig.legends[0]
    handles = list(old.legend_handles) + list(extra_handles)
    old.remove()
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=FONT - 1,
               bbox_to_anchor=(0.5, 0.0), columnspacing=0.8, handlelength=1.6, handletextpad=0.4, labelspacing=0.3)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.985, bottom=0.27)


def main():
    cfg = load_config()
    h = pd.read_parquet(path(cfg, "psa_hourly")).asfreq("1h")
    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))[["predicted_impact_time", "impact_type"]]
    nasa["predicted_impact_time"] = pd.to_datetime(nasa["predicted_impact_time"], utc=True)
    b1 = REPO_ROOT / cfg["figures"]["detectors"]["B1"]["catalogue"]
    gold = REPO_ROOT / cfg["figures"]["gold_events"]
    fcfg, tol = cfg["final"], cfg["final"]["tol_h"]
    out = path(cfg, "figures_main_dir")

    for name, onset in (("m1", "2026-04-27 03:00"), ("dec2024", "2024-12-16 23:00")):
        t0 = pd.Timestamp(onset, tz="UTC")
        fore = nasa.assign(matched=((t0 - nasa["predicted_impact_time"]) / pd.Timedelta("1h")).abs() <= tol)
        others = {"B1": onset_near(b1, t0, tol), "Gold": onset_near(gold, t0, cfg["gold"]["match_tol_h"])}
        fig = plot_fd_detail(h, t0, fd_profile(h, t0), fore, others, before_d=fcfg["before_d"],
                             after_d=fcfg["after_d"], onset_label="M1 onset (this FD)")
        restyle(fig)
        fig.savefig(out / f"fig_case_{name}.pdf")
        plt.close(fig)

    arrival = nasa.loc[(nasa["impact_type"] == "Impact")
                       & nasa["predicted_impact_time"].dt.floor("D").eq(pd.Timestamp("2025-08-31", tz="UTC")),
                       "predicted_impact_time"].iloc[0]
    xr = h["gcr_xrel"].where(~h["sep_gcr"].astype(bool))
    smooth = xr.rolling(24, center=True, min_periods=18).mean()
    cross = smooth.loc[arrival:][smooth.loc[arrival:] <= -0.02].index[0]
    fore = nasa.assign(matched=nasa["predicted_impact_time"].eq(arrival))
    b1_on = pd.to_datetime(pd.read_csv(b1)["onset"], utc=True, format="ISO8601")
    later = b1_on[(b1_on > arrival) & (b1_on < arrival + pd.Timedelta("8D"))]
    prof = fd_profile(h, cross)
    first = smooth.loc[cross:cross + pd.Timedelta("3D")]    # first decrease only, not the later one of B1
    prof.update(depth=first.min() - prof["pre_level"], t_min=first.idxmin())
    fig = plot_fd_detail(h, cross, prof, fore, {"B1": later.iloc[0] if len(later) else None},
                         before_d=6, after_d=fcfg["after_d"],
                         onset_label="24 h mean 2 % below baseline (no FD)")
    for ax in fig.axes[:2]:
        ax.axvline(PUNCH_ARRIVAL, color="#c0143c", lw=1.4, zorder=5)
    restyle(fig, [matplotlib.lines.Line2D([], [], color="#c0143c", lw=1.4, label="PUNCH arrival (suggested)")])
    fig.savefig(out / "fig_case_punch.pdf")
    plt.close(fig)
    print(f"-> {out}/fig_case_*.pdf | 2 % crossing {cross}, NASA arrival {arrival}")


if __name__ == "__main__":
    main()
