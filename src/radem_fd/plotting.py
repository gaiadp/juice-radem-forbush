"""Standard plots (same layout as the tutors' quick-look: SEP channels on top, GCR channel below).

plot_event: old CSV pipeline (ch8 only), used by the notebooks 01 and 02.
plot_psa_event: PSA hourly table (any channel, SEP flags, B1 curve, NASA predictions), used by
scripts/04_plot_candidates.py.
plot_b2_event: same layout for a B2 candidate (phase-2 fit, phase-1 score), used by
scripts/04_plot_candidates.py --detector B2.
plot_m1_event: same layout for an M1 candidate (cross-fitted M1 score, B1 / B2 onsets nearby), used by
scripts/04_plot_candidates.py --detector M1.
plot_lag_histogram, plot_miss_histogram, plot_median_lags: FD onset - NASA predicted arrival of the matched /
missed groups of predictions and the median per catalogue, used by scripts/27_nasa_lag_distribution.py.
plot_fd_detail: one FD in detail for the tutors (SEP channels, gcr relative to its baseline, onsets of the
annotators and of the detectors, NASA forecasts), used by scripts/28_fd_details.py.
plot_insitu_check: solar wind at a spacecraft aligned with JUICE (field, speed, density, temperature) above the
RADEM SEP and GCR channels of JUICE, with the expected arrival window, used by scripts/31_other_instruments.py.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_event(hourly: pd.DataFrame, center: pd.Timestamp, days: float = 14,
               sep_cols=("ch1_rate", "ch2_rate"), gcr_col="ch8_rate", xrel_col="ch8_xrel",
               predicted: list[pd.Timestamp] | None = None, title: str = ""):
    """Quick-look of the tutors' CSV hourly table: (1) low-energy channels (SEP context), (2) ch8 rate, (3) % deviation
    from baseline.

    Args:
        hourly: hourly table (scripts/01_preprocess.py).
        center: centre of the window; days: half-width (days).
        sep_cols, gcr_col, xrel_col: columns of the three panels.
        predicted: NASA predicted times (red dotted lines).
        title: figure title (default: the centre time).
    Returns:
        The matplotlib figure.
    """
    w = hourly.loc[center - pd.Timedelta(days=days):center + pd.Timedelta(days=days)]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for c in sep_cols:
        if c in w:
            ax[0].semilogy(w.index, w[c], label=c)
    ax[0].set_ylabel("rate [cts/min]"); ax[0].legend()
    ax[1].plot(w.index, w[gcr_col], lw=0.8)
    if "ch8_baseline" in w:
        ax[1].plot(w.index, w["ch8_baseline"], "k--", lw=1, label="baseline")
        ax[1].legend()
    ax[1].set_ylabel(f"{gcr_col}")
    if xrel_col in w:
        ax[2].plot(w.index, 100 * w[xrel_col], lw=0.8)
        ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_ylabel("deviation [%]")
    for t in predicted or []:
        for a in ax:
            a.axvline(t, color="r", ls=":", lw=1)
    fig.suptitle(title or f"Event around {center:%Y-%m-%d %H:%M} UTC")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- PSA hourly table (NOTES §5, §7)
# Validated categorical palette (fixed order) and neutral tones.
_BLUE, _BLUE_LIGHT, _ORANGE = "#2a78d6", "#9ec5f4", "#eb6834"
_VIOLET, _RED, _GREEN = "#6250d6", "#e34948", "#008300"
_INK, _MUTED, _GRID, _SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
_SHADE_CONTEXT, _SHADE_GCR, _SHADE_GAP = "#ecebe6", "#f6dcdc", "#d6d5cf"
_TYPE_SHORT = {"Impact": "I", "Minor Impact": "MI", "Glancing Blow": "GB"}


def _spans(flag: pd.Series, step: pd.Timedelta = pd.Timedelta("1h")) -> list[tuple]:
    """Contiguous True intervals [start, end) of a boolean series on a regular grid."""
    f = flag.fillna(False).astype(bool)
    if not f.any():
        return []
    run = (f != f.shift()).cumsum()
    return [(g.index[0], g.index[-1] + step) for _, g in f[f].groupby(run[f])]


def _event_window(h: pd.DataFrame, t0: pd.Timestamp, before_d: float, after_d: float):
    t0 = pd.Timestamp(t0)
    a, b = t0 - pd.Timedelta(days=before_d), t0 + pd.Timedelta(days=after_d)
    return t0, a, b, h.loc[a - pd.Timedelta("1D"):b + pd.Timedelta("1D")]


def _new_figure():
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1.3], "hspace": 0.08})
    fig.patch.set_facecolor(_SURFACE)
    for x in ax:
        x.set_facecolor(_SURFACE)
        x.grid(axis="y", color=_GRID, lw=0.6)
        x.tick_params(colors=_MUTED, labelsize=8.5)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            x.spines[s].set_color(_MUTED)
    return fig, ax


def _shade_flags(ax, w: pd.DataFrame, channel: str):
    """sep_flag on panel 1; sep_gcr, sep_tail and no data on the other panels."""
    if "sep_flag" in w:
        for s0, s1 in _spans(w["sep_flag"]):
            ax[0].axvspan(s0, s1, color=_SHADE_CONTEXT, lw=0, zorder=0)
    for x in ax[1:]:
        if "sep_gcr" in w:
            for s0, s1 in _spans(w["sep_gcr"]):
                x.axvspan(s0, s1, color=_SHADE_GCR, lw=0, zorder=0)
        if "sep_tail" in w:
            for s0, s1 in _spans(w["sep_tail"]):
                x.axvspan(s0, s1, facecolor="none", edgecolor="#eda100", hatch="///", lw=0, alpha=0.6,
                          zorder=0)
        for s0, s1 in _spans(w[f"{channel}_rate"].isna()):
            x.axvspan(s0, s1, facecolor="none", edgecolor=_SHADE_GAP, hatch="xx", lw=0, zorder=0)


def _panel_sep_context(x, h: pd.DataFrame, w: pd.DataFrame):
    """(1) ch1 and hi2 relative to their typical level (median of the quiet hours of the table)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    quiet = (h["in_scope"].astype(bool) & ~h["sep_flag"].astype(bool)) if "sep_flag" in h else \
        pd.Series(True, index=h.index)
    for c, col, lab in [("ch1", _VIOLET, "ch1 (protons ~4–10 MeV)"), ("hi2", _RED, "hi2 (heavy ions)")]:
        if f"{c}_rate" in w:
            ref = h[f"{c}_rate"][quiet].median()
            r = (w[f"{c}_rate"] / ref).rolling(3, center=True, min_periods=1).mean()
            x.plot(r.index, r, color=col, lw=1.4, label=lab, zorder=3)
    x.set_yscale("log")
    y0lo, y0hi = x.get_ylim()
    x.set_ylim(min(y0lo, 0.5), max(y0hi, 3.0))   # quiet periods: flat around 1, readable ticks
    x.yaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
    x.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    x.yaxis.set_minor_formatter(NullFormatter())
    x.axhline(1, color=_MUTED, lw=0.8, zorder=1)
    x.set_ylabel("rate / typical level", color=_INK, fontsize=9)


def _panel_rate(x, w: pd.DataFrame, channel: str, a, b, baseline: bool = True, extra: list | None = None):
    """(2) hourly rate, 6 h rate (preprocessing.aggregate) and, if `baseline`, the causal baseline.
    y range from the hours not flagged sep_gcr (and the series in `extra`), so that the FD stays
    visible: the SEP peak is clipped here and visible in panel 1."""
    from . import preprocessing as pp
    x.plot(w.index, w[f"{channel}_rate"], color=_BLUE_LIGHT, lw=0.8, label="hourly rate", zorder=2)
    a6 = pp.aggregate(w, "6h", [channel])
    x.step(a6.index, a6[f"{channel}_rate"], where="post", color=_BLUE, lw=1.6, label="6 h rate", zorder=3)
    core = w[f"{channel}_rate"].loc[a:b]
    if "sep_gcr" in w:
        core = core[~w["sep_gcr"].loc[a:b].astype(bool)]
    vals = [core]
    if baseline and f"{channel}_baseline" in w:
        x.plot(w.index, w[f"{channel}_baseline"], color=_INK, lw=1.1, ls="--",
               label="baseline (median of previous 14 d)", zorder=4)
        vals.append(w[f"{channel}_baseline"].loc[a:b])
    vals += [e.loc[a:b] for e in extra or []]
    vals = pd.concat(vals)
    if vals.notna().any():
        vlo, vhi = float(vals.min()), float(vals.max())
        pad = 0.08 * max(vhi - vlo, 0.02 * vhi)
        x.set_ylim(vlo - pad, vhi + 2 * pad)
    x.set_ylabel(f"{channel} [counts/min]", color=_INK, fontsize=9)


def _mark_predictions(ax, predictions: pd.DataFrame | None, a, b):
    """NASA predictions as dashed lines, with the ±24 h tolerance as a bar at the bottom of panel 3."""
    if predictions is None or not len(predictions):
        return
    ymax0 = ax[0].get_ylim()[1]
    y2lo, y2hi = ax[2].get_ylim()
    ybar = y2lo + 0.04 * (y2hi - y2lo)
    p = predictions[(predictions["predicted_impact_time"] >= a) & (predictions["predicted_impact_time"] <= b)]
    for t, g in p.groupby("predicted_impact_time"):
        for x in ax:
            x.axvline(t, color=_INK, lw=0.9, ls=(0, (4, 3)), zorder=5)
        # ±24 h matching tolerance (NOTES §6.4)
        ax[2].plot([t - pd.Timedelta("24h"), t + pd.Timedelta("24h")], [ybar, ybar], color=_MUTED,
                   lw=2.2, alpha=0.6, solid_capstyle="butt", zorder=5)
        types = "+".join(_TYPE_SHORT.get(s, s) for s in g["impact_type"])
        ax[0].annotate(f"NASA {types}", (t, ymax0), xytext=(2, -10), textcoords="offset points",
                       fontsize=7.5, color=_INK, rotation=90, va="top")


def _finish(fig, ax, a, b, first_handles: list, removed_label: str, title: str):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax[2].set_xlim(a, b)
    ax[2].xaxis.set_major_locator(mdates.DayLocator(interval=1 if (b - a).days <= 10 else 2))
    ax[2].xaxis.set_minor_locator(mdates.HourLocator(byhour=[0, 12]))
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax[2].set_xlabel("UTC", color=_MUTED, fontsize=8.5)
    handles = [h_ for x in ax for h_ in x.get_legend_handles_labels()[0]]
    handles += first_handles
    handles += [Line2D([], [], color=_INK, lw=0.9, ls=(0, (4, 3)), label="NASA predicted arrival"),
                Line2D([], [], color=_MUTED, lw=2.2, alpha=0.6, label="±24 h tolerance (bottom of panel 3)"),
                Patch(color=_SHADE_CONTEXT, label="sep_flag (SEP context, ch1)"),
                Patch(color=_SHADE_GCR, label=removed_label),
                Patch(facecolor="none", edgecolor="#eda100", hatch="///", label="sep_tail (onset uncertain)"),
                Patch(facecolor="none", edgecolor=_SHADE_GAP, hatch="xx", label="no data")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(title, x=0.08, ha="left", fontsize=11, fontweight="bold", color=_INK)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92 if title.count("\n") < 2 else 0.895, bottom=0.15)


def plot_psa_event(h: pd.DataFrame, t0: pd.Timestamp, channel: str = "gcr", before_d: float = 5,
                   after_d: float = 10, onset: pd.Timestamp | None = None,
                   t_min: pd.Timestamp | None = None, depth: float | None = None,
                   onset_in_sep_tail: bool = False, predictions: pd.DataFrame | None = None,
                   threshold: float = -0.03, smooth_h: int = 24, sep_mask: str | None = "sep_gcr",
                   title: str | None = None):
    """Quick-look of the PSA hourly table around `t0` (layout of the tutors' plots, NOTES §7):

    (1) SEP context: ch1 and hi2 relative to their typical level (median of the quiet hours of the whole table), log
        scale; grey = `sep_flag` hours.
    (2) GCR channel `channel`: hourly rate, 6 h rate (preprocessing.aggregate) and causal baseline.
    (3) x_rel of `channel`: hourly, and the B1 curve (`sep_mask` hours removed, centred `smooth_h` mean) with the
        threshold; onset and minimum of the candidate if given.
    Pink = `sep_gcr` (removed by B1), hatched amber = `sep_tail` (onset uncertain), hatched grey = no data. NASA
    predictions are dashed lines, with the ±24 h tolerance as a bar at the bottom of panel 3.

    Args:
        h: the whole hourly table (the typical levels are measured on it).
        t0: centre of the window; before_d, after_d: window (days).
        channel: GCR channel.
        onset, t_min, depth: candidate (onset line, minimum marker and its depth), or None.
        onset_in_sep_tail: write that the onset is uncertain.
        predictions: NASA predictions (predicted_impact_time, impact_type), or None.
        threshold, smooth_h, sep_mask: B1 curve and threshold.
        title: figure title.
    Returns:
        The matplotlib figure.
    """
    from matplotlib.lines import Line2D

    if f"{channel}_xrel" not in h.columns:
        raise ValueError(f"no column {channel}_xrel in the hourly table")
    t0, a, b, w = _event_window(h, t0, before_d, after_d)
    fig, ax = _new_figure()
    _shade_flags(ax, w, channel)
    _panel_sep_context(ax[0], h, w)
    _panel_rate(ax[1], w, channel, a, b)

    # (3) x_rel and the B1 curve
    xr = 100 * w[f"{channel}_xrel"]
    masked = w[sep_mask].astype(bool) if sep_mask and sep_mask in w else pd.Series(False, index=w.index)
    sm = 100 * w[f"{channel}_xrel"].where(~masked).rolling(smooth_h, center=True,
                                                          min_periods=int(0.75 * smooth_h)).mean()
    ax[2].plot(xr.index, xr, color=_BLUE_LIGHT, lw=0.8, label="hourly x_rel", zorder=2)
    ax[2].plot(sm.index, sm, color=_ORANGE, lw=1.8, label=f"B1: {smooth_h} h mean", zorder=4)
    ax[2].axhline(0, color=_MUTED, lw=0.8, zorder=1)
    ax[2].axhline(100 * threshold, color=_ORANGE, lw=1, ls=":", zorder=3,
                  label=f"B1 threshold {100 * threshold:+.0f}%")
    lo = float(np.nanmin([xr.loc[a:b].min(), -20]))
    hi = float(np.nanmax([min(sm.loc[a:b].max() + 10, 40), 15]))
    ax[2].set_ylim(max(lo - 3, -40), hi)
    ax[2].set_ylabel(f"{channel} x_rel [%]", color=_INK, fontsize=9)

    # candidate and NASA predictions
    if onset is not None:
        for x in ax:
            x.axvline(pd.Timestamp(onset), color=_GREEN, lw=1.4, zorder=5)
        ax[2].annotate("onset" + (" (in SEP tail)" if onset_in_sep_tail else ""), (pd.Timestamp(onset), hi),
                       xytext=(3, -12), textcoords="offset points", fontsize=8, color=_INK)
    if t_min is not None and depth is not None:
        ax[2].plot([pd.Timestamp(t_min)], [100 * depth], "o", ms=6, color=_ORANGE, mec=_SURFACE, zorder=6)
        ax[2].annotate(f"min {100 * depth:+.1f}%", (pd.Timestamp(t_min), 100 * depth), xytext=(6, -10),
                       textcoords="offset points", fontsize=8, color=_INK)
    _mark_predictions(ax, predictions, a, b)
    _finish(fig, ax, a, b, [Line2D([], [], color=_GREEN, lw=1.4, label="B1 onset")],
            "sep_gcr (removed by B1)", title or f"{channel} around {t0:%d/%m/%Y %H:%M} UTC")
    return fig


def plot_b2_event(h: pd.DataFrame, t0: pd.Timestamp, channel: str = "gcr", before_d: float = 5,
                  after_d: float = 10, onset: pd.Timestamp | None = None,
                  onset_other: pd.Timestamp | None = None, onset_other_label: str = "other onset estimate",
                  score: pd.Series | None = None, threshold: float | None = None,
                  peak: tuple | None = None, model: pd.DataFrame | None = None, depth: float | None = None,
                  depth_err: float | None = None, fall_h: float | None = None, tau_d: float | None = None,
                  note: str | None = None, interval68: tuple | None = None,
                  interval95: tuple | None = None, onset_in_sep_tail: bool = False,
                  predictions: pd.DataFrame | None = None, title: str | None = None):
    """Quick-look of a B2 candidate (NOTES §7 B2), same layout and shading as plot_psa_event:

    (1) SEP context (as plot_psa_event).
    (2) hourly and 6 h rate of `channel`, with the phase-2 fit; its minimum is marked, and the depth, main phase and
        recovery are written in the lower right corner. No B1 baseline: B2 fits its own background.
    (3) phase-1 score (best template of the bank, one value per candidate onset hour) with the threshold, and the
        peak that defined the candidate.
    Pink = `sep_gcr` (weight 0 in both phases).

    Args:
        h: the whole hourly table; t0: centre; before_d, after_d: window (days); channel: GCR channel.
        onset: onset of the catalogue (solid green, all panels).
        onset_other, onset_other_label: the other estimate, phase 1 or phase 2 (dashed green, panels 2 and 3).
        score, threshold: phase-1 score series and threshold (panel 3).
        peak: (time, value) of the phase-1 peak.
        model: phase-2 fit (columns model and background in counts/min, from detection.fd_model_rate).
        depth (> 0), depth_err, fall_h, tau_d: fitted values written on panel 2.
        note: second line of that text (e.g. the depths of the two detector heads).
        interval68, interval95: (start, end) of the phase-2 profile-likelihood intervals, green bands on panels 2
            and 3 (too narrow on injections: a relative measure only).
        onset_in_sep_tail: write that the onset is uncertain.
        predictions: NASA predictions, or None.
        title: figure title.
    Returns:
        The matplotlib figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    t0, a, b, w = _event_window(h, t0, before_d, after_d)
    fig, ax = _new_figure()
    _shade_flags(ax, w, channel)
    _panel_sep_context(ax[0], h, w)
    extra = []
    if model is not None and len(model):
        m = model.loc[a - pd.Timedelta("1D"):b + pd.Timedelta("1D")]
        mt = m.index + pd.Timedelta("30min")  # bin centres
        ax[1].plot(mt, m["background"], color=_ORANGE, lw=1.1, ls="--", label="phase 2: fitted background",
                   zorder=4)
        ax[1].plot(mt, m["model"], color=_ORANGE, lw=1.9, label="phase 2: fitted FD model", zorder=5)
        extra = [m["model"], m["background"]]
    _panel_rate(ax[1], w, channel, a, b, baseline=False, extra=extra)
    if model is not None and len(model):
        m = model.loc[a:b]
        if len(m):
            ax[1].plot([m["model"].idxmin() + pd.Timedelta("30min")], [float(m["model"].min())], "o", ms=6,
                       color=_ORANGE, mec=_SURFACE, zorder=6)
    if depth is not None:
        txt = f"phase-2 fit: depth {100 * depth:.1f}%"
        if depth_err is not None and np.isfinite(depth_err):
            txt += f" ± {100 * depth_err:.1f}%"
        if fall_h is not None and tau_d is not None:
            txt += f", main phase {fall_h:.0f} h, recovery {tau_d:.1f} d"
        if note:
            txt += f"\n{note}"
        ax[1].text(0.99, 0.04, txt, transform=ax[1].transAxes, fontsize=8, color=_INK, zorder=7, ha="right",
                   bbox={"facecolor": _SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 2})

    # (3) phase-1 score
    if score is not None:
        sc = score.loc[a - pd.Timedelta("1D"):b + pd.Timedelta("1D")]
        ax[2].plot(sc.index, sc, color=_ORANGE, lw=1.6, label="B2 phase 1: score T (best template)", zorder=3)
        vis = sc.loc[a:b]
        top = float(np.nanmax([vis.max() if vis.notna().any() else 0, threshold or 0, 5]))
        bot = float(np.nanmax([np.nanmin([vis.min() if vis.notna().any() else 0, -3]), -15]))
        ax[2].set_ylim(bot - 1, 1.3 * top + 1)
    ax[2].axhline(0, color=_MUTED, lw=0.8, zorder=1)
    if threshold is not None:
        ax[2].axhline(threshold, color=_ORANGE, lw=1, ls=":", zorder=3, label=f"B2 threshold T > {threshold:g}")
    if peak is not None:
        ax[2].plot([pd.Timestamp(peak[0])], [peak[1]], "o", ms=6, color=_ORANGE, mec=_SURFACE, zorder=6)
        ax[2].annotate(f"peak T = {peak[1]:.1f}", (pd.Timestamp(peak[0]), peak[1]), xytext=(6, 3),
                       textcoords="offset points", fontsize=8, color=_INK)
    ax[2].set_ylabel(f"{channel} B2 score T", color=_INK, fontsize=9)

    for itv, alpha in ((interval95, 0.10), (interval68, 0.22)):
        if itv is not None and all(pd.notna(v) for v in itv):
            for x in ax[1:]:
                x.axvspan(pd.Timestamp(itv[0]), pd.Timestamp(itv[1]), color=_GREEN, alpha=alpha, lw=0, zorder=1)
    if onset is not None:
        for x in ax:
            x.axvline(pd.Timestamp(onset), color=_GREEN, lw=1.4, zorder=5)
        ax[2].annotate("onset" + (" (in SEP tail)" if onset_in_sep_tail else ""),
                       (pd.Timestamp(onset), ax[2].get_ylim()[1]), xytext=(3, -12), textcoords="offset points",
                       fontsize=8, color=_INK)
    if onset_other is not None and pd.notna(onset_other):
        for x in ax[1:]:
            x.axvline(pd.Timestamp(onset_other), color=_GREEN, lw=1.2, ls=(0, (2, 2)), zorder=5)
    _mark_predictions(ax, predictions, a, b)
    first = [Line2D([], [], color=_GREEN, lw=1.4, label="B2 onset (catalogue)"),
             Line2D([], [], color=_GREEN, lw=1.2, ls=(0, (2, 2)), label=onset_other_label),
             Patch(color=_GREEN, alpha=0.22, label="phase 2: 68 % / 95 % profile interval (too narrow)")]
    _finish(fig, ax, a, b, first, "sep_gcr (weight 0 in B2)",
            title or f"{channel} around {t0:%d/%m/%Y %H:%M} UTC")
    return fig


def plot_m1_event(h: pd.DataFrame, t0: pd.Timestamp, channel: str = "gcr", before_d: float = 5,
                  after_d: float = 10, onset: pd.Timestamp | None = None, score: pd.Series | None = None,
                  threshold: float | None = None, others: dict | None = None,
                  predictions: pd.DataFrame | None = None, title: str | None = None):
    """Quick-look of an M1 candidate (NOTES §7), same layout and shading as plot_psa_event:

    (1) SEP context (as plot_psa_event).
    (2) hourly and 6 h rate of `channel` with the causal baseline (the level M1 does not use directly: its features
        are relative to the median of the 72 h before each hour).
    (3) M1 score (hourly, cross-fitted: each month scored by the model of the fold that did not use it), with the
        threshold of the catalogue and the peak at `onset`.
    Pink = `sep_gcr` (left out of every M1 feature).

    Args:
        h: the whole hourly table; t0: centre; before_d, after_d: window (days); channel: GCR channel.
        onset: onset of the candidate.
        score, threshold: M1 score series and threshold of the catalogue.
        others: {label: onsets} of other catalogues (e.g. B1, B2), drawn as short ticks at the top of panel 3 and as
            thin lines on panel 2.
        predictions: NASA predictions, or None.
        title: figure title.
    Returns:
        The matplotlib figure.
    """
    from matplotlib.lines import Line2D

    t0, a, b, w = _event_window(h, t0, before_d, after_d)
    fig, ax = _new_figure()
    _shade_flags(ax, w, channel)
    _panel_sep_context(ax[0], h, w)
    _panel_rate(ax[1], w, channel, a, b)

    # (3) M1 score
    if score is not None:
        sc = score.loc[a - pd.Timedelta("1D"):b + pd.Timedelta("1D")]
        ax[2].plot(sc.index, sc, color=_ORANGE, lw=1.6, label="M1 score (cross-fitted)", zorder=3)
    if threshold is not None:
        ax[2].axhline(threshold, color=_ORANGE, lw=1, ls=":", zorder=3, label=f"M1 threshold {threshold:.3f}")
    ax[2].set_ylim(-0.03, 1.2)
    ax[2].set_ylabel("M1 score", color=_INK, fontsize=9)

    first = [Line2D([], [], color=_GREEN, lw=1.4, label="M1 onset (score peak)")]
    styles = [(_VIOLET, (0, (4, 2)), 1.13), (_BLUE, (0, (1, 1.5)), 1.06)]
    for (lab, ts), (col, ls, y) in zip((others or {}).items(), styles):
        ts = [pd.Timestamp(t) for t in ts if a <= pd.Timestamp(t) <= b]
        for t in ts:
            ax[1].axvline(t, color=col, lw=1.0, ls=ls, zorder=4)
            ax[2].plot([t], [y], marker="v", ms=7, color=col, mec=_SURFACE, zorder=6)
        first.append(Line2D([], [], color=col, lw=1.0, ls=ls, marker="v", ms=6, label=f"{lab} onset"))

    if onset is not None:
        on = pd.Timestamp(onset)
        for x in ax:
            x.axvline(on, color=_GREEN, lw=1.4, zorder=5)
        if score is not None and on in score.index and pd.notna(score.loc[on]):
            ax[2].plot([on], [float(score.loc[on])], "o", ms=6, color=_ORANGE, mec=_SURFACE, zorder=6)
            ax[2].annotate(f"peak {float(score.loc[on]):.3f}", (on, float(score.loc[on])), xytext=(6, -12),
                           textcoords="offset points", fontsize=8, color=_INK)
    _mark_predictions(ax, predictions, a, b)
    _finish(fig, ax, a, b, first, "sep_gcr (left out of the M1 features)",
            title or f"{channel} around {t0:%d/%m/%Y %H:%M} UTC")
    return fig


# ------------------------------------------------------------------------------------------------
# Lags between FD onsets and NASA predicted arrivals (scripts/27_nasa_lag_distribution.py)
# ------------------------------------------------------------------------------------------------
TYPE_COLORS = {"Impact": "#2a6fdb", "Minor Impact": "#e3872d", "Glancing Blow": "#9aa5b1"}
_CHANCE = "#c0392b"


def _lag_axes(figsize):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED, labelsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(_MUTED)
    ax.axvline(0, color=_MUTED, lw=1, ls=":", zorder=1)
    ax.set_xlabel("FD onset − NASA predicted arrival [h]", color=_INK)
    return fig, ax


def _chance_step(ax, edges, chance, label):
    c = np.asarray(chance, dtype=float)
    ax.step(edges, np.r_[c, c[-1]], where="post", color=_CHANCE, lw=2, ls="--", zorder=3, label=label)


def _finish_lag(ax, title, note, ymax):
    ax.set_title(title, loc="left", fontsize=11, color=_INK)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    if note:
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", color=_INK, fontsize=9)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.yaxis.get_major_locator().set_params(integer=True)


def plot_lag_histogram(lags: dict, edges, chance=None, title: str = "", note: str = "", ymax=None,
                       ylabel: str = "number of groups of predictions"):
    """Histogram of the lags of the matched groups, stacked by impact type.

    Args:
        lags: {impact type: array of lags in hours}, stacked in this order (colors from TYPE_COLORS).
        edges: bin edges (hours).
        chance: expected count per bin under the null model (dashed line), or None.
        title, note: title (top left) and short text (top right, e.g. median / MAE).
        ymax: upper y limit (same value in figures meant to be compared), or None.
        ylabel: y axis label.
    Returns:
        The matplotlib figure.
    """
    fig, ax = _lag_axes((6.4, 4.2))
    edges = np.asarray(edges, dtype=float)
    bottom = np.zeros(len(edges) - 1)
    for ty, x in lags.items():
        h = np.histogram(np.asarray(x, dtype=float), edges)[0]
        ax.bar(edges[:-1], h, width=np.diff(edges), bottom=bottom, align="edge", zorder=2, edgecolor="white",
               lw=1.5, color=TYPE_COLORS.get(ty, _MUTED), label=f"{ty} ({int(h.sum())})")
        bottom += h
    if chance is not None:
        _chance_step(ax, edges, chance, f"expected by chance ({np.sum(chance):.0f})")
    ax.set_xticks(edges)
    ax.set_xlim(edges[0] - 1, edges[-1] + 1)
    ax.set_ylabel(ylabel, color=_INK)
    _finish_lag(ax, title, note, ymax)
    return fig


def plot_miss_histogram(lags, edges, tol_h: float, chance=None, title: str = "", note: str = "", ymax=None,
                        color: str = TYPE_COLORS["Impact"]):
    """Nearest FD onset of the groups without a match within ±tol_h (how far the detector was).

    Args:
        lags: nearest-onset lags of the missed groups (hours); values beyond the edges go in the outer bins.
        edges: bin edges (hours), symmetric, e.g. -168…168 by 12.
        tol_h: match tolerance, shaded (no miss can fall inside it).
        chance: expected count per bin for the same number of misses under the null model, or None.
        title, note, ymax: as in `plot_lag_histogram`.
        color: bar color.
    Returns:
        The matplotlib figure.
    """
    fig, ax = _lag_axes((8, 4.2))
    edges = np.asarray(edges, dtype=float)
    x = np.clip(np.asarray(lags, dtype=float), edges[0] + 1e-6, edges[-1] - 1e-6)
    ax.axvspan(-tol_h, tol_h, color=_GRID, alpha=0.6, lw=0, zorder=0, label=f"match window ±{tol_h:.0f} h")
    ax.bar(edges[:-1], np.histogram(x, edges)[0], width=np.diff(edges), align="edge", zorder=2,
           edgecolor="white", lw=1.5, color=color, label=f"missed groups ({len(x)}): nearest FD onset")
    if chance is not None:
        _chance_step(ax, edges, chance, "expected by chance (same number of misses)")
    ticks = np.arange(edges[0], edges[-1] + 1, 24)
    ax.set_xticks(ticks, [f"≤{t:.0f}" if t == edges[0] else f"≥{t:.0f}" if t == edges[-1] else f"{t:.0f}"
                          for t in ticks])
    ax.set_xlim(edges[0] - 1, edges[-1] + 1)
    ax.set_ylabel("number of groups of predictions", color=_INK)
    _finish_lag(ax, title, note, ymax)
    return fig


def plot_median_lags(labels, median, lo, hi, onset_bias=None, title: str = ""):
    """Median lag per catalogue with its interval (one row each), to read a systematic NASA timing error.

    Args:
        labels: row labels, top to bottom.
        median, lo, hi: median lag and interval bounds (hours), same order.
        onset_bias: median onset lag of each catalogue vs the gold set (hours, NaN = none), written at the
            right of each row: a detector whose onsets are late shifts its NASA lags by the same amount.
        title: figure title.
    Returns:
        The matplotlib figure.
    """
    n = len(labels)
    fig, ax = _lag_axes((7.6, 0.75 * n + 1.6))
    y = np.arange(n)[::-1]
    med, lo, hi = (np.asarray(v, dtype=float) for v in (median, lo, hi))
    ax.hlines(y, lo, hi, color=TYPE_COLORS["Impact"], lw=2.5, zorder=2)
    ax.plot(med, y, "o", ms=9, color=TYPE_COLORS["Impact"], mec="white", mew=1.5, zorder=3,
            label="median, 95 % bootstrap interval")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_ylim(-0.7, n - 0.3)
    lim = np.nanmax(np.abs(np.r_[lo, hi])) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("FD onset − NASA predicted arrival [h]\n"
                  "← FD before the predicted arrival (NASA late)        FD after it (NASA early) →", color=_INK)
    if onset_bias is not None:
        for yy, b in zip(y, onset_bias):
            txt = "reference" if not np.isfinite(b) else f"onset vs gold {b:+.0f} h"
            ax.text(1.01, yy, txt, transform=ax.get_yaxis_transform(), va="center", ha="left",
                    color=_MUTED, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=11, color=_INK)
    ax.legend(frameon=False, loc="upper left", fontsize=9, bbox_to_anchor=(0, 1.02))
    return fig


# ------------------------------------------------------------------------------------------------
# One FD in detail (scripts/28_fd_details.py)
# ------------------------------------------------------------------------------------------------
DETECTOR_STYLE = {"B1": ("#eb6834", (0, (1, 1.5))), "B2": ("#6250d6", (0, (5, 2))), "M1": ("#008300", (0, (3, 1, 1, 1))),
                  "Gold": ("#8a8780", (0, (6, 2, 1, 2)))}
DETECTOR_LABEL = {"Gold": "gold-set onset (annotators)"}


def _fd_detail_axes():
    """Two stacked panels (SEP channels, GCR channel) sharing the time axis, in the style of the report."""
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1.6], "hspace": 0.07})
    fig.patch.set_facecolor(_SURFACE)
    for x in ax:
        x.set_facecolor(_SURFACE)
        x.grid(axis="y", color=_GRID, lw=0.6)
        x.tick_params(colors=_MUTED, labelsize=9)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            x.spines[sp].set_color(_MUTED)
    return fig, ax


def _panel_gcr_detail(ax, w: pd.DataFrame, t0: pd.Timestamp, a, b, profile: dict, channel: str):
    """Panel (2) of `plot_fd_detail`: GCR channel relative to its 14-day baseline (x_rel), in %: hourly, 6 h mean
    and 24 h running mean without the SEP-contaminated hours, the pre-event level (dotted) and the minimum."""
    lev = 100 * profile.get("pre_level", 0.0)
    xr = 100 * w[f"{channel}_xrel"]
    bad = w["sep_gcr"].astype(bool) if "sep_gcr" in w else pd.Series(False, index=w.index)
    for s0, s1 in _spans(bad):
        ax.axvspan(s0, s1, color=_SHADE_GCR, lw=0, zorder=0)
    for s0, s1 in _spans(w[f"{channel}_rate"].isna()):
        ax.axvspan(s0, s1, facecolor="none", edgecolor=_SHADE_GAP, hatch="xx", lw=0, zorder=0)
    ax.plot(xr.index, xr, color=_BLUE_LIGHT, lw=0.7, zorder=2)
    x6 = xr.where(~bad).resample("6h").mean()
    ax.step(x6.index, x6, where="post", color=_BLUE, lw=1.6, zorder=3)
    sm = xr.where(~bad).rolling(24, center=True, min_periods=18).mean()
    ax.plot(sm.index, sm, color=_INK, lw=1.4, zorder=4)
    ax.axhline(0, color=_MUTED, lw=0.8, zorder=1)
    ax.plot([t0 - pd.Timedelta("72h"), t0], [lev, lev], color=_INK, lw=1.2, ls=":", zorder=4)
    # y range from the 6 h mean (the hourly points are too noisy to set it), keeping the minimum in view
    core = x6.loc[a:b].dropna()
    depth = profile.get("depth", np.nan)
    if not np.isfinite(depth):          # shape not measured (data gap around the onset, `fd_profile`)
        ax.text(0.5, 0.06, "data gap around the onset: depth not measured", transform=ax.transAxes,
                ha="center", color=_INK, fontsize=9)
        depth = -0.05
    dmin = lev + 100 * depth
    lo = min(float(core.min()) if len(core) else -5, dmin) - 3
    hi = max(float(core.max()) if len(core) else 5, 5) + 4
    ax.set_ylim(lo, hi)
    ax.set_ylabel(f"{channel} relative to 14-day baseline [%]", color=_INK, fontsize=9)
    if pd.notna(profile.get("t_min")) and np.isfinite(profile.get("depth", np.nan)):
        ax.plot([profile["t_min"]], [dmin], "o", ms=7, color=_INK, mec=_SURFACE, zorder=6)
        ax.annotate(f"{100 * profile['depth']:+.1f} % below the pre-event level",
                    (profile["t_min"], dmin), xytext=(7, -4), textcoords="offset points", fontsize=9,
                    color=_INK, va="top")


def _mark_onsets_and_forecasts(ax, t0, a, b, detector_onsets: dict, forecasts: pd.DataFrame):
    """Vertical lines on both panels: reference onset, other onsets in the window, NASA forecasts (the matched group
    in black and labelled with its impact types, the others in grey)."""
    for x in ax:
        x.axvline(t0, color=_INK, lw=2, zorder=5)
        for d, t in detector_onsets.items():
            if t is not None and a <= pd.Timestamp(t) <= b:
                c, ls = DETECTOR_STYLE.get(d, (_MUTED, "--"))
                x.axvline(pd.Timestamp(t), color=c, lw=1.6, ls=ls, zorder=5)
    ymax0 = ax[0].get_ylim()[1]
    f = forecasts[(forecasts["predicted_impact_time"] >= a) & (forecasts["predicted_impact_time"] <= b)]
    for (t, m), g in f.groupby(["predicted_impact_time", "matched"]):
        for x in ax:
            x.axvline(t, color=_INK if m else "#b5b3ad", lw=1 if m else 0.8, ls=(0, (4, 3)), zorder=4)
        if m:
            types = "+".join(sorted({_TYPE_SHORT.get(v, v) for v in g["impact_type"]}))
            ax[0].annotate(f"NASA {types}", (t, ymax0), xytext=(2, -4), textcoords="offset points",
                           fontsize=8, color=_INK, rotation=90, va="top")


def _fd_detail_legend(fig, ax, detector_onsets: dict, onset_label: str):
    """Figure legend of `plot_fd_detail` below the panels (one entry per line style actually drawn)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = ax[0].get_legend_handles_labels()[0] + [
        Line2D([], [], color=_BLUE, lw=1.6, label="gcr, 6 h mean"),
        Line2D([], [], color=_INK, lw=1.4, label="gcr, 24 h running mean"),
        Line2D([], [], color=_INK, lw=1.2, ls=":", label="pre-event level (median of 72 h)"),
        Line2D([], [], color=_INK, lw=2, label=onset_label)]
    handles += [Line2D([], [], color=DETECTOR_STYLE[d][0], ls=DETECTOR_STYLE[d][1], lw=1.6,
                       label=DETECTOR_LABEL.get(d, f"{d} onset"))
                for d, t in detector_onsets.items() if t is not None and d in DETECTOR_STYLE]
    handles += [Line2D([], [], color=_INK, lw=1, ls=(0, (4, 3)), label="NASA forecasts of the matched group"),
                Line2D([], [], color="#b5b3ad", lw=0.8, ls=(0, (4, 3)), label="other NASA forecasts"),
                Patch(color=_SHADE_CONTEXT, label="SEP flag (ch1 or ch2)"),
                Patch(color=_SHADE_GCR, label="gcr contaminated by SEP")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))


def plot_fd_detail(h: pd.DataFrame, onset: pd.Timestamp, profile: dict, forecasts: pd.DataFrame,
                   detector_onsets: dict, channel: str = "gcr", before_d: float = 4, after_d: float = 8,
                   title: str = "", onset_label: str = "onset (annotators, gold set)"):
    """One FD in detail: (1) SEP channels ch1 and hi2 relative to their typical level, log scale; (2) the GCR
    channel relative to its baseline (hourly, 6 h mean, 24 h running mean without SEP-contaminated hours), with
    the pre-event level (dotted) and the minimum. Vertical lines: reference onset (solid), the other onsets
    (detectors or gold set, coloured, dashed), NASA forecasts (black dashed for the group matched within ±24 h, grey for
    the others).

    Args:
        h: whole hourly PSA table.
        onset: reference onset of the event (gold set, or the detector whose events are shown).
        profile: output of `evaluation.fd_profile` (pre_level, depth below it, t_min).
        forecasts: NASA predictions in the window: predicted_impact_time, impact_type, matched (bool).
        detector_onsets: {"B1": onset or None, ...} (styles from DETECTOR_STYLE).
        channel: GCR channel.
        before_d, after_d: plot window around the onset (days).
        title: figure title.
        onset_label: legend label of the reference onset (solid black line).
    Returns:
        The matplotlib figure.
    """
    t0 = pd.Timestamp(onset)
    _, a, b, w = _event_window(h, t0, before_d, after_d)
    fig, ax = _fd_detail_axes()
    for s0, s1 in _spans(w["sep_flag"]):
        ax[0].axvspan(s0, s1, color=_SHADE_CONTEXT, lw=0, zorder=0)
    _panel_sep_context(ax[0], h, w)
    ax[0].set_ylabel("SEP channels\nrate / typical level", color=_INK, fontsize=9)
    _panel_gcr_detail(ax[1], w, t0, a, b, profile, channel)
    _mark_onsets_and_forecasts(ax, t0, a, b, detector_onsets, forecasts)
    ax[1].set_xlim(a, b)
    ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax[1].set_xlabel("UTC", color=_MUTED, fontsize=8.5)
    _fd_detail_legend(fig, ax, detector_onsets, onset_label)
    fig.suptitle(title, x=0.08, ha="left", fontsize=11.5, color=_INK)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.2)
    return fig


_SHADE_WINDOW = "#fbe3c8"     # expected arrival window at the other spacecraft


def _insitu_axes():
    """Six stacked panels sharing the time axis: four of the other spacecraft, two of JUICE."""
    fig, ax = plt.subplots(6, 1, figsize=(10, 11), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1, 0.8, 0.8, 0.8, 1.1], "hspace": 0.08})
    fig.patch.set_facecolor(_SURFACE)
    for x in ax:
        x.set_facecolor(_SURFACE)
        x.grid(axis="y", color=_GRID, lw=0.6)
        x.tick_params(colors=_MUTED, labelsize=9)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            x.spines[sp].set_color(_MUTED)
    return fig, ax


def _panels_solar_wind(ax, sw: pd.DataFrame, name: str):
    """Panels (1)-(4) of `plot_insitu_check`: |B| and its RTN components, proton speed, density, temperature."""
    for c, col in [("B_R", _BLUE_LIGHT), ("B_T", "#f2b38f"), ("B_N", "#b8b0ee")]:
        ax[0].plot(sw.index, sw[c], color=col, lw=0.9, label=c.replace("_", " "))
    ax[0].plot(sw.index, sw["B"], color=_INK, lw=1.5, label="|B|")
    ax[0].axhline(0, color=_MUTED, lw=0.6)
    ax[0].legend(loc="upper left", ncol=4, fontsize=8, frameon=False)
    for x, c, lab, col in [(ax[1], "V", "speed [km/s]", _BLUE), (ax[2], "Np", "density [cm$^{-3}$]", _VIOLET),
                           (ax[3], "Tp", "temperature [K]", _RED)]:
        x.plot(sw.index, sw[c], color=col, lw=1.3)
        x.set_ylabel(lab, color=_INK, fontsize=9)
    ax[3].set_yscale("log")
    ax[0].set_ylabel(f"{name}\nfield [nT]", color=_INK, fontsize=9)


def _panels_juice(ax, h: pd.DataFrame, w: pd.DataFrame):
    """Panels (5)-(6) of `plot_insitu_check`: JUICE SEP channels and gcr relative to its 14-day baseline, with the
    SEP flags (same conventions as `plot_fd_detail`)."""
    for s0, s1 in _spans(w["sep_flag"]):
        ax[0].axvspan(s0, s1, color=_SHADE_CONTEXT, lw=0, zorder=0)
    _panel_sep_context(ax[0], h, w)
    ax[0].set_ylabel("JUICE SEP channels\nrate / typical level", color=_INK, fontsize=9)
    ax[0].legend(loc="upper left", ncol=2, fontsize=8, frameon=False)
    bad = w["sep_gcr"].astype(bool)
    for s0, s1 in _spans(bad):
        ax[1].axvspan(s0, s1, color=_SHADE_GCR, lw=0, zorder=0)
    xr = 100 * w["gcr_xrel"]
    ax[1].plot(xr.index, xr, color=_BLUE_LIGHT, lw=0.7)
    x6 = xr.where(~bad).resample("6h").mean()
    ax[1].step(x6.index, x6, where="post", color=_BLUE, lw=1.6)
    ax[1].axhline(0, color=_MUTED, lw=0.8)
    # y range from the 6 h mean without SEP hours: an SEP can raise gcr by +300 % and flatten everything else
    core = x6.dropna()
    ax[1].set_ylim(min(float(core.min()) if len(core) else -5, -5) - 2, max(float(core.max()) if len(core) else 5, 5) + 3)
    ax[1].set_ylabel("JUICE gcr relative to\n14-day baseline [%]", color=_INK, fontsize=9)


def _mark_insitu_times(ax, window, juice_marks: list, detector_onsets: dict, a, b):
    """Expected window at the other spacecraft (shaded, its panels only), JUICE reference times (black, every
    panel) and detector onsets at JUICE (coloured, JUICE panels only)."""
    for x in ax[:4]:
        x.axvspan(window[0], window[1], color=_SHADE_WINDOW, lw=0, zorder=0)
    for t, ls, _ in juice_marks:
        if a <= t <= b:
            for x in ax:
                x.axvline(t, color=_INK, lw=1.2, ls=ls, zorder=5)
    for d, onsets in detector_onsets.items():
        c, ls = DETECTOR_STYLE.get(d, (_MUTED, "--"))
        for t in onsets:
            if a <= t <= b:
                for x in ax[4:]:
                    x.axvline(t, color=c, lw=1.6, ls=ls, zorder=5)


def plot_insitu_check(sw: pd.DataFrame, h: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp, window: tuple,
                      juice_marks: list, detector_onsets: dict, name: str, title: str, source: str):
    """Solar wind at a spacecraft aligned with JUICE, above the RADEM channels of JUICE on the same time axis.

    Panels: (1) magnetic field |B| and RTN components, (2) proton speed, (3) density, (4) temperature of the other
    spacecraft (hourly means); (5) JUICE SEP channels ch1 and hi2 relative to their typical level; (6) JUICE gcr
    relative to its 14-day baseline (hourly and 6 h mean). The expected arrival window at the other spacecraft is
    shaded on (1)-(4); the JUICE reference times (NASA predicted arrivals, or the FD onset) are black lines on every
    panel; detector onsets at JUICE are coloured lines on (5)-(6).

    Args:
        sw: hourly table of the other spacecraft (insitu.COLUMNS).
        h: whole hourly PSA table of RADEM.
        a, b: plot range.
        window: (start, end) of the expected arrival at the other spacecraft.
        juice_marks: [(time, line style, legend label)] of the JUICE reference times (black lines).
        detector_onsets: {"B1": [onsets], ...} at JUICE (styles from DETECTOR_STYLE).
        name: name of the other spacecraft (y labels).
        title: figure title; source: data used (written under the title).
    Returns:
        The matplotlib figure.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = _insitu_axes()
    _panels_solar_wind(ax[:4], sw.loc[a:b], name)
    _panels_juice(ax[4:], h, h.loc[a:b])
    _mark_insitu_times(ax, window, juice_marks, detector_onsets, a, b)
    ax[-1].set_xlim(a, b)
    ax[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax[-1].set_xlabel("UTC", color=_MUTED, fontsize=8.5)
    handles = [Patch(color=_SHADE_WINDOW, label=f"expected arrival at {name}")]
    handles += [Line2D([], [], color=_INK, lw=1.2, ls=ls, label=lab)
                for ls, lab in dict.fromkeys((ls, lab) for t, ls, lab in juice_marks if a <= t <= b)]
    handles += [Line2D([], [], color=DETECTOR_STYLE[d][0], ls=DETECTOR_STYLE[d][1], lw=1.6, label=f"{d} onset")
                for d, t in detector_onsets.items() if any(a <= x <= b for x in t) and d in DETECTOR_STYLE]
    handles += [Patch(color=_SHADE_CONTEXT, label="SEP flag (ch1 or ch2)"),
                Patch(color=_SHADE_GCR, label="gcr contaminated by SEP")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0))
    fig.suptitle(title, x=0.09, y=0.985, ha="left", fontsize=11.5, color=_INK)
    fig.text(0.09, 0.955, source, ha="left", fontsize=8.5, color=_MUTED)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.94, bottom=0.1)
    return fig
