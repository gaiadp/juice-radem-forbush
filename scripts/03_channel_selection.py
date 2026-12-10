"""Step 3: choice of the GCR channels to combine into one detection channel (NOTES §2.3-2.4,
PLAN phase 1, track A "priority").

Usage (from the repo root):  python scripts/03_channel_selection.py
Input : data/interim/radem_psa_hourly.parquet  (scripts/01_preprocess_psa.py)
        data/interim/radem_psa_minutes.parquet (scripts/00_psa_to_interim.py)
Output: results/tables/chsel_*.csv, results/figures/chsel_*.{pdf,png} (what each figure shows and what we
        conclude: NOTES §2.4)

Two kinds of "noise" must be kept apart:
  - counting (Poisson) noise: independent between channels -> REDUCED by summing channels;
  - real GCR variability (CIRs, small decreases, solar-wind modulation): common to all GCR channels
    -> NOT reduced by summing. On 2025 quiet days it dominates the DAILY scatter of ch8 (~2.6% vs
    1.0% Poisson). So the counting noise is measured on the high-frequency part of the hourly
    series (x minus its centred 24 h mean), and the slow part is used only to check that a channel
    follows ch8 (tracking).

Criteria (parameters in config `channel_selection`):
  Q. data quality: minutes with absurd counts (> spike_factor x median + 50); fraction must be ~0.
  1. counting noise: robust std of the high-frequency hourly x_rel vs Poisson 1/sqrt(N_hour).
  2. tracking: robust std of daily (x_i - x_ch8) on quiet days vs Poisson sqrt(1/N_i + 1/N_8).
     ratio >> 1 -> the channel has slow variations of its own (not GCR) -> excluded.
  3. SEP contamination: 95th percentile of hourly x_rel in SEP-flagged hours, relative to ch8.
  4. FD response on a few clear FDs of 2025 (config `reference_fds`), per PSA GROUP (single
     channels are too noisy): depth and half-depth time relative to ch8. These events will be in
     the gold set -> loose coherence check only, never optimised on (leakage, NOTES §2.4).
  5. independence: correlation of per-minute count residuals (counts minus their hourly mean) on
     quiet hours. Large corr -> the channels count the same particles (e.g. CUSTOM bins contain
     other bins) -> never sum both.
  6. greedy forward selection from ch8 among the channels passing Q-4, skipping channels
     correlated (5) with a selected one: add the channel that most reduces the observed
     counting noise of the sum; stop when the gain is < `greedy_min_gain`.
  Final checks: var/mean of the summed minute counts (~1 if no double counting) and FD depth of
  the combined channel on the reference events.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (FixedLocator, FuncFormatter, LogLocator,  # noqa: E402
                               NullFormatter, NullLocator)

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.preprocessing import robust_std  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

# --- plotting style: validated categorical palette in fixed order, one colour per PSA group ---
GROUP_COLORS = {"ch": "#2a78d6", "e": "#eb6834", "dd": "#1baf7a", "hi": "#eda100", "cu": "#e87ba4"}
COMBINED_COLOR = "#6250d6"
GROUP_NAMES = {"ch": "PROTONS (ch8)", "e": "ELECTRONS", "dd": "DD", "hi": "HEAVY_IONS (hi2)",
               "cu": "CUSTOM"}
INK, MUTED, GRID, NEUTRAL = "#1f1f1e", "#6b6a63", "#e4e3dd", "#f0efec"
SEP_SHADE = "#f6dcdc"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1c5cab", NEUTRAL, "#c23b3a"])
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 100,
    "mathtext.fontset": "dejavusans",
})
LABELLED = ["ch8", "hi2", "e1", "e8", "cu4", "cu5"]


def group(c: str) -> str:
    """PSA group of a channel = its letters (e1 -> e, dd10 -> dd, ch8 -> ch)."""
    return "".join(ch for ch in c if ch.isalpha())


def chan_order(c: str):
    """Sort key: group in the order of GROUP_COLORS, then channel number."""
    return list(GROUP_COLORS).index(group(c)), int("".join(ch for ch in c if ch.isdigit()))


def plain_log(ax, axes="xy"):
    """Log axes with plain tick labels (1, 2, 5, 10, ...) instead of 2x10^0."""
    for a in axes:
        axis = ax.xaxis if a == "x" else ax.yaxis
        axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def symlog_y(ax, ymin, ymax, linthresh=20):
    """Linear y axis up to +linthresh %, logarithmic above: the FD (a few %) and the SEP peaks
    (up to +1000 %) are both visible in the frame."""
    ymax = max(30.0, ymax * 1.4)
    ax.set_yscale("symlog", linthresh=linthresh, linscale=2.5)
    ax.set_ylim(ymin, ymax)
    ticks = [t for t in (-20, -10, 0, 10, 20, 100, 1000) if ymin <= t <= ymax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}".replace("-", "\u2212") if v else "0"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axhline(linthresh, color=MUTED, lw=0.6, ls=":")


def save(fig, figdir: Path, name: str):
    """Report figure as PDF (LaTeX) and PNG, 200 dpi."""
    save_figure(fig, figdir / name, dpi=200, exts=("pdf", "png"))
    print(f"  figure {name}")


class Combiner:
    """Hourly sum of the rates of a set of channels, its causal baseline and x_rel."""

    def __init__(self, h, cfg, bad_hour):
        """Hourly table, config and bad-hour mask shared by every combination of channels."""
        pc = cfg["preprocessing"]
        self.h, self.bad_hour = h, bad_hour
        self.days = pc["baseline_days"]
        self.sep = h["sep_flag"].astype(bool)
        self.seg = h["config_id"].ffill().bfill()
        self.min_periods = int(pc["baseline_min_frac"] * self.days * 24)
        self.min_hours = cfg["channel_selection"]["min_hours_per_day"]

    def rate_counts(self, chans):
        """Summed rate and counts; NaN in the hours where a channel is missing or has a spike."""
        r = self.h[[f"{c}_rate" for c in chans]]
        ok = r.notna().all(axis=1) & ~self.bad_hour[chans].any(axis=1)
        rate = r.sum(axis=1).where(ok)
        counts = self.h[[f"{c}_counts" for c in chans]].sum(axis=1).where(ok)
        return rate, counts

    def hf(self, chans):
        """High-frequency hourly x_rel (rate / centred 24 h mean - 1) and the hourly counts."""
        rate, counts = self.rate_counts(chans)
        return rate / rate.rolling(24, center=True, min_periods=18).mean() - 1, counts

    def xrel(self, chans):
        """Summed rate, its causal baseline (as in the real pipeline; NaN where <= 0) and the counts."""
        rate, counts = self.rate_counts(chans)
        b = pp.causal_baseline(rate, self.days, mask=self.sep, segments=self.seg,
                               min_periods=self.min_periods)
        return rate, b.where(b > 0), counts

    def xrel_hourly(self, chans):
        """Hourly x_rel of the summed channels (rate / causal baseline - 1)."""
        rate, b, _ = self.xrel(chans)
        return rate / b - 1

    def daily(self, chans):
        """Daily x_rel and daily counts; NaN on days with fewer than min_hours valid hours."""
        rate, b, counts = self.xrel(chans)
        ok = rate.notna() & b.notna()
        n = ok.resample("1D").sum()
        x = rate.where(ok).resample("1D").mean() / b.where(ok).resample("1D").mean() - 1
        return x.where(n >= self.min_hours), counts.where(ok).resample("1D").sum().where(
            n >= self.min_hours)


def fd_response(series: dict, ref, h):
    """Depth (min of the centred 24 h mean of x_rel) and half-depth time per reference event."""
    rows = []
    for name, a, b in ref:
        win = (h.index >= a) & (h.index < b)
        for lab, x in series.items():
            s = x.rolling(24, center=True, min_periods=18).mean()[win]
            if s.notna().sum() == 0:
                continue
            depth, t_min = float(s.min()), s.idxmin()
            before = s[:t_min]
            cross = before[before <= depth / 2]
            rows.append({"event": name, "series": lab, "depth": depth, "t_min": t_min,
                         "t_half": cross.index[0] if len(cross) else pd.NaT})
    fd = pd.DataFrame(rows)
    ref8 = fd[fd.series == "ch8"].set_index("event")
    fd["depth_ratio"] = fd["depth"] / fd["event"].map(ref8["depth"])
    fd["lag_h"] = (fd["t_half"] - fd["event"].map(ref8["t_half"])) / pd.Timedelta("1h")
    return fd


# ----------------------------------------------------------------------------------------------------
# Criteria (one function per step of the module docstring). `m` is the table of the per-channel metrics
# (results/tables/chsel_metrics.csv): each step adds its columns, in the order of the steps.
# ----------------------------------------------------------------------------------------------------
def data_quality(mins: pd.DataFrame, h: pd.DataFrame, cands: list, cs: dict, start: pd.Timestamp):
    """Q. Minutes with absurd counts (> spike_factor x median + 50) per channel.

    Args:
        mins: minute counts of the candidate channels.
        h: hourly table (its index is the hourly grid).
        cands: candidate channels.
        cs: config `channel_selection`.
        start: start of the analysis period (the spike fraction is measured from there).
    Returns:
        m: metrics table (group, spike_frac, first and last spike);
        bad_hour: hourly table of booleans, True in the hours with a spike in that channel.
    """
    med = mins.median()
    spike = mins.gt(cs["spike_factor"] * med + 50, axis=1)
    bad_hour = spike.groupby(mins.index.floor("1h")).any().reindex(h.index, fill_value=False)
    m = pd.DataFrame(index=pd.Index(cands, name="channel"))
    m["group"] = [group(c) for c in cands]
    m["spike_frac"] = spike[mins.index >= start].mean()
    m["spike_first"], m["spike_last"] = "", ""
    for c in cands:
        t = spike.index[spike[c].to_numpy()]
        m.loc[c, "spike_first"] = str(t.min()) if len(t) else ""
        m.loc[c, "spike_last"] = str(t.max()) if len(t) else ""
    return m, bad_hour


def reference_events(cs: dict) -> list:
    """(name, start, end) of the reference FDs of the config; end = the day after the last day (exclusive)."""
    return [(e["name"], pd.Timestamp(e["start"], tz="UTC"),
             pd.Timestamp(e["end"], tz="UTC") + pd.Timedelta("1D")) for e in cs["reference_fds"]]


def quiet_masks(h: pd.DataFrame, ref: list):
    """Quiet days (fully in scope, no SEP flag, outside the reference FDs) and the in-scope hours of those days
    without SEP flag. The reference FDs are left out so that no criterion is tuned on them (NOTES §2.4)."""
    scope = h["in_scope"].astype(bool)
    sep = h["sep_flag"].astype(bool)
    in_ref = pd.Series(False, index=h.index)
    for _, a, b in ref:
        in_ref |= (h.index >= a) & (h.index < b)
    quiet_day = scope.resample("1D").min() & ~sep.resample("1D").max() & ~in_ref.resample("1D").max()
    quiet_hour = scope & ~sep & ~in_ref & \
        quiet_day.reindex(h.index.floor("1D"), fill_value=False).astype(bool).to_numpy()
    return quiet_day, quiet_hour


def on_quiet_days(x: pd.Series, quiet_day: pd.Series) -> pd.Series:
    """Daily series restricted to the quiet days."""
    return x[quiet_day.reindex(x.index, fill_value=False).astype(bool)]


def noise_and_tracking(m, comb: Combiner, cands, quiet_hour, quiet_day):
    """1-2. Counting noise (high-frequency hourly part) and tracking of ch8 (daily, quiet days), observed vs
    Poisson, for every channel alone. Adds the columns to `m`; returns the daily x_rel and counts of ch8."""
    x8, n8 = comb.daily(["ch8"])
    for c in cands:
        xh, ch = comb.hf([c])
        q = quiet_hour & xh.notna() & (ch > 0)
        m.loc[c, "median_counts_hour"] = float(ch[q].median())
        m.loc[c, "noise_hf_observed"] = robust_std(xh[q])
        m.loc[c, "noise_hf_poisson"] = float((1 / np.sqrt(ch[q])).median())
        x, n = comb.daily([c])
        m.loc[c, "median_counts_day"] = float(on_quiet_days(n, quiet_day).median())
        m.loc[c, "sigma_day_total"] = robust_std(on_quiet_days(x, quiet_day))
        if c != "ch8":
            d = on_quiet_days(x - x8, quiet_day).dropna()
            m.loc[c, "tracking_observed"] = robust_std(d)
            m.loc[c, "tracking_poisson"] = float(np.sqrt(1 / n[d.index] + 1 / n8[d.index]).median())
    m["noise_ratio"] = m["noise_hf_observed"] / m["noise_hf_poisson"]
    m["tracking_ratio"] = m["tracking_observed"] / m["tracking_poisson"]
    return x8, n8


def sep_contamination(m, h, cands, bad_hour):
    """3. Response to SEPs: 95th percentile of x_rel and share of z > 3 in the SEP-flagged in-scope hours,
    relative to ch8. Adds the columns to `m`."""
    sep_h = h["in_scope"].astype(bool) & h["sep_flag"].astype(bool)
    for c in cands:
        xr = h[f"{c}_xrel"].where(~bad_hour[c])
        m.loc[c, "sep_p95_xrel"] = float(xr[sep_h].quantile(0.95))
        m.loc[c, "sep_frac_z_gt3"] = float((h[f"{c}_z"].where(~bad_hour[c])[sep_h] > 3).mean())
    m["sep_ratio_to_ch8"] = m["sep_p95_xrel"] / m.loc["ch8", "sep_p95_xrel"]


def channel_groups(m, cands, cs):
    """Groups for the FD-response criterion: single channels are too noisy on a few events, so the electron and
    DD channels without spikes are summed per PSA group; ch8, hi and custom channels stay alone.
    Returns {group: channels} and {channel: its group}."""
    clean = [c for c in cands if m.loc[c, "spike_frac"] <= cs["spike_frac_max"]]
    groups = {"ch8": ["ch8"]}
    for g in ["e", "dd"]:
        gc = [c for c in clean if group(c) == g]
        if gc:
            groups[g] = gc
    for c in cands:
        if group(c) in ("hi", "cu"):
            groups[c] = [c]
    group_of = {c: (c if group(c) in ("hi", "cu") else ("ch8" if c == "ch8" else group(c)))
                for c in cands}
    return groups, group_of


def fd_response_step(m, comb: Combiner, cands, groups, group_of, ref, h, tables: Path):
    """4. FD response on the reference events per group (criterion) and per channel (info only); writes
    chsel_fd_response_{groups,channels}.csv and adds the median depth ratio and lag vs ch8 to `m`."""
    fd_g = fd_response({g: comb.xrel_hourly(gc) for g, gc in groups.items()}, ref, h)
    fd_c = fd_response({c: comb.xrel_hourly([c]) for c in cands}, ref, h)
    fd_g.to_csv(tables / "chsel_fd_response_groups.csv", index=False)
    fd_c.to_csv(tables / "chsel_fd_response_channels.csv", index=False)
    agg_g = fd_g.groupby("series").agg(depth_ratio=("depth_ratio", "median"),
                                       lag_h=("lag_h", "median"))
    agg_c = fd_c.groupby("series").agg(depth_ratio=("depth_ratio", "median"),
                                       lag_h=("lag_h", "median"))
    m["fd_group"] = [group_of[c] for c in cands]
    m["fd_group_depth_ratio"] = m["fd_group"].map(agg_g["depth_ratio"])
    m["fd_group_lag_h"] = m["fd_group"].map(agg_g["lag_h"])
    m["fd_channel_depth_ratio"] = agg_c["depth_ratio"]
    m["fd_channel_lag_h"] = agg_c["lag_h"]


def independence(m, mins, quiet_hour, bad_hour, tables: Path):
    """5. Correlation of the per-minute count residuals (counts minus their hourly mean) on quiet hours without
    spikes, and var/mean of the residuals (fano_minute, added to `m`). Writes chsel_corr_minute.csv.
    Returns the correlation matrix and the quiet minutes used."""
    print("Minute-level residual correlations ...")
    hour_of = mins.index.floor("1h")
    keep = quiet_hour.reindex(hour_of, fill_value=False).to_numpy() & \
        mins.notna().all(axis=1).to_numpy() & ~bad_hour.reindex(hour_of).any(axis=1).to_numpy()
    mq = mins[keep]
    resid = mq - mq.groupby(mq.index.floor("1h")).transform("mean")
    corr = resid.corr()
    m["fano_minute"] = resid.var() / mq.mean() * 60 / 59   # within-hour demeaning: 1 dof of 60
    corr.round(4).to_csv(tables / "chsel_corr_minute.csv")
    print(f"  {len(mq):,} quiet minutes without spikes")
    return corr, mq


def screen_fail(m, c: str, cs: dict) -> str:
    """Reasons why channel c fails the criteria Q-4 ("" if it passes). Written as `not x <= limit` so that a
    NaN metric counts as a failure."""
    r = []
    if m.loc[c, "spike_frac"] > cs["spike_frac_max"]:
        r.append(f"spikes in {m.loc[c, 'spike_frac']:.1%} of minutes "
                 f"({m.loc[c, 'spike_first'][:10]} -> {m.loc[c, 'spike_last'][:10]})")
    if not m.loc[c, "noise_ratio"] <= cs["noise_ratio_max"]:
        r.append(f"counting noise x{m.loc[c, 'noise_ratio']:.2f} Poisson")
    if c != "ch8" and not m.loc[c, "tracking_ratio"] <= cs["tracking_ratio_max"]:
        r.append(f"tracking x{m.loc[c, 'tracking_ratio']:.2f}")
    if not m.loc[c, "sep_ratio_to_ch8"] <= cs["sep_ratio_max"]:
        r.append(f"SEP x{m.loc[c, 'sep_ratio_to_ch8']:.1f} ch8")
    if not m.loc[c, "fd_group_depth_ratio"] >= cs["fd_ratio_min"]:
        r.append(f"FD depth {m.loc[c, 'fd_group_depth_ratio']:.2f} of ch8 ({m.loc[c, 'fd_group']})")
    if not abs(m.loc[c, "fd_group_lag_h"]) <= cs["fd_lag_max_h"]:
        r.append(f"FD lag {m.loc[c, 'fd_group_lag_h']:+.0f} h ({m.loc[c, 'fd_group']})")
    return "; ".join(r)


def noise_hf(comb: Combiner, chans, quiet_hour) -> float:
    """Observed hourly counting noise of the summed channels (robust std of the high-frequency x_rel)."""
    xh, _ = comb.hf(chans)
    return robust_std(xh[quiet_hour])


def greedy_selection(m, comb: Combiner, corr, eligible, quiet_hour, cs):
    """6. Greedy forward selection from ch8: at each step add the eligible channel that most reduces the counting
    noise of the sum, skipping the channels correlated (> corr_max) with a selected one; stop when the relative
    gain is below greedy_min_gain.
    Returns the selected channels, one row per step (noise observed and Poisson) and {skipped channel: reason}."""
    sel = ["ch8"]
    rows = [{"step": 0, "added": "ch8", "noise_hf_observed": noise_hf(comb, sel, quiet_hour),
             "noise_hf_poisson": m.loc["ch8", "noise_hf_poisson"]}]
    skipped = {}
    print("Greedy selection ...")
    while True:
        best, best_s = None, None
        for c in eligible:
            if c in sel or c in skipped:
                continue
            rmax = corr.loc[c, sel].abs().max()
            if rmax > cs["corr_max"]:
                skipped[c] = f"corr {rmax:.2f} with {corr.loc[c, sel].abs().idxmax()}"
                continue
            s = noise_hf(comb, sel + [c], quiet_hour)
            if best_s is None or s < best_s:
                best, best_s = c, s
        cur = rows[-1]["noise_hf_observed"]
        if best is None or (cur - best_s) / cur < cs["greedy_min_gain"]:
            break
        sel.append(best)
        rows.append({"step": len(sel) - 1, "added": best, "noise_hf_observed": best_s,
                     "noise_hf_poisson": float(1 / np.sqrt(m.loc[sel, "median_counts_hour"].sum()))})
        print(f"  + {best:5s} hourly counting noise = {best_s:.4f}")
    return sel, rows, skipped


def final_checks(comb: Combiner, mq, sel, x8, quiet_hour, quiet_day, ref, rows):
    """Checks of the combined channel: var/mean of the summed minute counts (~1 if no double counting), noise at
    6 h, daily scatter on quiet days and daily FD depth on the reference events, vs ch8 alone.
    Returns the summary table, the depth table, the 6 h x_rel of ch8 / combined and their 6 h noise."""
    s_sum = mq[sel].sum(axis=1)
    r_sum = s_sum - s_sum.groupby(s_sum.index.floor("1h")).transform("mean")
    fano_sum = float(r_sum.var() / s_sum.mean() * 60 / 59)
    x_sel, _ = comb.daily(sel)
    xs_6h = {lab: (lambda r, b: (r / b - 1).resample("6h").mean())(*comb.xrel(ch)[:2])
             for lab, ch in [("ch8", ["ch8"]), ("combined", sel)]}
    # noise from the differences of consecutive quiet 6 h bins (/sqrt 2): insensitive to the slow variations
    quiet_6h = quiet_hour.resample("6h").min().astype(bool)
    noise_6h = {lab: robust_std(x.diff()[quiet_6h & quiet_6h.shift(1, fill_value=False)]) / np.sqrt(2)
                for lab, x in xs_6h.items()}
    chk = []
    for name, a, b in ref:
        w = (x_sel.index >= a.floor("1D")) & (x_sel.index < b)
        chk.append({"event": name, "depth_ch8_daily": float(x8[w].min()),
                    "depth_combined_daily": float(x_sel[w].min())})
    chk = pd.DataFrame(chk)
    summary = pd.DataFrame([
        {"quantity": "selected channels", "value": " + ".join(sel)},
        {"quantity": "var/mean of summed minute counts (1 = no double counting)",
         "value": f"{fano_sum:.3f}"},
        {"quantity": "hourly counting noise ch8 -> combined",
         "value": f"{rows[0]['noise_hf_observed']:.2%} -> {rows[-1]['noise_hf_observed']:.2%}"},
        {"quantity": "6 h noise (quiet, robust) ch8 -> combined",
         "value": f"{noise_6h['ch8']:.2%} -> {noise_6h['combined']:.2%} (from 6 h differences)"},
        {"quantity": "daily total scatter on quiet days ch8 -> combined (incl. real GCR variability)",
         "value": f"{robust_std(on_quiet_days(x8, quiet_day)):.2%} -> "
                  f"{robust_std(on_quiet_days(x_sel, quiet_day)):.2%}"},
    ])
    return summary, chk, xs_6h, noise_6h


# ----------------------------------------------------------------------------------------------------
# Figures (results/figures/chsel_*; what each one shows: NOTES §2.4)
# ----------------------------------------------------------------------------------------------------
def scatter_groups(ax, df, xcol, ycol, gp):
    """Scatter of the channels coloured by PSA group (groups `gp`), with the LABELLED channels annotated."""
    for g in gp:
        sub = df[df.group == g]
        if sub[[xcol, ycol]].dropna().empty:
            continue
        ax.scatter(sub[xcol], sub[ycol], s=36, color=GROUP_COLORS[g], edgecolor="white",
                   lw=0.8, label=GROUP_NAMES[g], zorder=3)
    for c in LABELLED:
        if c in df.index and np.isfinite(df.loc[c, xcol]) and np.isfinite(df.loc[c, ycol]):
            ax.annotate(c, (df.loc[c, xcol], df.loc[c, ycol]), xytext=(4, 3),
                        textcoords="offset points", fontsize=7)


def fig_noise_tracking(ok, cs, gp, figdir):
    """F1: counting noise and tracking of ch8, observed vs Poisson (channels without spikes)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), layout="constrained")
    ax = axes[0]
    xx = np.array([ok.noise_hf_poisson.min() * 0.8, ok.noise_hf_poisson.max() * 1.25]) * 100
    ax.plot(xx, xx, color=MUTED, lw=1, ls="--", label="Poisson (ratio 1)")
    ax.plot(xx, cs["noise_ratio_max"] * xx, color=MUTED, lw=0.8, ls=":",
            label=f"exclusion limit (ratio {cs['noise_ratio_max']})")
    d = ok.assign(px=ok.noise_hf_poisson * 100, py=ok.noise_hf_observed * 100)
    scatter_groups(ax, d, "px", "py", gp)
    ax.set(xscale="log", yscale="log", xlabel=r"Poisson noise $1/\sqrt{N}$ per hour [%]",
           ylabel=r"observed hourly noise of $x_\mathrm{rel}$ [%]",
           title="(a) Counting noise (high-frequency part)")
    plain_log(ax)
    ax.legend(loc="upper left")
    ax = axes[1]
    d = ok.drop(index="ch8").assign(px=lambda t: t.tracking_poisson * 100,
                                    py=lambda t: t.tracking_observed * 100)
    xx = np.array([d.px.min() * 0.8, d.px.max() * 1.25])
    ax.plot(xx, xx, color=MUTED, lw=1, ls="--")
    ax.plot(xx, cs["tracking_ratio_max"] * xx, color=MUTED, lw=0.8, ls=":")
    scatter_groups(ax, d, "px", "py", gp)
    ax.set(xscale="log", yscale="log", xlabel=r"Poisson $\sqrt{1/N + 1/N_\mathrm{ch8}}$ per day [%]",
           ylabel=r"robust std of daily $x_\mathrm{rel} - x_\mathrm{rel}^\mathrm{ch8}$ [%]",
           title="(b) Tracking of ch8 on quiet days")
    plain_log(ax)
    save(fig, figdir, "chsel_noise_tracking")


def fig_corr(corr, cands, period, figdir):
    """F2: minute residual correlation, with separators between PSA groups."""
    order = sorted(cands, key=chan_order)
    cm = corr.loc[order, order].to_numpy().copy()
    np.fill_diagonal(cm, np.nan)
    vmax = float(np.nanmax(np.abs(cm)))
    fig, ax = plt.subplots(figsize=(6.8, 6.0), layout="constrained")
    im = ax.imshow(cm, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.grid(False)
    grp = [group(c) for c in order]
    for i in range(1, len(order)):
        if grp[i] != grp[i - 1]:
            ax.axhline(i - 0.5, color=INK, lw=0.6)
            ax.axvline(i - 0.5, color=INK, lw=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("correlation of per-minute count residuals")
    ax.set_title(f"Shared counts between channels (quiet minutes, {period})")
    save(fig, figdir, "chsel_corr_minute")


def fig_fd_vs_sep(ok, cs, gp, figdir):
    """F3: FD depth of the channel group vs SEP response, with the two exclusion limits."""
    fig, ax = plt.subplots(figsize=(5.0, 4.1), layout="constrained")
    d = ok.assign(px=ok.fd_group_depth_ratio, py=ok.sep_ratio_to_ch8)
    ax.axvline(cs["fd_ratio_min"], color=MUTED, lw=0.8, ls=":")
    ax.axhline(cs["sep_ratio_max"], color=MUTED, lw=0.8, ls=":")
    scatter_groups(ax, d, "px", "py", gp)
    ax.set(xlabel="FD depth of the channel group / FD depth of ch8", yscale="log",
           ylabel=r"SEP response (95th pct of $x_\mathrm{rel}$) / ch8",
           title="FD signal vs SEP contamination")
    plain_log(ax, "y")
    ax.legend(loc="lower left")
    save(fig, figdir, "chsel_fd_vs_sep")


def fig_reference_events(comb: Combiner, groups, cands, sel, ref, sep, figdir):
    """F4: reference events, 6 h means of x_rel per group and combined (symlog: SEP peaks visible)."""
    show = {"ch8": (["ch8"], GROUP_COLORS["ch"])}
    if "e" in groups:
        show[f"ELECTRONS ({len(groups['e'])} ch.)"] = (groups["e"], GROUP_COLORS["e"])
    if "dd" in groups:
        show[f"DD ({len(groups['dd'])} sensors)"] = (groups["dd"], GROUP_COLORS["dd"])
    if "hi2" in cands:
        show["hi2"] = (["hi2"], GROUP_COLORS["hi"])
    show[f"combined ({len(sel)} ch.)"] = (sel, COMBINED_COLOR)
    series = {lab: (comb.xrel_hourly(ch).resample("6h").mean() * 100, col)
              for lab, (ch, col) in show.items()}
    fig, axes = plt.subplots(len(ref), 1, figsize=(7.2, 2.5 * len(ref)), layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (name, a, b) in zip(axes, ref):
        a0, b0 = a - pd.Timedelta("3D"), b + pd.Timedelta("1D")
        sp = sep[a0:b0]
        for t in sp[sp].index:
            ax.axvspan(t, t + pd.Timedelta("1h"), color=SEP_SHADE, lw=0, zorder=0)
        top = max(float(s[a0:b0].max()) for s, _ in series.values())
        for lab, (s, col) in series.items():
            ax.plot(s[a0:b0].index, s[a0:b0], color=col, label=lab,
                    lw=2.0 if lab.startswith("combined") else 1.1,
                    zorder=3 if lab.startswith("combined") else 2)
        symlog_y(ax, -25, top)
        ax.set_xlim(a0, b0)
        ax.set_ylabel(r"$x_\mathrm{rel}$, 6 h mean [%]")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_title(f"{name} 2025", loc="left", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(color=SEP_SHADE, label="SEP-flagged hours"))
    fig.legend(handles=handles, ncol=6, loc="outside lower center", fontsize=8)
    fig.suptitle("Reference FDs of 2025 (y axis linear up to +20%, logarithmic above)", fontsize=10)
    save(fig, figdir, "chsel_reference_events")


def fig_greedy(gpath, figdir):
    """F5: counting noise of the combined channel along the greedy path, observed vs Poisson."""
    fig, ax = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
    k = gpath["step"].to_numpy()
    ax.plot(k, gpath.noise_hf_observed * 100, marker="o", ms=5, color=COMBINED_COLOR,
            label="observed (quiet hours)")
    ax.plot(k, gpath.noise_hf_poisson * 100, marker="s", ms=4, color=MUTED, ls="--",
            label=r"Poisson $1/\sqrt{\sum N}$")
    ax.set_xticks(k, ["ch8"] + [f"+ {c}" for c in gpath["added"][1:]], rotation=45, fontsize=8)
    ax.set(xlabel="channel added (greedy order)", ylabel="hourly counting noise [%]",
           title="Counting noise of the combined channel", ylim=(0, None))
    ax.legend()
    save(fig, figdir, "chsel_greedy")


def fig_period(xs_6h, noise_6h, scope, ref, sel, cfg, period, figdir):
    """F6: the analysis period at 6 h, ch8 alone vs combined (same y scale, symlog so SEP peaks stay in the
    frame)."""
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True, layout="constrained")
    in6 = scope.resample("6h").min().astype(bool)
    xs_plot = {lab: x[in6.reindex(x.index, fill_value=False)] * 100 for lab, x in xs_6h.items()}
    top = max(float(x.max()) for x in xs_plot.values())
    for ax, (lab, col) in zip(axes, [("ch8", GROUP_COLORS["ch"]), ("combined", COMBINED_COLOR)]):
        x = xs_plot[lab]
        for _, a, b in ref:
            ax.axvspan(a, b, color=NEUTRAL, lw=0, zorder=0)
        ax.plot(x.index, x, color=col, lw=0.9)
        symlog_y(ax, -20, top)
        title = "ch8 alone" if lab == "ch8" else f"combined: {' + '.join(sel)}"
        ax.set_title(f"{title}  (6 h noise {noise_6h[lab]:.1%})", loc="left", fontsize=9)
        ax.set_ylabel(r"$x_\mathrm{rel}$, 6 h mean [%]")
    axes[1].set_xlim(pd.Timestamp(cfg["period"]["start"], tz="UTC"),
                     pd.Timestamp(cfg["period"]["end"], tz="UTC") + pd.Timedelta("1D"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle(f"{period}: ch8 alone vs combined GCR channel\n"
                 "(grey bands = reference FDs; y axis linear up to +20%, logarithmic above)",
                 fontsize=10)
    save(fig, figdir, "chsel_2025_ch8_vs_combined")


def main():
    """Every criterion of the channel choice, its tables and figures."""
    cfg = load_config()
    cs = cfg["channel_selection"]
    tables, figdir = path(cfg, "tables_dir"), path(cfg, "figures_dir")
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    h = pd.read_parquet(path(cfg, "psa_hourly"))
    cands = [c for c in cfg["psa"]["gcr_candidates"] if f"{c}_rate" in h]
    scope = h["in_scope"].astype(bool)
    sep = h["sep_flag"].astype(bool)

    print("Loading minute counts ...")
    mins = pd.read_parquet(path(cfg, "psa_minutes"), columns=cands).astype("float64")
    m, bad_hour = data_quality(mins, h, cands, cs, pd.Timestamp(cfg["period"]["start"], tz="UTC"))
    comb = Combiner(h, cfg, bad_hour)
    period = (f"{pd.Timestamp(cfg['period']['start']):%m/%Y}-"
              f"{pd.Timestamp(cfg['period']['end']):%m/%Y}")  # analysis scope, for labels

    ref = reference_events(cs)
    quiet_day, quiet_hour = quiet_masks(h, ref)
    print(f"Quiet days in {period} (no SEP flag, outside the reference FDs): {int(quiet_day.sum())}")

    x8, _ = noise_and_tracking(m, comb, cands, quiet_hour, quiet_day)
    sep_contamination(m, h, cands, bad_hour)
    groups, group_of = channel_groups(m, cands, cs)
    fd_response_step(m, comb, cands, groups, group_of, ref, h, tables)
    corr, mq = independence(m, mins, quiet_hour, bad_hour, tables)

    m["screen_fail"] = [screen_fail(m, c, cs) for c in cands]
    eligible = [c for c in cands if c != "ch8" and not m.loc[c, "screen_fail"]]
    sel, rows, skipped = greedy_selection(m, comb, corr, eligible, quiet_hour, cs)
    gpath = pd.DataFrame(rows)
    gpath.to_csv(tables / "chsel_greedy.csv", index=False)
    m["selected"] = m.index.isin(sel)
    m["skipped_corr"] = pd.Series(skipped)
    m.to_csv(tables / "chsel_metrics.csv", float_format="%.5g")

    summary, chk, xs_6h, noise_6h = final_checks(comb, mq, sel, x8, quiet_hour, quiet_day, ref, rows)
    summary.to_csv(tables / "chsel_summary.csv", index=False)
    chk.to_csv(tables / "chsel_combined_check.csv", index=False)

    print("Figures ...")
    gp = [g for g in GROUP_COLORS if any(group(c) == g for c in cands)]
    ok = m[m.spike_frac <= cs["spike_frac_max"]]
    fig_noise_tracking(ok, cs, gp, figdir)
    fig_corr(corr, cands, period, figdir)
    fig_fd_vs_sep(ok, cs, gp, figdir)
    fig_reference_events(comb, groups, cands, sel, ref, sep, figdir)
    fig_greedy(gpath, figdir)
    fig_period(xs_6h, noise_6h, scope, ref, sel, cfg, period, figdir)

    print("\n" + summary.to_string(index=False))
    print("\nExcluded by screening:")
    for c in cands:
        if m.loc[c, "screen_fail"]:
            print(f"  {c:5s} {m.loc[c, 'screen_fail']}")
    print("Eligible but skipped (shared counts):", skipped or "none")
    print(chk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
