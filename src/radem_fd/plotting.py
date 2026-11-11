"""Standard plots (same layout as the tutors' quick-look: SEP channels on top, GCR channel below)."""
import matplotlib.pyplot as plt
import pandas as pd


def plot_event(hourly: pd.DataFrame, center: pd.Timestamp, days: float = 14,
               sep_cols=("ch1_rate", "ch2_rate"), gcr_col="ch8_rate", xrel_col="ch8_xrel",
               predicted: list[pd.Timestamp] | None = None, title: str = ""):
    """3 panels: (1) low-energy channels (SEP context), (2) ch8 rate, (3) % deviation from baseline."""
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
