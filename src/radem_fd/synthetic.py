"""Injection of synthetic Forbush decreases into real quiet RADEM periods (NOTES.md §6.3)."""
import numpy as np
import pandas as pd


def fd_profile(t_h: np.ndarray, onset_h: float, amplitude: float, fall_h: float,
               tau_d: float, two_step: bool = False, step_frac: float = 0.5,
               step_delay_h: float = 8.0) -> np.ndarray:
    """Multiplicative factor f(t) <= 1: linear fall to (1-amplitude) in fall_h hours,
    then exponential recovery with time constant tau_d days. Optional two-step shape
    (shock + ejecta, Cane 2000): first step = step_frac*amplitude, second after step_delay_h.
    """
    def one(t0, a, fall):
        dt = t_h - t0
        depth = np.where(dt < 0, 0.0, np.where(dt < fall, a * dt / fall,
                         a * np.exp(-(dt - fall) / (tau_d * 24.0))))
        return depth

    if two_step:
        depth = one(onset_h, step_frac * amplitude, fall_h / 2) + \
                one(onset_h + step_delay_h, (1 - step_frac) * amplitude, fall_h / 2)
    else:
        depth = one(onset_h, amplitude, fall_h)
    return 1.0 - np.clip(depth, 0, 0.95)


def sample_params(rng: np.random.Generator, cfg: dict) -> dict:
    lo, hi = cfg["amplitude"]
    return dict(
        amplitude=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        fall_h=float(rng.uniform(*cfg["fall_time_h"])),
        tau_d=float(rng.uniform(*cfg["recovery_tau_d"])),
        two_step=bool(rng.random() < cfg["two_step_prob"]),
    )


def inject(counts: pd.DataFrame, onset: pd.Timestamp, params: dict,
           channels: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Inject an FD into hourly COUNTS by binomial thinning: Binomial(N, f) keeps the data
    exactly Poisson with mean f*lambda (f <= 1), so noise stays realistic.

    TODO: scale the amplitude per channel as P_i^-gamma (rigidity dependence, NOTES.md §2.4).
    """
    out = counts.copy()
    t_h = (out.index - onset) / pd.Timedelta("1h")
    f = fd_profile(np.asarray(t_h, dtype=float), 0.0, **params)
    for c in channels:
        n = out[c].to_numpy()
        ok = ~np.isnan(n)
        n_new = n.copy()
        n_new[ok] = rng.binomial(n[ok].astype(np.int64), f[ok])
        out[c] = n_new
    return out


# TODO: hard negatives -> CIR-like slow decreases, SEP spikes alone, configuration jumps.
