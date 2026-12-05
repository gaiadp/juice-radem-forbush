"""Noise model of the GCR rate for B2 "whitened" (prewhitened matched filter, NOTES §7 B2).

The hourly relative deviations x_t = y_t / ref_t - 1 of a GCR channel (ref = centred rolling median over a
solar rotation) have two parts: counting noise, independent from hour to hour (white), and the slow GCR
variations, correlated over days (red). Their autocovariance is
    gamma(0) = k(0) + sigma_white^2,     gamma(tau) = k(tau) for tau >= 1 h,
with k a smooth kernel. We use the Matern 3/2 kernel, smooth and positive definite by construction:
    k(tau) = a (1 + sqrt(3) tau / ell) exp(-sqrt(3) tau / ell),
fitted on the lags 1 .. max_fit_lag h (the 27-day reference makes the autocovariance negative beyond
~100 h, where the local linear background of B2 takes over).
Over a B2 window of n hours, K_ij = k(|i - j|) = sum_j lambda_j u_j u_j^T: a few principal modes
(Karhunen-Loeve) carry nearly all of it. detection.matched_filter_scan adds them to the background with a
Gaussian prior of variance lambda_j level^2, which is the generalised least-squares fit with covariance
D + level^2 K (Henderson's mixed-model equations / Woodbury identity).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd


def relative_deviation(rate: pd.Series, mask=None, ref_days: float = 27) -> pd.Series:
    """Relative deviation x_t = rate_t / ref_t - 1 of a GCR rate from its slow reference.

    ref = centred rolling median over ref_days days of the rate without the masked hours (a solar rotation by
    default, so that the slow GCR variations shorter than it stay in x).

    Args:
        rate: hourly rate.
        mask: hours to leave out (True = masked, e.g. SEP flags), or None.
        ref_days: window of the reference (days).
    Returns:
        Hourly x; masked hours and gaps are NaN.
    """
    r = rate.copy().astype(float)
    if mask is not None:
        r[np.asarray(mask, dtype=bool)] = np.nan
    win = int(ref_days * 24)
    ref = r.rolling(win, center=True, min_periods=win // 4).median()
    return r / ref - 1


def autocovariance(x, max_lag: int) -> np.ndarray:
    """Autocovariance of a series with gaps: gamma(tau) = mean over the valid pairs of (x_t - mean)(x_{t+tau} - mean).

    Args:
        x: hourly values (NaN = missing).
        max_lag: number of lags.
    Returns:
        gamma(0) ... gamma(max_lag - 1).
    """
    a = np.asarray(x, dtype=float)
    a = a - np.nanmean(a)
    out = np.empty(max_lag)
    for k in range(max_lag):
        p = a[: len(a) - k] * a[k:]
        out[k] = np.nanmean(p)
    return out


def matern32(tau, amp: float, ell_h: float) -> np.ndarray:
    """Matern 3/2 kernel a (1 + sqrt(3) tau / ell) exp(-sqrt(3) tau / ell).

    Args:
        tau: lags (hours).
        amp: variance a at lag 0; ell_h: correlation length (hours).
    Returns:
        k(tau), same shape as tau.
    """
    z = np.sqrt(3.0) * np.abs(np.asarray(tau, dtype=float)) / ell_h
    return amp * (1.0 + z) * np.exp(-z)


def fit_red_kernel(acov: np.ndarray, max_fit_lag: int = 96) -> dict:
    """Fit of the Matern 3/2 kernel to the autocovariance at lags 1 .. max_fit_lag (relative least squares). Lag 0
    is left out because it also contains the white counting noise.

    Args:
        acov: autocovariance (`autocovariance`), lag 0 first.
        max_fit_lag: largest lag of the fit (hours).
    Returns:
        Dict amp, ell_h, white (= gamma(0) - k(0), variance of the white noise), rms_rel (relative rms error of
        the fit).
    """
    from scipy.optimize import least_squares

    lags = np.arange(1, min(max_fit_lag, len(acov) - 1) + 1)
    g = acov[lags]
    ok = g > 0
    res = least_squares(lambda p: (matern32(lags[ok], *p) - g[ok]) / g[ok], [g[ok][0], 48.0],
                        bounds=([0, 1.0], [np.inf, 5000.0]))
    amp, ell = res.x
    rms = float(np.sqrt(np.mean(((matern32(lags[ok], amp, ell) - g[ok]) / g[ok]) ** 2)))
    return {"amp": float(amp), "ell_h": float(ell), "white": float(acov[0] - amp), "rms_rel": rms}


@lru_cache(maxsize=16)
def red_modes(amp: float, ell_h: float, length: int, n_modes: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Principal modes of the kernel matrix K_ij = k(|i - j|) over a window of `length` hours.

    Args:
        amp, ell_h: kernel parameters (`fit_red_kernel`).
        length: window length (hours).
        n_modes: number of modes kept.
    Returns:
        U (length x n_modes, orthonormal columns) and the variances lambda (n_modes), largest first.
    """
    i = np.arange(length)
    K = matern32(i[:, None] - i[None, :], amp, ell_h)
    lam, U = np.linalg.eigh(K)
    order = np.argsort(lam)[::-1][:n_modes]
    lam, U = lam[order], U[:, order]
    U = U * np.sign(U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])])   # deterministic signs
    U.setflags(write=False)
    lam.setflags(write=False)
    return U, lam


def b2_modes(noise_cfg: dict, pre_h: int = 72, post_h: int = 168) -> tuple[np.ndarray, np.ndarray]:
    """Red-noise modes for a B2 window (`red_modes`), from the config block detection.b2_noise.

    Args:
        noise_cfg: config detection.b2_noise (amp, ell_h, n_modes).
        pre_h, post_h: hours of the B2 window before / after the onset.
    Returns:
        U and lambda of `red_modes` for a window of pre_h + post_h hours.
    """
    return red_modes(float(noise_cfg["amp"]), float(noise_cfg["ell_h"]), int(pre_h + post_h),
                     int(noise_cfg.get("n_modes", 20)))
