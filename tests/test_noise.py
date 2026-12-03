"""Tests of the noise model and of B2 "whitened" (noise.py, detection.matched_filter_scan red_modes). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import noise  # noqa: E402
from radem_fd.detection import fd_shape, matched_filter_scan  # noqa: E402

AMP, ELL = 4e-4, 54.0
IDX = pd.date_range("2025-01-01", periods=6000, freq="1h", tz="UTC")


def _red_series(seed, n=len(IDX)):
    """Matern 3/2 Gaussian process sampled exactly each hour from its state-space form (a 2-dimensional
    linear stochastic differential equation, lambda = sqrt(3) / ell): continuous over the whole series."""
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)
    lam = np.sqrt(3.0) / ELL
    F = np.array([[0.0, 1.0], [-lam ** 2, -2.0 * lam]])
    A = expm(F)                                                         # 1 h step
    P = np.diag([AMP, lam ** 2 * AMP])                                  # stationary covariance of (f, f')
    Q = np.linalg.cholesky(P - A @ P @ A.T)
    s = np.linalg.cholesky(P) @ rng.normal(size=2)
    out = np.empty(n)
    for i in range(n):
        out[i] = s[0]
        s = A @ s + Q @ rng.normal(size=2)
    return out


def _counts(seed, red=True, fd_at=None, depth=0.0, lam=3000.0):
    rng = np.random.default_rng(seed + 100)
    x = _red_series(seed) if red else np.zeros(len(IDX))
    mu = lam * (1 + x)
    if fd_at is not None:
        mu = mu * (1 - depth * fd_shape(np.arange(len(IDX)) + 0.5 - fd_at, 10.0, 60.0))
    return pd.Series(rng.poisson(mu).astype(float), index=IDX), pd.Series(60.0, index=IDX)


def test_kernel_fit_recovers_the_parameters():
    rng = np.random.default_rng(0)
    x = np.concatenate([_red_series(s) for s in range(3)])
    x = x + rng.normal(0, np.sqrt(3e-4), len(x))                        # white part
    acov = noise.autocovariance(x, 120)
    fit = noise.fit_red_kernel(acov, 96)
    assert abs(fit["amp"] / AMP - 1) < 0.35 and abs(fit["ell_h"] / ELL - 1) < 0.35
    assert abs(fit["white"] / 3e-4 - 1) < 0.25


def test_modes_are_orthonormal_and_ordered():
    U, lam = noise.red_modes(AMP, ELL, 240, 20)
    assert U.shape == (240, 20) and np.allclose(U.T @ U, np.eye(20), atol=1e-10)
    assert (np.diff(lam) <= 0).all() and lam[0] > 50 * lam[10]


def test_tiny_red_variance_gives_back_the_white_noise_filter():
    N, n = _counts(1, red=False)
    U, lam = noise.red_modes(AMP, ELL, 240, 20)
    a = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0)
    b = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0, red_modes=U, red_var=lam * 1e-9)
    ok = a["T"].notna()
    assert np.allclose(a.loc[ok, "T"], b.loc[ok, "T"], atol=1e-3)


def test_whitened_score_is_calibrated_in_red_noise():
    N, n = _counts(2)
    U, lam = noise.red_modes(AMP, ELL, 240, 20)
    T_white = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0)["T"].iloc[300:-300]
    T_red = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0, red_modes=U, red_var=lam)["T"].iloc[300:-300]
    assert T_white.std() > 2.5                                          # white-noise weights: far from N(0, 1)
    assert 0.8 < T_red.std() < 1.25 and abs(T_red.mean()) < 0.3


def test_whitened_depth_is_unbiased_and_its_error_is_honest():
    """Depth of a 4 % FD in red noise: both fits are unbiased; the white-noise fit reports an error far below
    the real scatter of the estimates, the whitened fit reports about the right one."""
    U, lam = noise.red_modes(AMP, ELL, 240, 20)
    t0 = 3000
    da, ea, db, eb = [], [], [], []
    for seed in range(16):
        N, n = _counts(10 + seed, fd_at=t0, depth=0.04)
        a = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0).iloc[t0]
        b = matched_filter_scan(N, n, fall_h=10, tau_h=60, phi=1.0, red_modes=U, red_var=lam).iloc[t0]
        da.append(a["depth"]); ea.append(a["depth_err"]); db.append(b["depth"]); eb.append(b["depth_err"])
    assert abs(np.mean(db) - 0.04) < 0.01
    assert np.std(da) / np.mean(ea) > 3                                 # white-noise error far too small
    assert 0.6 < np.std(db) / np.mean(eb) < 1.6                          # whitened error about right
    assert np.std(db) < np.std(da)                                       # and the estimate scatters less
