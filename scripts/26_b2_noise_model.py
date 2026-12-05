"""Step 26: noise model of the gcr rate for B2 "whitened" (prewhitened matched filter, NOTES §7 B2).

Estimates, on the in-scope hours without SEP flags, the autocovariance of the relative deviations from a
27-day centred median, splits it into counting noise (white, lag 0 only) and slow GCR variations (red), fits
a Matern 3/2 kernel to the red part (lags 1 .. --max-fit-lag h) and checks the calibration of the B2 score:
robust std of T on quiet hours with the white-noise weights of B2 and with the red-noise modes (should be ~1
if the model is right; one template, fall 10 h / recovery 2.5 d, so that T is not a maximum over shapes).
The fitted values go into config `detection.b2_noise` (by hand, so that every run uses the same model).

Usage (from the repo root):
    python scripts/26_b2_noise_model.py [--channel gcr] [--max-fit-lag 96] [--n-modes 20]
Input : data/interim/radem_psa_hourly.parquet
Output: results/tables/b2_noise_acov.csv (lag, measured autocovariance, kernel), b2_noise_model.csv (fit, modes,
        calibration of T), results/figures/b2_noise_acov.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import noise  # noqa: E402
from radem_fd.calibration import PHI, group_of  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.detection import matched_filter_scan  # noqa: E402
from radem_fd.preprocessing import robust_std as pp_robust_std  # noqa: E402

SEP_FLAGS = ("sep_flag", "sep_gcr", "sep_tail")


def robust_std(a) -> float:
    """preprocessing.robust_std of the finite values of `a` (inf dropped too)."""
    a = np.asarray(a, dtype=float)
    return pp_robust_std(a[np.isfinite(a)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="gcr")
    ap.add_argument("--max-fit-lag", type=int, default=96)
    ap.add_argument("--n-modes", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config()
    c = args.channel
    h = pd.read_parquet(path(cfg, "psa_hourly")).asfreq("1h")
    flags = np.zeros(len(h), dtype=bool)
    for f in SEP_FLAGS:
        flags |= h[f].astype("boolean").fillna(False).to_numpy(dtype=bool)
    scope = h["in_scope"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    nv = h[f"n_valid_{group_of(c)}"]
    rate = h[f"{c}_counts"] / nv.where(nv > 0)
    quiet = scope & ~flags
    x = noise.relative_deviation(rate, ~quiet)
    acov = noise.autocovariance(x, 240)
    fit = noise.fit_red_kernel(acov, args.max_fit_lag)
    pois = float(np.nanmedian(1.0 / h[f"{c}_counts"].where(pd.Series(quiet, index=h.index))))
    U, lam = noise.red_modes(fit["amp"], fit["ell_h"], 240, args.n_modes)
    print(f"{c}: {int(quiet.sum())} quiet hours; var(x) {acov[0]:.3e}; red kernel (Matern 3/2): amp {fit['amp']:.3e} "
          f"(slow variations {np.sqrt(fit['amp']) * 100:.2f} %), ell {fit['ell_h']:.1f} h, rms rel error "
          f"{fit['rms_rel']:.3f}; white {fit['white']:.3e} = {fit['white'] / pois:.2f} x Poisson ({pois:.3e})")
    print("eigenvalues of the window kernel / white variance:", np.round(lam / fit["white"], 2).tolist())

    mask = pd.Series(h["sep_gcr"].astype("boolean").fillna(False).to_numpy(dtype=bool), index=h.index)
    kw = {"fall_h": 10.0, "tau_h": 60.0, "phi": PHI.get(c, 1.0)}
    T_white = matched_filter_scan(h[f"{c}_counts"], nv, mask, **kw)["T"]
    T_red = matched_filter_scan(h[f"{c}_counts"], nv, mask, red_modes=U, red_var=lam, **kw)["T"]
    q = pd.Series(quiet, index=h.index)
    s_white, s_red = robust_std(T_white[q]), robust_std(T_red[q])
    print(f"robust std of T on quiet hours (template 10 h / 2.5 d): white-noise B2 {s_white:.2f}, whitened {s_red:.2f}; "
          f"fraction |T| > 3: {np.mean(np.abs(T_white[q].dropna()) > 3):.3f} / {np.mean(np.abs(T_red[q].dropna()) > 3):.3f}")

    tables = path(cfg, "tables_dir")
    lags = np.arange(240)
    pd.DataFrame({"lag_h": lags, "acov": acov, "red_kernel": noise.matern32(lags, fit["amp"], fit["ell_h"])}).to_csv(
        tables / "b2_noise_acov.csv", index=False, float_format="%.4e")
    pd.DataFrame([{"channel": c, **fit, "poisson": pois, "n_modes": args.n_modes,
                   "lambda_first5_over_white": " ".join(f"{v:.1f}" for v in lam[:5] / fit["white"]),
                   "T_robust_std_white": s_white, "T_robust_std_whitened": s_red}]).to_csv(
        tables / "b2_noise_model.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    a.plot(lags[1:], acov[1:] * 1e4, color="#5f5f5f", lw=1.2, label="measured (quiet hours)")
    a.plot(lags, noise.matern32(lags, fit["amp"], fit["ell_h"]) * 1e4, color="#257de0", lw=2,
           label=f"Matérn 3/2: amp {fit['amp'] * 1e4:.1f}e-4, ℓ {fit['ell_h']:.0f} h")
    a.axhline(0, color="#5f5f5f", lw=0.8)
    a.axvline(args.max_fit_lag, color="#5f5f5f", lw=0.8, ls=":")
    a.set_xlabel("lag (h)")
    a.set_ylabel("autocovariance of x (×1e-4)")
    a.set_title(f"{c}: slow GCR variations (white part {fit['white'] * 1e4:.1f}e-4 at lag 0)", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
        b.spines[sp].set_visible(False)
    b.semilogy(np.arange(1, len(lam) + 1), lam / fit["white"], "o-", color="#257de0", ms=4, lw=1.5)
    b.axhline(1, color="#5f5f5f", lw=0.8, ls=":")
    b.set_xlabel("mode of the 240 h window")
    b.set_ylabel("variance / white variance")
    b.set_title(f"principal modes (robust std of T: {s_white:.2f} → {s_red:.2f})", fontsize=9, loc="left")
    out = path(cfg, "figures_dir") / "b2_noise_acov.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"config detection.b2_noise: {{amp: {fit['amp']:.3e}, ell_h: {fit['ell_h']:.1f}, n_modes: {args.n_modes}}}")
    print(f"Saved {tables / 'b2_noise_acov.csv'}, {tables / 'b2_noise_model.csv'}, {out}")


if __name__ == "__main__":
    main()
