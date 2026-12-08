"""Step 9: comparison of synthetic-FD injectors (NOTES §6.3): which one gives the RANGE of cases the
models must learn, not the most "ideal" FDs.

Usage (from the repo root; one variant per run, ~1 min each, then the summary):
    python scripts/09_injector_study.py --variant V0 [--n 300]
    python scripts/09_injector_study.py --variant REAL           # the real B1 candidates, same measures
    python scripts/09_injector_study.py --summary
Input : data/interim/radem_psa_hourly.parquet, results/tables/candidates_B1_gcr.csv, config `synthetic`
Output: results/tables/injector_study_<variant>.csv, injector_study_summary.csv,
        injector_sep_episodes.csv; results/figures/injector_study_*.{png,pdf} (scripts/09b_injector_summary.py)

Variants (all inject into the hourly counts of ch8, the electron part of gcr, hi2, ch1, ch2 and then
recompute baselines, x_rel, z and the SEP flags with the code of the real pipeline,
preprocessing.derive_hourly, so the flags of synthetic data behave as on real data):
  V0      v1 injector: linear fall 2-24 h + exponential recovery 2-10 d, depth 1-20 %, two steps 50/50
          8 h apart (p 0.4), same depth in every channel, no SEP, quiet hosts
  V1      v2 shapes (config `synthetic.fd`): depth 1-30 %, main phase 2-72 h, two steps with random
          share and delay, plateau, recovery 1-12 d, pre-decrease, per-channel depth; no SEP, quiet hosts
  V2      V1 + SEP before the onset with p 0.5 (amplitudes and time scales of real SEP episodes)
  V3      V2 + any background (not only quiet periods) + a second FD during the recovery (p 0.15)
  V4      V3 + slow main phases (p 0.3, onset -> bottom 36-120 h: long ejecta passage, CIR-like)
  V4G     V4 without the SEP episodes within +-14 d of the reference FDs (gold set) in the bootstrap pool
  V5      V4G + boost of the SEP amplitudes (p 0.25, x1-100 on ch1/ch2/hi2, square root of it on gcr/ch8)
  SEPONLY real SEP-like episodes and NO FD (hard negatives): how often does B1 fire?
  NULL    no injection, any background: B1 false alarms near a random time
Measures per event: B1 detection (onset within +-24 h of the true onset) and onset error; observed
depth, onset -> minimum time, recovery half-time, SEP before (ch1 peak ratio), masked hours, SEP tail,
measured with the same function on real candidates (variant REAL). The real candidates are B1
detections (they include artefacts) and include the 4 reference FDs of the gold set: they are used only
to check that the synthetic range COVERS them, never to fit the injector to single events.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import dataset as dsm  # noqa: E402
from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.detection import threshold_detector  # noqa: E402
from radem_fd.utils import load_script  # noqa: E402

H = pd.Timedelta("1h")
COLS = ["ch1_counts", "ch1_rate", "ch2_counts", "ch2_rate", "ch8_counts", "ch8_rate", "hi2_counts", "hi2_rate",
        "gcr_counts", "gcr_rate", "n_valid_ch", "n_valid_hi", "n_valid_gcr", "ch8_baseline", "hi2_baseline",
        "gcr_baseline"]


def b1_onsets(wr: pd.DataFrame) -> pd.DataFrame:
    """B1 onsets on a (re)derived window, as scripts/02 (24 h centred mean of gcr x_rel without sep_gcr hours, -3 %
    for 12 h).

    Args:
        wr: derived window.
    Returns:
        Candidate table of detection.threshold_detector.
    """
    x = wr["gcr_xrel"].where(~wr["sep_gcr"].astype(bool)).rolling(24, center=True, min_periods=18).mean()
    return threshold_detector(x, -0.03, 12)


def measure(wr: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Observed properties of an event with onset t, on the (re)derived window."""
    y = dsm.drop_curve(wr, t)
    seg = y.loc[t:t + 5 * 24 * H].dropna()
    out = {"obs_depth": np.nan, "obs_tmin_h": np.nan, "obs_rec_h": np.nan}
    if len(seg):
        tm = seg.idxmin()
        dep = -float(seg.min())
        out.update(obs_depth=dep, obs_tmin_h=(tm - t) / H)
        after = y.loc[tm:t + 12 * 24 * H]
        up = after[after > -dep / 2]
        out["obs_rec_h"] = (up.index[0] - tm) / H if len(up) else 240.0
    r1 = wr["ch1_rate"]
    q1 = r1.loc[t - 10 * 24 * H:t - 72 * H].median()
    out["sep_ratio"] = float(r1.loc[t - 72 * H:t + 6 * H].max() / q1) if q1 and np.isfinite(q1) else np.nan
    out["sep_flag_before"] = bool(wr["sep_flag"].loc[t - 72 * H:t].any())
    out["masked_frac"] = float(wr["sep_gcr"].loc[t - 24 * H:t + 24 * H].mean())
    out["onset_in_tail"] = bool(wr["sep_tail"].loc[t - 6 * H:t + 6 * H].any()) if "sep_tail" in wr else False
    return out


def host_hours(h: pd.DataFrame, cfg: dict, mode: str) -> pd.DatetimeIndex:
    """Possible onset hours: full window inside the scope, enough valid gcr hours, far from real events."""
    hc = cfg["synthetic"]["hosts"]
    before, after = hc["window_before_d"] * 24 * H, hc["window_after_d"] * 24 * H
    idx = h.index
    ok = pd.Series(True, index=idx)
    ok &= (idx - before >= idx[0]) & (idx + after <= idx[-1])
    ok &= h["in_scope"].astype(bool)
    valid = h["gcr_counts"].notna().astype(float)
    win = int((before + after) / H)
    frac = valid.rolling(win, min_periods=1).mean().shift(-int(after / H))
    ok &= (frac >= hc["min_valid_frac"]).fillna(False)
    cand = pd.read_csv(path(cfg, "tables_dir") / "candidates_B1_gcr.csv", parse_dates=["onset"])
    real = list(cand.loc[cand["depth"] < hc["strong_depth"], "onset"])
    real += [pd.Timestamp(e["start"], tz="UTC") for e in cfg["channel_selection"]["reference_fds"]]
    pad = hc["exclude_around_d"] * 24 * H
    for t in real:
        ok &= ~((idx > t - pad) & (idx < t + pad))
    if mode == "quiet":
        sep = h["sep_flag"].astype(float)
        near = sep.rolling(int(17 * 24), min_periods=1).max().shift(-10 * 24).fillna(1)  # -7 d .. +10 d
        ok &= near == 0
    return idx[ok.to_numpy()]


VARIANTS = {
    "V0": dict(fd="v1", sep=0.0, hosts="quiet", second=0.0),
    "V1": dict(fd="v2", sep=0.0, hosts="quiet", second=0.0),
    "V2": dict(fd="v2", sep=None, hosts="quiet", second=0.0),
    "V3": dict(fd="v2", sep=None, hosts="any", second=None),
    "V4": dict(fd="v2", sep=None, hosts="any", second=None, fd_over={"slow_prob": 0.3}),
    "V4G": dict(fd="v2", sep=None, hosts="any", second=None, fd_over={"slow_prob": 0.3}, no_gold_sep=True),
    "V5": dict(fd="v2", sep=None, hosts="any", second=None, fd_over={"slow_prob": 0.3}, no_gold_sep=True,
               sep_over={"boost_prob": 0.25}),
    "SEPONLY": dict(fd=None, sep=1.0, hosts="quiet", second=0.0),
    "NULL": dict(fd=None, sep=0.0, hosts="any", second=0.0),
}


def run_variant(name: str, n: int, cfg: dict, h: pd.DataFrame, sigma: float, episodes: pd.DataFrame) -> pd.DataFrame:
    """n injections of one injector variant into random hosts, each detected with B1 and measured (`measure`).

    Args:
        name: variant (key of VARIANTS); n: number of injections.
        cfg: configuration; h: real hourly table; sigma: `synthetic.quiet_gcr_sigma`; episodes: real SEP episodes.
    Returns:
        One row per injection: injected parameters, B1 detection and onset error, measured properties of the
        detected event (det_*).
    """
    sc = cfg["synthetic"]
    v = VARIANTS[name]
    rng = np.random.default_rng(sc["seed"] + list(VARIANTS).index(name))
    hosts = host_hours(h, cfg, v["hosts"])
    print(f"{name}: {len(hosts)} possible onset hours ({v['hosts']} hosts)")
    hc = sc["hosts"]
    before, after = hc["window_before_d"] * 24 * H, hc["window_after_d"] * 24 * H
    p_sep = sc["sep"]["prob"] if v["sep"] is None else v["sep"]
    p_2 = sc["second_fd_prob"] if v["second"] is None else v["second"]
    fdc = {**sc["fd"], "slow_prob": 0.0, **v.get("fd_over", {})}  # V1-V3: no slow class
    sepc = {**sc["sep"], "boost_prob": 0.0, **v.get("sep_over", {})}  # boost only in V5
    if v.get("no_gold_sep"):
        gold = [pd.Timestamp(e["start"], tz="UTC") for e in cfg["channel_selection"]["reference_fds"]]
        episodes = syn.sep_pool(episodes, gold, days=14)
        print(f"  SEP pool without the gold-set episodes: {len(episodes)} episodes")
    rows = []
    for i in range(n):
        t = hosts[int(rng.integers(len(hosts)))]
        w = h.loc[t - before:t + after, COLS + ["in_scope"]]
        if v["fd"] == "v1":
            q = syn.sample_params(rng, {"amplitude": sc["amplitude"], "fall_time_h": sc["fall_time_h"],
                                        "recovery_tau_d": sc["recovery_tau_d"], "two_step_prob": sc["two_step_prob"]})
            fd = {"depth": q["amplitude"], "fall_h": q["fall_h"], "tau_d": q["tau_d"], "two_step": q["two_step"],
                  "step_frac": 0.5, "step_delay_h": 8.0, "plateau_h": 0.0, "pre_depth": 0.0, "pre_h": 1.0,
                  "ratio": {"ch8": 1.0, "electrons": 1.0, "hi2": 1.0, "ch1": 1.0, "ch2": 1.0}}
        elif v["fd"] == "v2":
            fd = syn.sample_fd_v2(rng, fdc)
        else:
            fd = None
        sep = syn.sample_sep_v2(rng, sepc, episodes) if rng.random() < p_sep else None
        wi = syn.inject_v2(w, t, fd, sep, rng) if (fd is not None or sep is not None) else w
        t2 = None
        if fd is not None and rng.random() < p_2:
            t2 = t + _hours(rng, sc["second_fd_after_h"])
            fd2 = syn.sample_fd_v2(rng, fdc)
            fd2["depth"] = fd["depth"] * float(rng.uniform(*sc["second_fd_depth_ratio"]))
            wi = syn.inject_v2(wi, t2, fd2, None, rng)
        wr = syn.rederive(wi, cfg, sigma)
        c = b1_onsets(wr)
        near = c[(c["onset"] >= t - 48 * H) & (c["onset"] <= t + 96 * H)] if len(c) else c
        hit = near[(near["onset"] - t).abs() <= 24 * H] if len(near) else near
        row = {"variant": name, "onset": t, "has_fd": fd is not None, "has_sep": sep is not None,
               "second_fd": t2 is not None, "n_b1_near": len(near), "detected": len(hit) > 0}
        if fd is not None:
            row.update(depth_ch8=fd["depth"], depth_gcr=syn.combined_depth(w, fd),
                       fall_h=fd["fall_h"], tau_d=fd["tau_d"], two_step=fd["two_step"],
                       plateau_h=fd["plateau_h"], pre=fd["pre_depth"] > 0, slow=fd.get("slow", False),
                       bottom_h=syn.fd_depth_v2(np.array([0.0]), fd)[1] + fd["plateau_h"])
        if sep is not None:
            row.update(sep_lead_h=sep["lead_h"], sep_gcr_amp=sep["amp"]["gcr"], sep_ch1_amp=sep["amp"]["ch1"])
        if len(hit):
            td = hit.iloc[(hit["onset"] - t).abs().argmin()]["onset"]
            row["onset_err_h"] = (td - t) / H
            row.update({f"det_{k}": val for k, val in measure(wr, td).items()})
        row.update({f"true_{k}": val for k, val in measure(wr, t).items()})
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}")
    return pd.DataFrame(rows)


def _hours(rng, rng_range):
    """Uniform random duration in [lo, hi] hours, as a Timedelta."""
    return float(rng.uniform(*rng_range)) * H


def run_real(cfg, h, sigma):
    """The real B1 candidates measured exactly like the synthetic events (window re-derived)."""
    hc = cfg["synthetic"]["hosts"]
    before, after = hc["window_before_d"] * 24 * H, hc["window_after_d"] * 24 * H
    cand = pd.read_csv(path(cfg, "tables_dir") / "candidates_B1_gcr.csv", parse_dates=["onset"])
    ref = [pd.Timestamp(e["start"], tz="UTC") for e in cfg["channel_selection"]["reference_fds"]]
    rows = []
    for _, c in cand.iterrows():
        t = c["onset"]
        w = h.loc[max(t - before, h.index[0]):t + after, COLS + ["in_scope"]]
        wr = syn.rederive(w, cfg, sigma)
        m = measure(wr, t)
        rows.append({"variant": "REAL", "onset": t, "b1_depth": c["depth"], "detected": True,
                     "reference_fd": any(abs((t - r) / H) < 72 for r in ref),
                     **{f"det_{k}": val for k, val in m.items()}})
    return pd.DataFrame(rows)


def main():
    """One injector variant (or the real FDs, or only the summary) -> results/tables/injector_study_<variant>.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS) + ["REAL"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    tables = path(cfg, "tables_dir")
    if args.summary:
        load_script("09b_injector_summary.py", "s9").summary(cfg)
        return
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    sigma = syn.quiet_gcr_sigma(h)
    episodes = syn.load_sep_episodes(h, tables / "injector_sep_episodes.csv")
    print(f"sigma of gcr_z on quiet hours {sigma:.2f}; {len(episodes)} real SEP episodes")
    if args.variant == "REAL":
        out = run_real(cfg, h, sigma)
    else:
        out = run_variant(args.variant, args.n, cfg, h, sigma, episodes)
    f = tables / f"injector_study_{args.variant}.csv"
    out.to_csv(f, index=False)
    print(f"Saved {f}: {len(out)} rows; detected {out['detected'].mean():.0%}")


if __name__ == "__main__":
    main()
