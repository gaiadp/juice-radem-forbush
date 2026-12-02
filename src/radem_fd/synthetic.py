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
                         a * np.exp(-np.maximum(dt - fall, 0.0) / (tau_d * 24.0))))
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


# =====================================================================================================
# Injector v2 (22/11, NOTES §6.3): wider FD shapes, SEP before the FD, per-channel response, and the
# baselines / flags of the injected window recomputed with the SAME code as the real data
# (preprocessing.derive_hourly). Works on the hourly PSA table (counts are integers in Config 2).
# =====================================================================================================

# channels of the hourly table that the injector changes; "gcr_rest" = gcr minus its ch8 part
V2_CHANNELS = ("ch1", "ch2", "ch8", "hi2", "gcr")


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_fd_v2(rng: np.random.Generator, c: dict) -> dict:
    """Random FD parameters for the v2 profile from the config block `synthetic.fd` (ranges)."""
    slow = rng.random() < c.get("slow_prob", 0.0)  # slow main phase (long ejecta passage, CIR-like)
    p = {"depth": _logu(rng, *c["depth"]),
         "fall_h": _logu(rng, *c["slow_fall_h"]) if slow else _logu(rng, *c["fall_h"]), "slow": bool(slow),
         "tau_d": _logu(rng, *c["tau_d"]), "two_step": bool(rng.random() < c["two_step_prob"]),
         "step_frac": float(rng.uniform(*c["step_frac"])), "step_delay_h": _logu(rng, *c["step_delay_h"]),
         "plateau_h": _logu(rng, *c["plateau_h"]) if rng.random() < c["plateau_prob"] else 0.0,
         "pre_depth": float(rng.uniform(*c["pre_depth"])) if rng.random() < c["pre_prob"] else 0.0,
         "pre_h": float(rng.uniform(*c["pre_h"]))}
    r = c["channel_ratio"]  # depth of each channel relative to ch8 (uniform ranges)
    p["ratio"] = {k: float(rng.uniform(*v)) for k, v in r.items()}
    return p


def fd_depth_v2(t_h: np.ndarray, p: dict) -> tuple[np.ndarray, float]:
    """Relative decrease d(t) >= 0 of the v2 profile (factor f = 1 - ratio * d) and the time of the
    bottom (h). Main phase = one linear ramp, or two ramps (shock/sheath, then ejecta: Cane 2000) of
    step_frac and 1 - step_frac of the depth, the second starting step_delay_h later; optional plateau;
    exponential recovery with tau_d; optional small pre-decrease (loss cone) before the onset."""
    t = np.asarray(t_h, dtype=float)
    A = p["depth"]
    if p["two_step"]:
        a1, a2 = p["step_frac"] * A, (1 - p["step_frac"]) * A
        f1 = f2 = p["fall_h"] / 2
        d2 = p["step_delay_h"]
    else:
        a1, a2, f1, f2, d2 = A, 0.0, p["fall_h"], 1.0, 0.0
    ramp = lambda t0, a, fall: a * np.clip((t - t0) / fall, 0, 1)  # noqa: E731
    bottom = max(f1, d2 + f2) if a2 > 0 else f1
    end_plateau = bottom + p["plateau_h"]
    d = ramp(0.0, a1, f1) + (ramp(d2, a2, f2) if a2 > 0 else 0.0)
    d = np.where(t > end_plateau, A * np.exp(-np.maximum(t - end_plateau, 0.0) / (24.0 * p["tau_d"])), d)
    if p.get("pre_depth", 0) > 0:
        pre = (t >= -p["pre_h"]) & (t < 0)
        d = np.where(pre, p["pre_depth"] * (t + p["pre_h"]) / p["pre_h"], d)
    return np.clip(d, 0, 0.95), bottom


def sample_sep_v2(rng: np.random.Generator, c: dict, episodes: pd.DataFrame) -> dict:
    """SEP before the FD: amplitudes and time scales of a REAL SEP episode of the data (bootstrap,
    table `episodes`, NOTES §2.5), each jittered by a log-normal factor; lead time before the FD onset
    from the config block `synthetic.sep`."""
    e = episodes.iloc[int(rng.integers(len(episodes)))]
    j = lambda: float(np.exp(rng.normal(0, c["jitter_ln"])))  # noqa: E731
    amp = j()
    # optional boost (extrapolation to SEPs larger than the episodes of the pool, e.g. when the big
    # episodes next to gold-set FDs are left out): low-energy channels x b, GCR channels x b**gcr_exp
    b = _logu(rng, 1.0, c["boost_max"]) if rng.random() < c.get("boost_prob", 0.0) else 1.0
    bg = b ** c.get("boost_gcr_exp", 0.5)
    med = episodes.median(numeric_only=True)
    val = lambda k: float(e[k]) if np.isfinite(e[k]) else float(med[k])  # noqa: E731
    gcr = val("gcr_pk") * amp * bg
    ch8 = gcr * float(rng.uniform(*c["ch8_over_gcr"]))
    return {"lead_h": _logu(rng, *c["lead_h"]), "rise_h": max(1.0, val("ch1_rise") * j()), "boost": b,
            "amp": {"ch1": val("ch1_pk") * amp * b, "ch2": val("ch2_pk") * amp * b,
                    "hi2": val("hi2_pk") * amp * b, "ch8": ch8, "gcr": gcr},
            "efold_h": {"ch1": max(2.0, val("ch1_efold") * j()), "ch2": max(2.0, val("ch2_efold") * j()),
                        "hi2": max(1.0, val("hi2_efold") * j()), "ch8": max(1.0, val("gcr_efold") * j()),
                        "gcr": max(1.0, val("gcr_efold") * j())},
            "episode": str(e["start"])}


def sep_shape(t_h: np.ndarray, start_h: float, rise_h: float, efold_h: float) -> np.ndarray:
    """Normalised SEP time profile (peak 1): linear rise, exponential decay."""
    t = np.asarray(t_h, dtype=float) - start_h
    return np.where(t < 0, 0.0, np.where(t < rise_h, t / rise_h, np.exp(-np.maximum(t - rise_h, 0.0) / efold_h)))


def _quiet_rate(w: pd.DataFrame, c: str, onset: pd.Timestamp) -> pd.Series:
    """Expected undisturbed rate of channel c (counts/min) in the window: its causal baseline if the
    table has one, else the median of the 10 days before the onset."""
    if f"{c}_baseline" in w and w[f"{c}_baseline"].notna().any():
        return w[f"{c}_baseline"].ffill().bfill()
    pre = w[f"{c}_rate"].loc[onset - pd.Timedelta("10D"):onset - pd.Timedelta("1h")].median()
    return pd.Series(pre, index=w.index)


def inject_v2(w: pd.DataFrame, onset: pd.Timestamp, fd: dict | None, sep: dict | None,
              rng: np.random.Generator) -> pd.DataFrame:
    """Inject an FD (binomial thinning, NOTES §6.3) and/or an SEP (added Poisson counts) into the
    hourly counts of the window `w` (columns {c}_counts, {c}_rate, n_valid_*). The gcr counts are split
    into their ch8 part and the rest (ELECTRONS), thinned separately with their own depth ratio.
    Returns a copy with counts and rates updated; baselines and flags must then be recomputed
    (`rederive`)."""
    out = w.copy()
    t_h = np.asarray((out.index - onset) / pd.Timedelta("1h"), dtype=float)
    nvc = {"ch1": "n_valid_ch", "ch2": "n_valid_ch", "ch8": "n_valid_ch", "hi2": "n_valid_hi",
           "gcr": "n_valid_gcr"}
    d = fd_depth_v2(t_h, fd)[0] if fd is not None else np.zeros(len(t_h))
    ratio = fd["ratio"] if fd is not None else {}
    f = {c: 1 - ratio.get(c, 1.0) * d for c in ("ch1", "ch2", "ch8", "hi2")}
    f_rest = 1 - ratio.get("electrons", 1.0) * d

    def thin(n, fac):
        n = np.asarray(n, dtype=float)
        ok = np.isfinite(n)
        res = n.copy()
        res[ok] = rng.binomial(n[ok].astype(np.int64), np.clip(fac[ok] if np.ndim(fac) else fac, 0, 1))
        return res

    def sep_add(c, n):
        if sep is None:
            return np.zeros(len(n))
        q = _quiet_rate(w, c, onset).to_numpy() * out[nvc[c]].to_numpy()
        lam = q * sep["amp"][c] * sep_shape(t_h, -sep["lead_h"], sep["rise_h"], sep["efold_h"][c])
        lam = np.where(np.isfinite(lam) & np.isfinite(n), np.clip(lam, 0, None), 0.0)
        return rng.poisson(lam).astype(float)

    # ch8 part of gcr: the same minutes when the coverage is the same (almost always), else scaled
    ch8 = out["ch8_counts"].to_numpy(dtype=float)
    same = out["n_valid_gcr"].to_numpy() == out["n_valid_ch"].to_numpy()
    nv_ch = out["n_valid_ch"].to_numpy(dtype=float)
    scale = np.divide(out["n_valid_gcr"].to_numpy(dtype=float), nv_ch, out=np.zeros(len(nv_ch)), where=nv_ch > 0)
    ch8_in_gcr = np.where(same, ch8, np.round(ch8 * scale))
    rest = np.clip(out["gcr_counts"].to_numpy(dtype=float) - ch8_in_gcr, 0, None)
    new = {}
    for c in ("ch1", "ch2", "hi2"):
        new[c] = thin(out[f"{c}_counts"], f[c]) + sep_add(c, out[f"{c}_counts"].to_numpy())
    ch8_new = thin(ch8, f["ch8"])
    ch8_in_gcr_new = np.where(same, ch8_new, thin(ch8_in_gcr, f["ch8"]))
    # SEP excess of gcr = ch8 part + electron part, consistent with the sampled gcr amplitude
    if sep is not None:
        q8 = _quiet_rate(w, "ch8", onset).to_numpy()
        qg = _quiet_rate(w, "gcr", onset).to_numpy()
        shape = sep_shape(t_h, -sep["lead_h"], sep["rise_h"], sep["efold_h"]["gcr"])
        a_rest = np.clip((sep["amp"]["gcr"] * qg - sep["amp"]["ch8"] * q8) / np.clip(qg - q8, 1e-9, None), 0, None)
        lam8 = q8 * out["n_valid_ch"].to_numpy() * sep["amp"]["ch8"] * shape
        lam_r = (qg - q8) * out["n_valid_gcr"].to_numpy() * a_rest * shape
        add8 = rng.poisson(np.where(np.isfinite(lam8), np.clip(lam8, 0, None), 0)).astype(float)
        add_r = rng.poisson(np.where(np.isfinite(lam_r), np.clip(lam_r, 0, None), 0)).astype(float)
        add8_in_gcr = np.where(same, add8, np.round(add8 * scale))
    else:
        add8 = add_r = add8_in_gcr = 0.0
    new["ch8"] = ch8_new + add8
    gcr_new = ch8_in_gcr_new + thin(rest, f_rest) + add8_in_gcr + add_r
    new["gcr"] = np.where(np.isfinite(out["gcr_counts"].to_numpy(dtype=float)), gcr_new, np.nan)
    for c, n in new.items():
        out[f"{c}_counts"] = n
        out[f"{c}_rate"] = n / out[nvc[c]].where(out[nvc[c]] > 0)
    return out


def rederive(w: pd.DataFrame, cfg: dict, sigma_gcr: float) -> pd.DataFrame:
    """Recompute baselines, x_rel, z and the SEP flags of a (possibly injected) window with the code of
    the real pipeline (preprocessing.derive_hourly), for ch8, hi2 and gcr."""
    from .preprocessing import derive_hourly
    base = w.drop(columns=[c for c in w.columns if c.endswith(("_baseline", "_xrel", "_z"))
                           or c in ("sep_flag", "sep_gcr", "sep_tail")])
    der, _ = derive_hourly(base, cfg, ["ch8", "hi2", "gcr"], {"ch8": "ch", "hi2": "hi", "gcr": "gcr"},
                           sigma_gcr=sigma_gcr)
    return pd.concat([base, der], axis=1)


def sep_episodes(h: pd.DataFrame, merge_gap_h: int = 12, min_hours: int = 3) -> pd.DataFrame:
    """Real SEP episodes of the hourly table (runs of sep_flag merged across gaps < merge_gap_h): peak
    relative excess (3 h mean, vs the median of the 4 days before) of ch1, ch2, hi2, gcr, rise time of
    ch1 (from 10% of the peak) and e-folding decay time of each channel. Input of `sample_sep_v2`."""
    s = h[h["in_scope"]] if "in_scope" in h else h
    on = np.flatnonzero(s["sep_flag"].to_numpy())
    runs = []
    if len(on):
        a = p = on[0]
        for k in on[1:]:
            if k - p > merge_gap_h:
                runs.append((a, p))
                a = k
            p = k
        runs.append((a, p))
    rows = []
    for a, b in runs:
        if b - a + 1 < min_hours:
            continue
        t0 = s.index[a]
        w = s.loc[t0 - pd.Timedelta("24h"):s.index[b] + pd.Timedelta("72h")]
        row = {"start": t0, "dur_h": b - a + 1}
        for c in ("ch1", "ch2", "hi2", "gcr"):
            pre = s[f"{c}_rate"].loc[t0 - pd.Timedelta("4D"):t0 - pd.Timedelta("2h")].median()
            x = (w[f"{c}_rate"] / pre - 1).rolling(3, center=True, min_periods=2).mean()
            if not np.isfinite(pre) or pre <= 0 or x.isna().all():
                row.update({f"{c}_pk": np.nan, f"{c}_rise": np.nan, f"{c}_efold": np.nan})
                continue
            pk, amp = x.idxmax(), x.max()
            up = x.loc[:pk][x.loc[:pk] > 0.1 * amp]
            down = x.loc[pk:][x.loc[pk:] < np.exp(-1) * amp]
            row.update({f"{c}_pk": amp,
                        f"{c}_rise": (pk - up.index[0]) / pd.Timedelta("1h") if len(up) else np.nan,
                        f"{c}_efold": (down.index[0] - pk) / pd.Timedelta("1h") if len(down) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def sep_pool(episodes: pd.DataFrame, gold_onsets, days: float = 14) -> pd.DataFrame:
    """SEP episodes usable for training: those within +-days of a gold-set event are left out (config
    synthetic.sep.exclude_gold), so the SEP context of a test event never appears in the training set."""
    gold = [pd.Timestamp(g) for g in gold_onsets]
    far = [all(abs((pd.Timestamp(t) - g) / pd.Timedelta("1D")) > days for g in gold) for t in episodes["start"]]
    return episodes[far].reset_index(drop=True)
