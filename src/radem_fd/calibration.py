"""Threshold calibration of the detectors at a fixed false-alarm rate (NOTES §7.4), without labels.

- False alarms: mirror test. The hourly counts are reflected around a slow reference c (centred
  median of the rate over `days`): N' = 2 c n - N. On time scales shorter than the reference window,
  drops become rises and rises become drops, while the counting noise keeps its variance. A detector
  run UNCHANGED on the mirrored counts finds "decreases" that are the rises of the real data: if the
  slow GCR variations are symmetric in sign, their number is the number of false alarms of the
  detector at that threshold. Physical rises (SEPs not flagged, recovery overshoots, side lobes of
  strong events) make the estimate conservative. The SEP hours are removed in both runs (an SEP would
  become a deep fake decrease in the mirror).
- Recall: FDs injected into real backgrounds (synthetic.inject_v2), with the detectors in their
  normal configuration, at the threshold chosen on the false alarms; corrected for the chance
  coincidences with real candidates measured on the same hosts without injection.
Neither the NASA predictions nor the tutors' labels are used.
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .detection import (BANK_TAU_D, b2_candidates, coherence_z, matched_filter_bank, matched_filter_parts,
                        template_bank, threshold_detector)
from .preprocessing import causal_baseline

H = pd.Timedelta("1h")


@dataclass(frozen=True)
class Detector:
    """One detector configuration. thresholds: ordered from the most sensitive to the strictest
    (B0, B1: relative deviation, e.g. -0.03; B2: matched-filter score T).
    mask: flag columns whose hours the detector ignores in its normal configuration (normal_mask).
    B2 options: bank_fall_h = main phases of the bank (None = detection.BANK_FALL_H); quadratic =
    quadratic local background; shape_filter = drop the candidates whose best template falls for
    longer than its recovery e-folding time (fall_h > 24 tau_d); coherence_max (gcr only) = drop the
    candidates whose ch8 and electron depths disagree, |coherence_z| > coherence_max (b2_parts);
    whiten = B2 "whitened": the noise model of the slow GCR variations (config detection.b2_noise,
    noise.b2_modes) in the fit, so that T is ~N(0, 1) on quiet hours; combine_whitened = B2 OR whitened B2:
    score = max(T / s_white, T_whitened / s_whitened), the two scores divided by their robust std on quiet
    hours (detection.b2_noise.T_scale_white / T_scale_whitened); the other columns come from the larger one."""
    name: str
    kind: str  # "B0" (gaps version), "B1" or "B2"
    channel: str
    thresholds: tuple
    mask: tuple = ()
    bank_fall_h: tuple | None = None
    quadratic: bool = False
    shape_filter: bool = False
    coherence_max: float | None = None
    whiten: bool = False
    combine_whitened: bool = False


B1_THRESHOLDS = tuple(np.round(np.arange(-0.015, -0.1001, -0.0025), 4))
B2_THRESHOLDS = tuple(np.arange(3.0, 40.01, 0.5))
DETECTORS = (
    Detector("B0 ch8", "B0", "ch8", tuple(np.round(np.arange(-0.01, -0.1201, -0.005), 4))),
    Detector("B1 gcr", "B1", "gcr", B1_THRESHOLDS, mask=("sep_gcr",)),
    Detector("B1 ch8", "B1", "ch8", B1_THRESHOLDS, mask=("sep_gcr",)),
    Detector("B2 gcr", "B2", "gcr", B2_THRESHOLDS, mask=("sep_gcr",)),
    Detector("B2 ch8", "B2", "ch8", B2_THRESHOLDS, mask=("sep_gcr",)),
)
# overdispersion of the hourly counts (B2), var / mean of the differences of consecutive quiet hours
# (29/11): gcr 1.27, electron part 1.29, ch8 1.03; single channels: 1
PHI = {"gcr": 1.25, "electrons": 1.3}


def group_of(channel: str) -> str:
    """Detector head of a channel = prefix of its n_valid column (ch8 -> ch, gcr -> gcr).

    Args:
        channel: channel name.
    Returns:
        The group name.
    """
    return re.match(r"[a-z]+", channel).group(0)


def _bool(s: pd.Series | None, index) -> pd.Series:
    """Boolean flag on `index` (missing hours and a missing series = False)."""
    if s is None:
        return pd.Series(False, index=index)
    return s.reindex(index).astype("boolean").fillna(False).astype(bool)


def b2_parts(h: pd.DataFrame, scan: pd.DataFrame, mask: pd.Series | None, bank=None, **kwargs) -> pd.DataFrame:
    """B2 on ch8 and on the electron part of gcr (dataset.electron_counts) with the template chosen on gcr, and their
    coherence (`detection.coherence_z`, ch8 = reference).

    Args:
        h: hourly table.
        scan: matched_filter_bank of gcr (the chosen template of every hour).
        mask: hours to ignore.
        bank: template bank (None = default).
        **kwargs: other arguments of `detection.matched_filter_scan` (e.g. quadratic).
    Returns:
        T_ch8, depth_ch8, depth_err_ch8, the same for electrons, and coherence_z, on the index of scan.
    """
    from .dataset import electron_counts
    parts = {"ch8": (h["ch8_counts"], h["n_valid_ch"]), "electrons": (electron_counts(h), h["n_valid_gcr"])}
    out = matched_filter_parts(parts, scan, mask, phi=PHI, bank=bank, **kwargs)
    out["coherence_z"] = coherence_z(out["depth_ch8"], out["depth_err_ch8"], out["depth_electrons"],
                                     out["depth_err_electrons"])
    return out


def normal_mask(det: Detector, h: pd.DataFrame) -> pd.Series | None:
    """Hours ignored by the detector in its normal configuration: union of its mask columns.

    Args:
        det: detector; h: hourly table.
    Returns:
        Boolean series (missing columns ignored, NaN = False), None if the detector has no mask.
    """
    if not det.mask:
        return None
    m = pd.Series(False, index=h.index)
    for c in det.mask:
        m |= _bool(h.get(c), h.index)
    return m


def slow_reference(rate: pd.Series, mask: pd.Series | None = None, days: float = 27) -> pd.Series:
    """Centred rolling median of an hourly rate over `days`, without the hours in `mask`; interpolated over gaps.
    Reference of the mirror test.

    Args:
        rate: hourly rate on a regular index.
        mask: hours left out (e.g. SEP), or None.
        days: window (days).
    Returns:
        The reference on the index of rate.
    """
    win = int(days * 24)
    r = rate.where(~_bool(mask, rate.index))
    return r.rolling(win, center=True, min_periods=win // 4).median().interpolate(limit_direction="both")


def mirror_counts(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None = None,
                  days: float = 27) -> pd.Series:
    """Counts reflected around the slow reference c (`slow_reference` of the rate): N' = 2 c n - N.

    Args:
        counts, n_valid: hourly counts and valid minutes.
        mask: hours left out of the reference.
        days: window of the reference (days).
    Returns:
        Mirrored counts, clipped at 0, NaN where the counts are NaN.
    """
    rate = counts / n_valid.where(n_valid > 0)
    ref = slow_reference(rate, mask, days)
    return (2 * ref * n_valid - counts).clip(lower=0).where(counts.notna())


def mirror_table(h: pd.DataFrame, channels, mask: pd.Series | None = None, days: float = 27) -> pd.DataFrame:
    """Copy of the hourly table with the counts and rates of `channels` mirrored (`mirror_counts`). The flags
    (sep_flag, sep_gcr, ...) are those of the real data.

    Args:
        h: hourly table.
        channels: channels to mirror (e.g. ["ch8", "gcr"]).
        mask, days: as in `mirror_counts`.
    Returns:
        The mirrored table.
    """
    out = h.copy()
    for c in channels:
        nv = h[f"n_valid_{group_of(c)}"]
        out[f"{c}_counts"] = mirror_counts(h[f"{c}_counts"], nv, mask, days)
        out[f"{c}_rate"] = out[f"{c}_counts"] / nv.where(nv > 0)
    return out


# ---- detectors: a "score" computed once, then the candidates at any threshold --------------------

def b1_series(h: pd.DataFrame, channel: str, mask: pd.Series | None, cfg: dict,
              smooth_h: int = 24) -> pd.Series:
    """Smoothed x_rel of B1 recomputed from the counts as in the pipeline (preprocessing.derive_hourly: causal median
    of the previous baseline_days without the sep_flag hours, fixed min_periods, never across a configuration
    change), hours in `mask` removed before the centred smoothing (scripts/02_baseline_detection.py). Recomputed so
    that it also works on mirrored counts.

    Args:
        h: hourly table (real or mirrored).
        channel: channel of the detector.
        mask: hours removed before smoothing, or None.
        cfg: configuration (block `preprocessing`).
        smooth_h: width of the centred mean (hours).
    Returns:
        The smoothed hourly x_rel.
    """
    pc = cfg["preprocessing"]
    nv = h[f"n_valid_{group_of(channel)}"]
    rate = h[f"{channel}_counts"] / nv.where(nv > 0)
    min_periods = int(pc["baseline_min_frac"] * pc["baseline_days"] * 24)
    seg = h["config_id"].ffill().bfill() if "config_id" in h else None
    base = causal_baseline(rate, pc["baseline_days"], mask=_bool(h.get("sep_flag"), h.index),
                           segments=seg, min_periods=min_periods)
    x = (rate / base.where(base > 0) - 1).where(~_bool(mask, h.index))
    return x.rolling(smooth_h, center=True, min_periods=int(0.75 * smooth_h)).mean()


def detector_score(det: Detector, h: pd.DataFrame, mask: pd.Series | None, cfg: dict):
    """What the detector computes before thresholding: B1 the smoothed x_rel, B2 the bank scan (with the options of
    `det`: other bank, quadratic background, whitened or combined score, coherence columns), B0 (gaps version) the
    daily deviation. Hours in `mask` are removed (B0: counts set to NaN).

    Args:
        det: detector; h: hourly table (real or mirrored); mask: hours removed; cfg: configuration.
    Returns:
        Series (B1), scan table (B2) or daily table (B0), input of `detector_onsets`.
    """
    if det.kind == "B1":
        return b1_series(h, det.channel, mask, cfg)
    if det.kind == "B2":
        nv = h[f"n_valid_{group_of(det.channel)}"]
        bank = None if det.bank_fall_h is None else template_bank(fall_h=det.bank_fall_h, tau_d=BANK_TAU_D)
        red = {}
        if det.whiten or det.combine_whitened:
            from .noise import b2_modes
            U, lam = b2_modes(cfg["detection"]["b2_noise"])
            red = {"red_modes": U, "red_var": lam}
        scan = matched_filter_bank(h[f"{det.channel}_counts"], nv, mask=mask, bank=bank,
                                   phi=PHI.get(det.channel, 1.0), quadratic=det.quadratic,
                                   **(red if det.whiten else {}))
        if det.combine_whitened:
            nc = cfg["detection"]["b2_noise"]
            scan_w = matched_filter_bank(h[f"{det.channel}_counts"], nv, mask=mask, bank=bank,
                                         phi=PHI.get(det.channel, 1.0), quadratic=det.quadratic, **red)
            z1, z2 = scan["T"] / nc["T_scale_white"], scan_w["T"] / nc["T_scale_whitened"]
            use_w = (z2 > z1) | (z1.isna() & z2.notna())
            scan = scan.where(~use_w, scan_w)
            scan["T"] = np.fmax(z1, z2)
            scan["whitened"] = use_w
        if det.coherence_max is not None:
            scan = scan.join(b2_parts(h, scan, mask, bank=bank, quadratic=det.quadratic))
        return scan
    if det.kind == "B0":
        from .baseline_b0 import b0_deviation, daily_values
        b = cfg["b0"]
        hh = h
        if mask is not None:
            hh = h.copy()
            hh.loc[_bool(mask, h.index), f"{det.channel}_counts"] = np.nan
        d = daily_values(hh, det.channel, "gaps", b["min_coverage"])
        return b0_deviation(d["value"], b["baseline_days"], b["min_baseline_days"])
    raise ValueError(det.kind)


def detector_onsets(det: Detector, score, threshold: float, cfg: dict) -> pd.Series:
    """Candidate onsets of the detector at `threshold`.

    Args:
        det: detector; score: output of `detector_score`; threshold: detection threshold; cfg: configuration.
    Returns:
        UTC onset times.
    """
    if det.kind == "B1":
        c = threshold_detector(score, threshold, min_duration_h=12)
    elif det.kind == "B2":
        c = b2_candidates(score, threshold)
        if det.shape_filter and len(c):
            c = c[c["fall_h"] <= 24 * c["tau_d"]]
        if det.coherence_max is not None and len(c):
            c = c[~(c["coherence_z"].abs() > det.coherence_max)]  # NaN (one part missing): kept
    else:
        from .baseline_b0 import detect_b0
        b = cfg["b0"]
        c = detect_b0(score, threshold, b["min_days"], b["window_days"], b["merge_gap_d"])
    if not len(c):
        return pd.Series(pd.DatetimeIndex([], tz="UTC"))
    return pd.to_datetime(c["onset"], utc=True).reset_index(drop=True)


def window_onsets(det: Detector, wh: pd.DataFrame, threshold: float, cfg: dict,
                  history: pd.DataFrame | None = None, smooth_h: int = 24) -> pd.Series:
    """Candidate onsets of a rule detector on one window of the synthetic dataset (scripts/33_heldout_rules.py), in
    the configuration of its catalogue:
    - B1: the window's x_rel (causal baseline computed by the dataset builder over its warm-up, as
      preprocessing.derive_hourly), hours in the detector mask removed, centred smoothing_h mean, >= 12 h below the
      threshold (scripts/02_baseline_detection.py);
    - B2: bank scan of the window counts with the mask hours removed (scripts/12_b2_catalogue.py);
    - B0: daily deviation of `history` (real hours before the window: B0 needs 13 days before each day) followed by
      the window, no mask (scripts/02b_b0_catalogue.py).

    Args:
        det: detector of DETECTORS; wh: hourly table of the window (UTC index); threshold: of the catalogue.
        cfg: configuration; history: hours before the window with the columns of the B0 channel (B0 only).
        smooth_h: B1 smoothing (hours).
    Returns:
        UTC onset times.
    """
    if det.kind == "B1":
        mask = normal_mask(det, wh)
        x = wh[f"{det.channel}_xrel"].where(~_bool(mask, wh.index))
        x = x.rolling(smooth_h, center=True, min_periods=int(0.75 * smooth_h)).mean()
        return detector_onsets(det, x, threshold, cfg)
    h = wh
    if det.kind == "B0" and history is not None:
        cols = [f"{det.channel}_counts", f"n_valid_{group_of(det.channel)}"]
        h = pd.concat([history.loc[history.index < wh.index.min(), cols], wh[cols]])
    return detector_onsets(det, detector_score(det, h, normal_mask(det, h), cfg), threshold, cfg)


# ---- false alarms ------------------------------------------------------------------------------

def far_table(h: pd.DataFrame, detectors, cfg: dict, mask: pd.Series, days: float = 27) -> pd.DataFrame:
    """Mirror test on the whole hourly table. For every detector and threshold: candidates on the real data and on
    the mirrored data (both with the hours in `mask` removed), with onsets in scope, and the rates per month over
    the in-scope hours with valid data of the detector's channel.

    Args:
        h: hourly table; detectors: `Detector`s; cfg: configuration.
        mask: hours removed in both runs (SEP hours: a mirrored SEP would be a deep fake decrease).
        days: window of the mirror reference (days).
    Returns:
        One row per detector and threshold: detector, threshold, n_real, n_mirror, months, real_per_month,
        far_per_month.
    """
    channels = sorted({d.channel for d in detectors} | {"ch8" for d in detectors if d.coherence_max is not None})
    hm = mirror_table(h, channels, mask, days)
    scope = _bool(h.get("in_scope", pd.Series(True, index=h.index)), h.index)
    scope_days = pd.DatetimeIndex(h.index[scope.to_numpy()]).normalize().unique()
    rows = []
    for det in detectors:
        valid = scope & h[f"{det.channel}_counts"].notna() & ~_bool(mask, h.index)
        months = valid.sum() / 24 / 30.44
        s_real, s_mir = detector_score(det, h, mask, cfg), detector_score(det, hm, mask, cfg)
        for thr in det.thresholds:
            n = []
            for s in (s_real, s_mir):
                on = detector_onsets(det, s, thr, cfg)
                n.append(int(on.dt.normalize().isin(scope_days).sum() if det.kind == "B0"
                             else scope.reindex(on, fill_value=False).sum()))
            rows.append({"detector": det.name, "threshold": float(thr), "n_real": n[0], "n_mirror": n[1],
                         "months": months, "real_per_month": n[0] / months, "far_per_month": n[1] / months})
    return pd.DataFrame(rows)


NULL_ESTIMATES = ("raw", "others", "reference")


def null_far_table(h: pd.DataFrame, detectors, cfg: dict, real: pd.DataFrame, pad_d: float = 3) -> pd.DataFrame:
    """False alarms on the null data (NOTES §7.4): the real hourly table unchanged, every detector in its normal
    configuration (normal_mask), candidates with onset in scope. Three estimates per detector and threshold, each =
    candidates per month of exposure (in-scope hours with valid data of the channel and not masked), the
    candidates and the exposure within pad_d of a known real event left out:
      raw       : no event left out (upper bound: the real FDs count as false alarms);
      others    : events of the catalogues of the OTHER detector kinds (a B2 candidate near a B1 candidate
                  is not a false alarm, and vice versa) + reference FDs. A detector never uses its own
                  catalogue: it finds exactly its own catalogue events, so they would give zero false
                  alarms above the catalogue threshold by construction. Biased low where the detectors
                  share false alarms (slow waves seen by both), high where a real FD is missed by the others;
      reference : reference FDs only (independent of every detector).

    Args:
        h: hourly table; detectors: `Detector`s; cfg: configuration.
        real: known events (dataset.load_catalogues: onset, end, source); a catalogue belongs to kind K if its
            source starts with "candidates_K_".
        pad_d: half-width of the exclusion around a known event (days).
    Returns:
        One row per detector and threshold: detector, threshold and, per estimate k, n_k, months_k, far_k.
    """
    from .dataset import _near
    pad = pd.Timedelta(days=pad_d)
    scope = _bool(h.get("in_scope", pd.Series(True, index=h.index)), h.index)
    ref = real["source"].str.startswith("reference_")
    rows = []
    for det in detectors:
        own = real["source"].str.startswith(f"candidates_{det.kind}_")
        events = {"raw": real.iloc[0:0], "others": real[~own], "reference": real[ref]}
        mask = normal_mask(det, h)
        expo = scope & h[f"{det.channel}_counts"].notna() & ~_bool(mask, h.index)
        score = detector_score(det, h, mask, cfg)
        near_h = {k: _near(h.index, e, pad) for k, e in events.items()}
        months = {k: float((expo & ~near_h[k]).sum()) / 24 / 30.44 for k in events}
        for thr in det.thresholds:
            on = pd.DatetimeIndex(detector_onsets(det, score, thr, cfg))
            on = on[scope.reindex(on.floor("h"), fill_value=False).to_numpy()]
            row = {"detector": det.name, "threshold": float(thr)}
            for k, e in events.items():
                n = int((~_near(on, e, pad)).sum())
                row.update({f"n_{k}": n, f"months_{k}": months[k], f"far_{k}": n / months[k]})
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_at_far(thresholds, far, target: float) -> float:
    """Most sensitive threshold whose false-alarm rate, and that of every stricter threshold, is <= target: the rate
    is not always monotonic in the threshold, and this keeps the choice on the safe side.

    Args:
        thresholds: thresholds, ordered from the most sensitive to the strictest.
        far: false alarms per month at each threshold.
        target: largest acceptable rate.
    Returns:
        The threshold, NaN if none.
    """
    far = np.asarray(far, dtype=float)
    best = np.nan
    for i in range(len(far) - 1, -1, -1):
        if far[i] > target:
            break
        best = float(thresholds[i])
    return best


# ---- recall ------------------------------------------------------------------------------------

def hit(onsets: pd.Series, t: pd.Timestamp, before_h: float = 48, after_h: float = 72):
    """Whether an injected event is detected: a candidate with onset in [t - before_h, t + after_h] (B0 has daily
    onsets, B1 can be early by up to the smoothing half-window, B2 late for slow main phases).

    Args:
        onsets: candidate onsets; t: true onset.
        before_h, after_h: matching window (hours).
    Returns:
        (detected, onset error in hours of the closest candidate in the window, NaN if none).
    """
    if len(onsets) == 0:
        return False, np.nan
    dt = (onsets - t) / H
    ok = (dt >= -before_h) & (dt <= after_h)
    if not ok.any():
        return False, np.nan
    return True, float(dt[ok].iloc[np.argmin(np.abs(dt[ok].to_numpy()))])


def corrected_recall(p: float, p0: float) -> float:
    """Recall corrected for chance coincidences: (p - p0) / (1 - p0).

    Args:
        p: share of injected events with a candidate in the matching window.
        p0: rate of candidates in the same matching window around the same kind of host without injection.
    Returns:
        The corrected recall, NaN if p0 = 1.
    """
    return (p - p0) / (1 - p0) if p0 < 1 else np.nan
