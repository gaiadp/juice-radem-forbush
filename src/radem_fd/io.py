"""Loading of RADEM counts, NASA predictions and the tutors' previous work."""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- RADEM
def load_radem(csv_path: Path) -> pd.DataFrame:
    """Minute raw counts of the tutors' CSV.

    The original header carries the *theoretical* energies (e.g. "ch8:>125 MeV"); we keep only the channel name.
    Real energies: NOTES.md §2.3.

    Args:
        csv_path: RADEM_data.csv.
    Returns:
        Float table with a UTC DatetimeIndex and the columns ch1..ch8.
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df.columns = [c.split(":")[0].strip() for c in df.columns]
    df = df[~df.index.duplicated(keep="first")]
    return df.astype("float64")


# ---------------------------------------------------------------- RADEM, ESA PSA raw files
# Science variables of the PSA `sc` files -> column prefix. PROTONS keep the names ch1..ch8 of
# RADEM_data.csv (same channels: checked by scripts/00_psa_to_interim.py).
PSA_GROUPS = {"PROTONS": "ch", "ELECTRONS": "e", "HEAVY_IONS": "hi", "DD": "dd", "CUSTOM": "cu"}
# Bins without useful counts (PSA readme, NOTES §2.3): first heavy-ion diode dead since launch,
# DD sensors masked/shadowed by the spacecraft.
PSA_UNUSABLE = ["hi1", "dd8", "dd9", "dd16", "dd17", "dd18", "dd19", "dd25", "dd26", "dd27", "dd28"]
# Detector head(s) behind each column prefix, for the housekeeping quality mask.
# PIDH = proton & heavy-ion head, EDH = electron head, DDH = directional head; CUSTOM mixes EDH and PIDH.
PSA_HEADS = {"ch": ["pidh"], "hi": ["pidh"], "e": ["edh"], "dd": ["ddh"], "cu": ["pidh", "edh"]}
PSA_FILL = 4294967295  # FILLVAL of the uint32 count variables
_PSA_NAME = re.compile(r"radem_raw_(sc|hk)_(\d{8})__(\d+)_(\d+)\.cdf$")


def psa_files(psa_dir: Path, kind: str, start=None, end=None) -> pd.DataFrame:
    """Daily PSA files of one kind, searched recursively.

    Any number of download folders (PSA_<date>_<time>/...) is fine. If a day appears more than once
    (re-download, new version) only the highest version is kept.

    Args:
        psa_dir: root folder of the downloads.
        kind: "sc" (science) or "hk" (housekeeping).
        start, end: dates (inclusive) to select the days, e.g. "2024-12-01"; None = no limit.
    Returns:
        One row per day: day (Timestamp), version, phase (mission-phase folder), path.
    """
    rows = []
    for p in Path(psa_dir).rglob(f"radem_raw_{kind}_*.cdf"):
        m = _PSA_NAME.search(p.name)
        if not m:
            continue
        parts = p.parts
        # .../data_raw/<phase...>/<kind>/<YYYYMM>/<file>: the phase is the last folder before <kind>
        phase = parts[-4] if "data_raw" in parts and len(parts) >= 4 else "unknown"
        rows.append({"day": pd.Timestamp(m.group(2)), "version": (int(m.group(3)), int(m.group(4))),
                     "phase": phase, "path": p})
    files = pd.DataFrame(rows, columns=["day", "version", "phase", "path"])
    if files.empty:
        return files
    if start is not None:
        files = files[files["day"] >= pd.Timestamp(start)]
    if end is not None:
        files = files[files["day"] <= pd.Timestamp(end)]
    files = files.sort_values(["day", "version"]).drop_duplicates("day", keep="last")
    return files.reset_index(drop=True)


def _psa_minutes(cdf) -> pd.DatetimeIndex:
    """TIME_UTC of the records, floored to the minute (records are a few seconds after it)."""
    t = pd.to_datetime(np.asarray(cdf.varget("TIME_UTC")).astype(str), utc=True, format="ISO8601")
    return pd.DatetimeIndex(t.floor("min"), name="time")


def _read_psa_sc(path: Path) -> pd.DataFrame:
    """Count columns (fill values -> NaN), configuration id and integration time of one PSA science file."""
    import cdflib  # imported here so that the rest of the package works without it

    c = cdflib.CDF(str(path))
    cols = {}
    for var, prefix in PSA_GROUPS.items():
        a = np.asarray(c.varget(var), dtype="float64")
        a[a == PSA_FILL] = np.nan
        for i in range(a.shape[1]):
            cols[f"{prefix}{i + 1}"] = a[:, i]
    conf = np.asarray(c.varget("CONFIGURATION_ID"), dtype="float64")
    conf[conf == -128] = np.nan  # FILLVAL
    cols["config_id"] = conf
    cols["integration_s"] = np.asarray(c.varget("INTEGRATION_TIME"), dtype="float64")
    return pd.DataFrame(cols, index=_psa_minutes(c))


def _read_psa_hk(path: Path) -> pd.DataFrame:
    """Housekeeping columns of one PSA hk file: mode, detector heads on / ASIC status, error bit fields."""
    import cdflib

    c = cdflib.CDF(str(path))
    heads = np.asarray(c.varget("DETECTOR_HEADS_STATUS")).astype("int64")
    errors = np.asarray(c.varget("SYSTEM_ERRORS")).astype("int64")
    cols = {
        "radem_mode": np.asarray(c.varget("RADEM_MODE"), dtype="float64"),  # 15 normal, 10 calib., 5 safe
        "pidh_on": heads[:, 0] & 1, "edh_on": heads[:, 1] & 1, "ddh_on": heads[:, 2] & 1,  # bit 0 = ON
        "pidh_asic_status": heads[:, 3], "edh_asic_status": heads[:, 4], "ddh_asic_status": heads[:, 5],
        # bit fields; bit 0 of sw_errors (SRAM correctable error) is set on normal days -> not a quality flag
        "sw_errors": errors[:, 0], "param_errors": errors[:, 1],
    }
    return pd.DataFrame(cols, index=_psa_minutes(c)).astype("float64")


def _concat_days(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate daily tables in time order, keeping the first record of a duplicated minute."""
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="first")]  # rare clock jitter: 2 records in the same minute


def load_radem_psa(psa_dir: Path, start=None, end=None, drop_unusable: bool = True,
                   with_hk: bool = True) -> pd.DataFrame:
    """One minute table from the PSA raw RADEM files (NOTES §3), UTC index floored to the minute.

    Missing minutes are missing rows (preprocessing.to_minute_grid makes the regular grid). When two records fall
    in the same minute after flooring, the first one is kept.

    Args:
        psa_dir: root folder of the downloads (`psa_files`).
        start, end: dates (inclusive), None = all.
        drop_unusable: remove the PSA_UNUSABLE count columns.
        with_hk: join the housekeeping records.
    Returns:
        Minute table with
        - counts (float, NaN = fill value): ch1..ch8 (PROTONS), e1..e8 (ELECTRONS), hi1..hi2 (HEAVY_IONS),
          dd1..dd31 (DD), cu1..cu12 (CUSTOM);
        - config_id, integration_s (should be 60), phase (mission-phase folder of the file);
        - with_hk: radem_mode, pidh_on / edh_on / ddh_on (1 = ON), ASIC status, sw_errors, param_errors;
          NaN where there is no housekeeping record for that minute.
    """
    sc = psa_files(psa_dir, "sc", start, end)
    if sc.empty:
        raise FileNotFoundError(f"no radem_raw_sc_*.cdf files under {psa_dir} for {start} -> {end}")
    frames = []
    for row in sc.itertuples():
        d = _read_psa_sc(row.path)
        d["phase"] = row.phase
        frames.append(d)
    df = _concat_days(frames)
    if drop_unusable:
        df = df.drop(columns=[c for c in PSA_UNUSABLE if c in df.columns])
    if with_hk:
        hk = psa_files(psa_dir, "hk", start, end)
        if not hk.empty:
            df = df.join(_concat_days([_read_psa_hk(p) for p in hk["path"]]), how="left")
    df["phase"] = df["phase"].astype("category")
    return df


def psa_count_columns(columns) -> list[str]:
    """Count columns of a PSA table (ch1, e3, hi2, dd12, cu4, ...).

    Args:
        columns: column names.
    Returns:
        The count columns, in their original order.
    """
    return [c for c in columns if re.fullmatch(r"(ch|e|hi|dd|cu)\d+", c)]


# ---------------------------------------------------------------- NASA predictions
def _read_any(f: Path) -> pd.DataFrame:
    """Read an .xlsx / .xls or a CSV file (separator detected)."""
    if f.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(f)
    return pd.read_csv(f, sep=None, engine="python")  # sniffs ',' vs ';'


def _parse_time(s: pd.Series) -> pd.Series:
    """UTC times from ISO 8601 or dd/mm/YYYY HH:MM strings (NaT otherwise)."""
    s = s.astype(str).str.strip()
    iso = pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")
    dmy = pd.to_datetime(s, utc=True, errors="coerce", format="%d/%m/%Y %H:%M")
    return iso.fillna(dmy)


def _fix_prediction_years(raw: pd.Series, t: pd.Series, activity_id: pd.Series,
                          max_days: float = 30) -> pd.Series:
    """A predicted impact comes a few days after the CME, whose launch time starts the activity_id
    (e.g. `2025-08-14T19:15:00-CME-001`). An impact time that is missing or not within `max_days`
    after the launch gets the launch year (or the next one) instead of its own, with a warning:
    the 2025 list has `0205-08-17T10:00Z` for 2025-08-17 (activity 2025-08-14T19:15:00-CME-001).
    If no year works, an ISO time gets the launch month (or the next one): the 2026 list has
    `2026-12-28T05:00Z` for activity 2026-01-22T01:26:00-CME-001, read as 2026-01-28 05:00."""
    launch = pd.to_datetime(activity_id.astype(str).str[:19], utc=True, errors="coerce",
                            format="%Y-%m-%dT%H:%M:%S")
    lag_d = (t - launch) / pd.Timedelta("1D")
    t = t.copy()
    for i in np.flatnonzero((launch.notna() & ~lag_d.between(0, max_days)).to_numpy()):
        s, l0 = str(raw.iloc[i]).strip(), launch.iloc[i]
        fixed = None
        cands = [f"{y}{s[4:]}" for y in (l0.year, l0.year + 1)]
        if s[4:5] == "-" and s[7:8] == "-":
            cands += [f"{m.year}-{m.month:02d}{s[7:]}" for m in (l0, l0 + pd.offsets.MonthBegin(1))]
        for cand in cands:
            c = _parse_time(pd.Series([cand])).iloc[0]
            if pd.notna(c) and 0 <= (c - l0) / pd.Timedelta("1D") <= max_days:
                fixed = c
                break
        if fixed is not None:
            warnings.warn(f"NASA prediction of {activity_id.iloc[i]}: impact time {s!r} read as {fixed}")
            t.iloc[i] = fixed
        else:
            warnings.warn(f"NASA prediction of {activity_id.iloc[i]}: impact time {s!r} more than "
                          f"{max_days:g} days after the CME, left unchanged (check the file)")
    return t


# Clock offset of some lists, by file stem: corrected time = time in the file + offset, applied only to times
# written without a time zone. One version of the 2024 list (dd/mm/yyyy HH:MM, ';', saved from a spreadsheet) has
# every time 1 h later than the raw NASA list (checked on all 25 rows, NOTES §1.4); another version of the same file
# has the NASA times with "Z" (UTC, equal to the raw list) and must not be shifted.
NASA_TIME_OFFSETS = {"Juice_impacts_20240101_20241231": pd.Timedelta(hours=-1)}


def _has_time_zone(raw: pd.Series) -> pd.Series:
    """True for time strings with an explicit time zone ("Z" or ±HH:MM at the end, e.g. "2024-11-27T11:34Z")."""
    return raw.astype(str).str.strip().str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)


def load_nasa_predictions(nasa_dir: Path) -> pd.DataFrame:
    """All the NASA prediction lists in one table.

    The same CME can appear in several files and several CMEs can share the same predicted time: duplicates on
    (activity_id, predicted_impact_time) are dropped. Impact times with a wrong year are corrected from the
    activity_id (`_fix_prediction_years`). Files listed in NASA_TIME_OFFSETS are shifted by their offset where the
    times have no time zone (times with "Z" are UTC already), before the duplicates are dropped.

    Args:
        nasa_dir: folder of the Juice_impacts_*.{csv,xlsx} files (other files, e.g. the `:Zone.Identifier`
            copies left by Windows, are ignored).
    Returns:
        Table sorted by time with activity_id, link, predicted_impact_time (UTC), impact_type, source_file.
    """
    frames = []
    for f in sorted(Path(nasa_dir).glob("Juice_impacts_*")):
        if f.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
            continue
        d = _read_any(f)
        d.columns = [c.strip() for c in d.columns]
        d["source_file"] = f.name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    raw = df["predicted_impact_time"]
    t = _fix_prediction_years(raw, _parse_time(raw), df["activity_id"])
    stem = df["source_file"].map(lambda n: Path(n).stem)
    offset = stem.map(NASA_TIME_OFFSETS).fillna(pd.Timedelta(0)).where(~_has_time_zone(raw), pd.Timedelta(0))
    df["predicted_impact_time"] = t + offset
    df["impact_type"] = df["impact_type"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["activity_id", "predicted_impact_time"])
    return df.sort_values("predicted_impact_time").reset_index(drop=True)


# ---------------------------------------------------------------- tutors' work
def load_tutors_matching(xlsx_path: Path) -> pd.DataFrame:
    """Adel's raw table: prediction -> 'Match with Forbush decrease' (Yes/Maybe/No/Unevaluated).

    Args:
        xlsx_path: the tutors' matching file.
    Returns:
        The sheet as read, with predicted_impact_time and "FB date" as UTC times (tutors.load_matching cleans it).
    """
    df = pd.read_excel(xlsx_path)
    for c in ["predicted_impact_time", "FB date"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df
