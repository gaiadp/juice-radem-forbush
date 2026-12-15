"""In-situ solar-wind data of spacecraft aligned with JUICE (results/solar_mach/README.md).

Why: RADEM alone cannot tell a NASA Impact prediction without an FD at JUICE (CME that missed JUICE, wrong arrival
time, or CME without a measurable FD) from one another. A spacecraft close to the same radial line from the Sun
(Solar-MACH check of 06/12) can show whether a CME passed there. This module
- estimates when a CME predicted at JUICE, or a structure seen at JUICE, should reach another spacecraft;
- reads the STEREO-A magnetic field (IMPACT/MAG) and proton moments (PLASTIC) of the STEREO Science Center (public, no
  account), as hourly means.

STEREO-A products (data/README.md): merged IMPACT/PLASTIC level 2 at 1 min (one file per year, preferred) where it
covers the window; otherwise PLASTIC level 2 hourly protons (one file per day) + IMPACT beacon magnetic field (10 s,
one file per day). The beacon is the near-real-time stream: fine for hourly means of the field.
Solar Orbiter and Parker Solar Probe: COHOWeb merged hourly field and proton moments of NASA SPDF (public, no account;
one CDF of ~170 kB per month), built from their level 2 data (Solar Orbiter MAG + SWA/PAS, Parker Solar Probe
FIELDS + SWEAP).
"""
import re
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

from .psa_download import download_file

AU_KM = 1.495978707e8
FILL_BELOW = -1e30     # fill value of the STEREO products is -1e31: anything below this is missing
COLUMNS = ["B_R", "B_T", "B_N", "B", "V", "Np", "Tp"]
COHO_VARS = {"BR": "B_R", "BT": "B_T", "BN": "B_N", "B": "B", "ProtonSpeed": "V", "protonDensity": "Np",
             "protonTemp": "Tp"}   # COHOWeb variable -> COLUMNS (RTN field in nT, km/s, cm^-3, K)
_CME_ID = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?)-CME-\d+")
_BODY = re.compile(r"(?P<name>[^;(]+?) \((?P<dlon>[+-]?\d+(?:\.\d+)?)°, (?P<r>\d+(?:\.\d+)?) AU"
                   r"(?:, Δlat (?P<dlat>[+-]?\d+(?:\.\d+)?)°)?\)")


def cme_launch_time(activity_id: str) -> pd.Timestamp:
    """Launch time of a CME from its DONKI activity id.

    Args:
        activity_id: e.g. "2024-12-07T04:12:00-CME-001"; the time is the first appearance in the coronagraph.
    Returns:
        The time as a UTC timestamp.
    Raises:
        ValueError if the id has no CME time.
    """
    m = _CME_ID.search(str(activity_id))
    if not m:
        raise ValueError(f"not a DONKI CME id: {activity_id!r}")
    return pd.Timestamp(m.group(1), tz="UTC")


def parse_bodies(cell) -> list[dict]:
    """Spacecraft listed in one cell of the Solar-MACH tables (results/solar_mach/README.md).

    Args:
        cell: text such as "Mars (+0.1°, 1.59 AU); Solar Orbiter (-8.0°, 0.29 AU, Δlat -10.6°)", or "-" / NaN.
    Returns:
        One dict per spacecraft: spacecraft, dlon_deg, distance_au, dlat_deg (NaN when not given).
    """
    if not isinstance(cell, str) or cell.strip() in ("", "-"):
        return []
    return [{"spacecraft": m["name"].strip(), "dlon_deg": float(m["dlon"]), "distance_au": float(m["r"]),
             "dlat_deg": float(m["dlat"]) if m["dlat"] else np.nan} for m in _BODY.finditer(cell)]


def mean_speed_kms(launch: pd.Timestamp, arrival: pd.Timestamp, r_au: float) -> float:
    """Mean radial speed of a CME from the Sun to a body.

    Args:
        launch: CME launch time; arrival: (predicted) arrival at the body; r_au: distance of the body from the Sun.
    Returns:
        Speed in km/s.
    Raises:
        ValueError if the arrival is not after the launch.
    """
    hours = (arrival - launch) / pd.Timedelta("1h")
    if hours <= 0:
        raise ValueError("arrival before launch")
    return r_au * AU_KM / (hours * 3600)


def expected_arrival(launch: pd.Timestamp, arrival_ref: pd.Timestamp, r_ref_au: float,
                     r_target_au: float) -> pd.Timestamp:
    """Arrival at another distance with the same mean speed from the Sun (transit time proportional to distance).

    Rough on purpose: CMEs slow down or speed up towards the solar-wind speed, so a farther body is reached later
    than this estimate by a fast CME and earlier by a slow one; the caller adds a margin.

    Args:
        launch: CME launch time; arrival_ref: predicted arrival at the reference body (JUICE).
        r_ref_au, r_target_au: distances of the reference and of the target body from the Sun.
    Returns:
        Estimated arrival at the target.
    """
    mean_speed_kms(launch, arrival_ref, r_ref_au)          # validates the order of the two times
    return launch + (arrival_ref - launch) * (r_target_au / r_ref_au)


def radial_transit_window(t_ref: pd.Timestamp, r_ref_au: float, r_target_au: float,
                          v_min_kms: float, v_max_kms: float) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Times at which a structure seen at r_ref at t_ref, moving radially at v_min..v_max, is at r_target.

    Used for FDs without a NASA prediction behind them (no launch time to scale from).

    Args:
        t_ref: time at the reference body (FD onset at JUICE); r_ref_au, r_target_au: distances from the Sun.
        v_min_kms, v_max_kms: range of radial speeds.
    Returns:
        (earliest, latest) time at the target; before t_ref when the target is closer to the Sun.
    """
    dt = [pd.Timedelta(hours=(r_target_au - r_ref_au) * AU_KM / v / 3600) for v in (v_max_kms, v_min_kms)]
    return t_ref + min(dt), t_ref + max(dt)


def _hourly(df: pd.DataFrame, min_frac: float) -> pd.DataFrame:
    """Hourly means of samples at a fixed cadence; an hour with less than min_frac of the expected samples of a
    column is NaN for that column (a mean of a few samples would look like a jump)."""
    # median step between samples; from the index itself, not .values (pandas drops the time zone there)
    cadence_s = float(df.index.to_series().diff().dt.total_seconds().median()) if len(df) > 1 else 60
    g = df.resample("1h")
    return g.mean().where(g.count() >= min_frac * 3600 / max(cadence_s, 1))


def _cdf_times(cdf, var: str) -> pd.DatetimeIndex:
    import cdflib
    return pd.DatetimeIndex(pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget(var)), utc=True))


def read_magplasma_l2(path: Path, start: pd.Timestamp, end: pd.Timestamp, min_frac: float) -> pd.DataFrame:
    """STEREO-A merged IMPACT/PLASTIC level 2 file (1 min, one year) as hourly means.

    Args:
        path: STA_L2_MAGPLASMA_1m_<year>_<version>.cdf; start, end: period kept [start, end).
        min_frac: minimum fraction of valid minutes in an hour.
    Returns:
        Hourly table with COLUMNS (nT, km/s, cm^-3, K), UTC index.
    """
    import cdflib
    f = cdflib.CDF(str(path))
    t = _cdf_times(f, "Epoch")
    b = f.varget("BFIELDRTN")
    df = pd.DataFrame({"B_R": b[:, 0], "B_T": b[:, 1], "B_N": b[:, 2], "B": f.varget("BTOTAL"),
                       "V": f.varget("Vp"), "Np": f.varget("Np"), "Tp": f.varget("Tp")}, index=t)
    df = df[(df.index >= start) & (df.index < end)]
    return _hourly(df.where(df > FILL_BELOW), min_frac)


def read_plastic_hourly(path: Path) -> pd.DataFrame:
    """STEREO-A PLASTIC level 2 hourly proton moments (1D Maxwellian, one ASCII file per day).

    Args:
        path: STA_L2_PLA_1DMax_1hr_<YYYYMMDD>_<DOY>_V<nn>.txt (tab separated, 2 header lines).
    Returns:
        Hourly table V (km/s), Np (cm^-3), Tp (K); the index is the start of the hour (UTC).
    """
    rows = [ln.split("\t") for ln in Path(path).read_text(encoding="latin-1").splitlines()[2:] if ln.strip()]
    t = pd.to_datetime([r[3].strip() for r in rows], format="%Y-%m-%d/%H:%M:%S", utc=True).floor("1h")
    v = np.array([[float(r[i]) for i in (5, 4, 6)] for r in rows])      # speed, density, temperature
    df = pd.DataFrame(v, index=t, columns=["V", "Np", "Tp"])
    return df.where(df > FILL_BELOW)


def read_beacon_mag(path: Path, min_frac: float) -> pd.DataFrame:
    """STEREO-A IMPACT beacon magnetic field (RTN, 10 s, one CDF per day) as hourly means.

    Args:
        path: STA_LB_IMPACT_<YYYYMMDD>_V<nn>.cdf; min_frac: minimum fraction of valid samples in an hour.
    Returns:
        Hourly table B_R, B_T, B_N and B = mean of the sample magnitudes (nT).
    """
    import cdflib
    f = cdflib.CDF(str(path))
    b = f.varget("MAGBField")
    df = pd.DataFrame(b, index=_cdf_times(f, "Epoch_MAG"), columns=["B_R", "B_T", "B_N"])
    df = df.where(df > FILL_BELOW)
    df["B"] = np.sqrt((df[["B_R", "B_T", "B_N"]] ** 2).sum(axis=1, min_count=3))
    return _hourly(df, min_frac)


def fetch(url: str, dest: Path) -> Path | None:
    """Download url to dest unless already there (psa_download.download_file).

    Args:
        url: remote file; dest: local path.
    Returns:
        dest, or None when the server has no such file (404: a data gap, not an error).
    """
    try:
        download_file(url, dest)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return dest


def _l2_year(year: int, sa: dict, raw_dir: Path) -> Path | None:
    version = sa["magplasma_versions"].get(year)
    if version is None:
        return None
    url = sa["magplasma_url"].format(year=year, version=version)
    return fetch(url, raw_dir / url.rsplit("/", 1)[-1])


def _daily(day: pd.Timestamp, template: str, raw_dir: Path) -> Path | None:
    url = template.format(year=day.year, month=day.month, ymd=f"{day:%Y%m%d}", doy=day.dayofyear)
    return fetch(url, raw_dir / url.rsplit("/", 1)[-1])


def stereo_a_hourly(start: pd.Timestamp, end: pd.Timestamp, sa: dict, raw_dir: Path,
                    min_frac: float) -> tuple[pd.DataFrame, str]:
    """Hourly STEREO-A field and proton moments in [start, end), downloaded on first use.

    The level 2 merged file is used when the yearly files listed in sa["magplasma_versions"] cover the whole period
    (it ends some months behind real time); otherwise PLASTIC level 2 hourly + IMPACT beacon field, day by day.

    Args:
        start, end: period (UTC); sa: config other_instruments.stereo_a; raw_dir: download folder;
        min_frac: minimum fraction of valid samples per hour.
    Returns:
        (hourly table with COLUMNS on a full hourly index, description of the data used).
    """
    hours = pd.date_range(start.floor("1h"), end, freq="1h", inclusive="left")
    paths = [_l2_year(y, sa, raw_dir) for y in range(start.year, end.year + 1)]
    if all(p is not None for p in paths):
        df = pd.concat([read_magplasma_l2(p, start, end, min_frac) for p in paths])
        if len(df) and df.index.max() >= hours[-1] - pd.Timedelta("1D"):
            return df.reindex(hours)[COLUMNS], "STEREO-A IMPACT/PLASTIC level 2 (1 min, merged)"
    days = pd.date_range(start.floor("D"), end, freq="D")
    pla = [read_plastic_hourly(p) for d in days if (p := _daily(d, sa["plastic_url"], raw_dir)) is not None]
    mag = [read_beacon_mag(p, min_frac) for d in days if (p := _daily(d, sa["beacon_mag_url"], raw_dir)) is not None]
    df = pd.concat([pd.concat(mag) if mag else pd.DataFrame(), pd.concat(pla) if pla else pd.DataFrame()], axis=1)
    df = df[~df.index.duplicated()].reindex(hours).reindex(columns=COLUMNS)
    return df, "STEREO-A PLASTIC level 2 (1 h) + IMPACT beacon field (10 s)"


def read_coho_hourly(path: Path) -> pd.DataFrame:
    """COHOWeb merged hourly field and proton moments of NASA SPDF (Solar Orbiter, Parker Solar Probe; one CDF per
    month).

    Args:
        path: <spacecraft>_coho1hr_merged_mag_plasma_<YYYYMM>01_v01.cdf.
    Returns:
        Hourly table with COLUMNS (RTN field and |B| in nT, proton speed km/s, density cm^-3, temperature K); the index
        is the start of the hour (UTC), as in the file.
    """
    import cdflib
    f = cdflib.CDF(str(path))
    df = pd.DataFrame({new: np.asarray(f.varget(old), dtype=float) for old, new in COHO_VARS.items()},
                      index=_cdf_times(f, "Epoch").floor("1h"))
    df = df[~df.index.duplicated()]
    return df.where(df > FILL_BELOW)[COLUMNS]


def coho_hourly(start: pd.Timestamp, end: pd.Timestamp, co: dict, root: Path) -> tuple[pd.DataFrame, str]:
    """Hourly field and proton moments of a COHOWeb spacecraft in [start, end), monthly files downloaded on first
    use; a month without a file is a gap.

    Args:
        start, end: period (UTC); co: config other_instruments.coho[<spacecraft>] (url with {year} and {month},
            raw_dir, label); root: repository root (raw_dir is relative to it).
    Returns:
        (hourly table with COLUMNS on a full hourly index, description of the data used).
    """
    hours = pd.date_range(start.floor("1h"), end, freq="1h", inclusive="left")
    months = pd.period_range(start.tz_convert(None).to_period("M"), end.tz_convert(None).to_period("M"), freq="M")
    parts = []
    for m in months:
        url = co["url"].format(year=m.year, month=m.month)
        p = fetch(url, Path(root) / co["raw_dir"] / url.rsplit("/", 1)[-1])
        if p is not None:
            parts.append(read_coho_hourly(p))
    df = pd.concat(parts) if parts else pd.DataFrame(columns=COLUMNS, dtype=float)
    return df[~df.index.duplicated()].reindex(hours)[COLUMNS], co["label"]


def has_reader(name: str, oi: dict) -> bool:
    """True if `spacecraft_hourly` can read data of this spacecraft (config other_instruments)."""
    return name == "STEREO-A" or name in (oi.get("coho") or {})


def spacecraft_hourly(name: str, start: pd.Timestamp, end: pd.Timestamp, oi: dict,
                      root: Path) -> tuple[pd.DataFrame, str]:
    """Hourly field and proton moments of an aligned spacecraft in [start, end), downloaded on first use.

    Args:
        name: spacecraft as in the Solar-MACH tables ("STEREO-A", "Solar Orbiter", "Parker Solar Probe");
        start, end: period (UTC); oi: config other_instruments; root: repository root.
    Returns:
        (hourly table with COLUMNS on a full hourly index, description of the data used).
    Raises:
        KeyError if there is no reader for the spacecraft (`has_reader`).
    """
    if name == "STEREO-A":
        return stereo_a_hourly(start, end, oi["stereo_a"], Path(root) / oi["raw_dir"], oi["min_valid_frac"])
    if name in (oi.get("coho") or {}):
        return coho_hourly(start, end, oi["coho"][name], root)
    raise KeyError(f"no in-situ reader for {name}")


def outside_mars_bow_shock(pos_mso_rm, x0: float = 0.64, length: float = 2.04, ecc: float = 1.03,
                           margin: float = 1.0) -> np.ndarray:
    """True where a spacecraft orbiting Mars (MAVEN) is upstream of the Martian bow shock, i.e. in the solar wind.

    Bow shock = conic of Vignes et al. (2000, Mars Global Surveyor): r = L / (1 + e cos θ), with r and θ measured
    from the focus (x0, 0, 0) in MSO coordinates (X towards the Sun), in Mars radii. Where 1 + e cos θ <= 0 (far
    down the tail) the conic does not close: inside. `margin` > 1 asks for a distance margin from the nominal shock,
    which moves with the solar-wind pressure.

    Args:
        pos_mso_rm: positions (N, 3) in MSO, Mars radii (3389.5 km).
        x0, length, ecc: focus, semi-latus rectum and eccentricity of the conic.
        margin: required ratio r / r_shock.
    Returns:
        Boolean array (N,).
    """
    p = np.asarray(pos_mso_rm, dtype=float).reshape(-1, 3)
    xp = p[:, 0] - x0
    r = np.sqrt(xp ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2)
    den = 1 + ecc * np.divide(xp, r, out=np.zeros_like(r), where=r > 0)
    r_shock = np.divide(length, den, out=np.full_like(r, np.inf), where=den > 0)
    return (den > 0) & (r > margin * r_shock)
