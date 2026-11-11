"""Loading of RADEM counts, NASA predictions and the tutors' previous work."""
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------- RADEM
def load_radem(csv_path: Path) -> pd.DataFrame:
    """Minute raw counts, UTC DatetimeIndex, columns ch1..ch8.

    The original header carries the *theoretical* energies (e.g. "ch8:>125 MeV");
    we keep only the channel name. Real energies: NOTES.md §2.3.
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df.columns = [c.split(":")[0].strip() for c in df.columns]
    df = df[~df.index.duplicated(keep="first")]
    return df.astype("float64")


# ---------------------------------------------------------------- NASA predictions
def _read_any(f: Path) -> pd.DataFrame:
    if f.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(f)
    return pd.read_csv(f, sep=None, engine="python")  # sniffs ',' vs ';'


def _parse_time(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    iso = pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")
    dmy = pd.to_datetime(s, utc=True, errors="coerce", format="%d/%m/%Y %H:%M")
    return iso.fillna(dmy)


def load_nasa_predictions(nasa_dir: Path) -> pd.DataFrame:
    """All Juice_impacts_* files in one table.

    Columns: activity_id, link, predicted_impact_time (UTC), impact_type, source_file.
    The same CME can appear in several files and several CMEs can share the same
    predicted time: duplicates on (activity_id, predicted_impact_time) are dropped.
    """
    frames = []
    for f in sorted(Path(nasa_dir).glob("Juice_impacts_*")):
        d = _read_any(f)
        d.columns = [c.strip() for c in d.columns]
        d["source_file"] = f.name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["predicted_impact_time"] = _parse_time(df["predicted_impact_time"])
    df["impact_type"] = df["impact_type"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["activity_id", "predicted_impact_time"])
    return df.sort_values("predicted_impact_time").reset_index(drop=True)


# ---------------------------------------------------------------- tutors' work
def load_tutors_matching(xlsx_path: Path) -> pd.DataFrame:
    """Adel's table: prediction -> 'Match with Forbush decrease' (Yes/Maybe/No/Unevaluated)."""
    df = pd.read_excel(xlsx_path)
    for c in ["predicted_impact_time", "FB date"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    return df
