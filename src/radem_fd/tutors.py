"""The tutors' previous work in clean tables: Adel's matching table, the backward catalogue of possible
FDs, and the data embedded in Adel's html plots (NOTES §3, §6.1).

The tables contain the tutors' labels. They are used only to compare with our gold set AFTER the
blind labelling (NOTES §6.3): never as training data or to tune a detector.
"""
import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .io import load_tutors_matching

MATCH_VALUES = {"yes": "yes", "maybe": "maybe", "no": "no", "unevaluated": "unevaluated"}
# "lmedium" appears once in the catalogue: read as a typo of "medium"
CERTAINTY_VALUES = {"low": "low", "medium": "medium", "lmedium": "medium", "high": "high"}
_DONKI = re.compile(r"/CME/(\d+)")


def donki_id(links: pd.Series) -> pd.Series:
    """Numeric id of the DONKI CME page (".../DONKI/view/CME/35320/-1" -> "35320").

    Args:
        links: DONKI links.
    Returns:
        The ids as strings, NaN if absent.
    """
    return links.astype("string").str.extract(_DONKI, expand=False)


def _utc(s: pd.Series) -> pd.Series:
    """Times as UTC (naive times taken as UTC; strings parsed as ISO 8601)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")
    return pd.to_datetime(s.astype("string").str.strip(), utc=True, errors="coerce", format="ISO8601")


def _clean_text(s: pd.Series) -> pd.Series:
    """Strings without non-breaking spaces and outer blanks, empty -> NA."""
    return s.astype("string").str.replace("\xa0", " ").str.strip().replace("", pd.NA)


def _prediction_columns(raw: pd.DataFrame) -> dict:
    """Columns describing the NASA prediction of a row, common to both tutors' tables: launch_time (the
    `activity_id` column of the files holds only the CME launch time), donki_id, link, predicted_impact_time,
    impact_type."""
    return {"launch_time": _utc(raw["activity_id"]),
            "donki_id": donki_id(raw["unformatted_link"]),
            "link": _clean_text(raw["unformatted_link"]),
            "predicted_impact_time": _utc(raw["predicted_impact_time"]),
            "impact_type": _clean_text(raw["impact_type"])}


def load_matching(xlsx_path: Path, nasa: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adel's table (sheet `matching_date_collection`), one row per NASA prediction.

    Args:
        xlsx_path: the tutors' matching file.
        nasa: NASA predictions (io.load_nasa_predictions) to add the full activity_id, or None.
    Returns:
        launch_time (the `activity_id` column of the file holds only the CME launch time), donki_id, link,
        predicted_impact_time, impact_type, match (yes / maybe / no / unevaluated), match_raw, html_plot, is_example
        (the 24/03/2024 row used as example in the brief), fb_date, timelag_d, comment, in_full_list (row also in the
        sheet `All juice unformatted`). With `nasa`: + activity_id, found by DONKI id and otherwise by
        (launch_time, predicted_impact_time); NaN when the prediction is in no NASA list.
    """
    raw = load_tutors_matching(xlsx_path)
    raw.columns = [str(c).strip() for c in raw.columns]
    match_raw = _clean_text(raw["Match with Forbush decrease"])
    out = pd.DataFrame({
        **_prediction_columns(raw),
        "match": match_raw.str.lower().map(MATCH_VALUES).astype("string"),
        "match_raw": match_raw,
        "html_plot": _clean_text(raw["HTML plot"]),
        "is_example": _clean_text(raw.get("Unnamed: 1", pd.Series(pd.NA, index=raw.index)))
                      .str.lower().eq("example").fillna(False).astype(bool),
        "fb_date": _utc(raw["FB date"]),
        "timelag_d": pd.to_numeric(raw["Timelag (days)"], errors="coerce"),
        "comment": _clean_text(raw["comment"]),
        "in_full_list": ~raw["is_in"].astype(bool),   # the column is =ISNA(MATCH(...)) in the file
    })
    if nasa is not None:
        out = attach_nasa_ids(out, nasa)
    return out


def attach_nasa_ids(tab: pd.DataFrame, nasa: pd.DataFrame) -> pd.DataFrame:
    """Add the full NASA id to a tutors' table. Match on the DONKI id; rows without it are matched on
    (launch_time, predicted_impact_time).

    Args:
        tab: table with donki_id, launch_time and predicted_impact_time.
        nasa: NASA predictions.
    Returns:
        A copy of tab with `activity_id` (e.g. 2025-01-01T02:24:00-CME-001) as first column.
    """
    links = [c for c in nasa.columns if "link" in c.lower() and "clickable" not in c.lower()]
    ids = pd.Series(pd.NA, index=nasa.index, dtype="string")
    for c in links:
        ids = ids.fillna(donki_id(nasa[c]))
    n = pd.DataFrame({"activity_id": nasa["activity_id"].astype("string"), "donki_id": ids,
                      "predicted_impact_time": nasa["predicted_impact_time"]})
    n["launch_time"] = pd.to_datetime(n["activity_id"].str[:19], utc=True, errors="coerce",
                                      format="%Y-%m-%dT%H:%M:%S")
    by_id = n.dropna(subset=["donki_id"]).drop_duplicates("donki_id").set_index("donki_id")["activity_id"]
    by_time = (n.dropna(subset=["launch_time"])
               .drop_duplicates(["launch_time", "predicted_impact_time"])
               .set_index(["launch_time", "predicted_impact_time"])["activity_id"])
    out = tab.copy()
    aid = out["donki_id"].map(by_id).astype("string")
    key = pd.MultiIndex.from_frame(out[["launch_time", "predicted_impact_time"]])
    aid = aid.fillna(pd.Series(by_time.reindex(key).to_numpy(), index=out.index, dtype="string"))
    out.insert(0, "activity_id", aid)
    return out


def _number(text: pd.Series, key: str) -> pd.Series:
    """Value of `key=<number>` in a text column ("Speed=504.0, HalfAngle=35.0"), float, NaN if absent."""
    v = text.str.extract(rf"{key}\s*=\s*([\d.]+)", expand=False)
    return pd.to_numeric(v, errors="coerce").astype("float64")


def _column(raw: pd.DataFrame, prefix: str) -> pd.Series:
    """First column whose name starts with `prefix` (some headers of the catalogue are long)."""
    return raw[next(c for c in raw.columns if c.startswith(prefix))]


def load_catalogue(xlsx_path: Path, nasa: pd.DataFrame | None = None) -> pd.DataFrame:
    """Backward catalogue `possible forbush_noJuno.xlsx`: one row per CME of the catalogue, with the candidate FD date
    when the tutors found one (header on the second row of the sheet).

    Args:
        xlsx_path: the catalogue file.
        nasa: NASA predictions to add the full activity_id (`attach_nasa_ids`), or None.
    Returns:
        fd_date, certainty (low / medium / high), certainty_raw, strength (category of the approximate depth in %:
        "<10", "10", ">10"), comment, comment_2, cme_size_raw, speed_kms, half_angle_deg, simulation_comment,
        launch_time, donki_id, link, predicted_impact_time, impact_type, has_fd (fd_date present); with `nasa`:
        + activity_id.
    """
    raw = pd.read_excel(xlsx_path, header=1)
    raw.columns = [str(c).strip() for c in raw.columns]
    size = _clean_text(_column(raw, "Size of the event"))
    cert_raw = _clean_text(raw["certainty"])
    out = pd.DataFrame({
        "fd_date": _utc(raw["Date"]),
        "certainty": cert_raw.str.lower().map(CERTAINTY_VALUES).astype("string"),
        "certainty_raw": cert_raw,
        "strength": _clean_text(_column(raw, "approximate strength")).str.replace(" ", ""),
        "comment": _clean_text(raw["comment"]),
        "comment_2": _clean_text(raw["comment.1"]),
        "cme_size_raw": size,
        "speed_kms": _number(size, "Speed"),
        "half_angle_deg": _number(size, "HalfAngle"),
        "simulation_comment": _clean_text(raw["Comment on the simulation"]),
        **_prediction_columns(raw),
    })
    out = out.dropna(how="all", subset=["fd_date", "launch_time", "predicted_impact_time"]).reset_index(drop=True)
    out["has_fd"] = out["fd_date"].notna()
    if nasa is not None:
        out = attach_nasa_ids(out, nasa)
    return out


# ---------------------------------------------------------------- Adel's html plots
def _plotly_array(v):
    """Values of a Plotly array (binary `bdata` or a plain list with None as NaN)."""
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
    return np.array([np.nan if x is None else x for x in v], dtype=object)


def _series(trace) -> pd.Series:
    """Time series of one Plotly trace (x = ISO times, y = values)."""
    x = pd.to_datetime(pd.Series(_plotly_array(trace["x"])).astype(str), utc=True, format="ISO8601")
    y = pd.to_numeric(pd.Series(_plotly_array(trace["y"])), errors="coerce").astype("float64")
    return pd.Series(y.to_numpy(), index=pd.DatetimeIndex(x, name="time"))


def load_adel_plot(html_path: Path) -> dict:
    """Data of one of Adel's html plots (html_matching_adel/matching_hit_date_*.html). The plots contain no labels.

    Args:
        html_path: the html file.
    Returns:
        Dict t_pred (predicted time of the plot), launch (CME launch time), baseline (daily counts), daily (ch8
        daily sums, plot window t_pred +- 14 d), hourly (ch8 hourly sums), deviation (daily % deviation from the
        baseline, days after t_pred), ch1 / ch2 (minute counts, +-24 h panel); missing parts are None.
    """
    s = Path(html_path).read_text(encoding="utf-8")
    seg = s[s.rfind("Plotly.newPlot("):]
    dec = json.JSONDecoder()
    j = seg.index("[")
    data, end = dec.raw_decode(seg[j:])
    rest = seg[j + end:]
    layout, _ = dec.raw_decode(rest[rest.index("{"):])
    out = {k: None for k in ("t_pred", "launch", "baseline", "daily", "hourly", "deviation", "ch1", "ch2")}
    for a in layout.get("annotations", []):
        m = re.search(r"around (\S+ \S+) UTC", a.get("text", ""))
        if m:
            out["t_pred"] = pd.Timestamp(m.group(1)).tz_convert("UTC")
    lines = []
    for sh in layout.get("shapes", []):
        if sh.get("xref") == "x2 domain" and sh.get("yref") == "y2":
            out["baseline"] = float(sh["y0"])
        elif sh.get("xref") == "x":
            lines.append(pd.Timestamp(sh["x0"]).tz_convert("UTC"))
    if out["t_pred"] is not None:
        others = [t for t in lines if t != out["t_pred"]]
        out["launch"] = others[0] if others else None
    for tr in data:
        name = tr.get("name", "")
        if "daily sum" in name:
            out["daily"] = _series(tr)
        elif "hourly sum" in name:
            out["hourly"] = _series(tr)
        elif name.startswith("Difference from average"):
            out["deviation"] = _series(tr)
        elif name.startswith("ch1:"):
            out["ch1"] = _series(tr)
        elif name.startswith("ch2:"):
            out["ch2"] = _series(tr)
    return out
