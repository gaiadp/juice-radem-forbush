"""Solar-MACH tables: NASA Impact predictions without an FD at JUICE, FDs without a NASA prediction, and the
spacecraft aligned with JUICE at those times (results/solar_mach/README.md; read by scripts/31_other_instruments.py).

Why: RADEM alone cannot tell a CME that missed JUICE from a wrong forecast; a spacecraft on nearly the same radial
line from the Sun can. These tables list the cases to look at and the spacecraft close to JUICE in longitude.

Positions: JPL Horizons (the source Solar-MACH uses), heliocentric vectors in the IAU_SUN "body equator and node of
date" frame. In that frame the longitude difference of two bodies is their Stonyhurst longitude difference and the
latitude is the heliographic latitude, so no astropy / sunpy is needed. Checked against the tables made with
Solar-MACH on 06/12: identical within 0.1° and 0.01 AU.
"""
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
MJD0 = pd.Timestamp("1858-11-17", tz="UTC")
SOLAR_MACH_LINK = ("https://solar-mach.streamlit.app/?embedded=true&date={date}&time={time}&coord_sys=1"
                   "&plot_spirals=1&plot_sun_body_line=1&plot_trans=0&plot_markers=Numbers&long_offset=270")


def _horizons_query(command: str, times: pd.DatetimeIndex, timeout: float = 60) -> str:
    """Raw Horizons answer: heliocentric position vectors (AU) of one body at the given UTC times."""
    jd = (times - MJD0) / pd.Timedelta("1D") + 2400000.5
    q = {"format": "json", "COMMAND": f"'{command}'", "EPHEM_TYPE": "VECTORS", "CENTER": "'500@10'",
         "REF_PLANE": "BODY", "TLIST": " ".join(f"'{j:.6f}'" for j in jd), "TLIST_TYPE": "JD", "TIME_TYPE": "UT",
         "VEC_TABLE": "1", "OUT_UNITS": "AU-D", "CSV_FORMAT": "YES", "VEC_LABELS": "NO", "OBJ_DATA": "NO"}
    with urllib.request.urlopen(f"{HORIZONS_URL}?{urllib.parse.urlencode(q)}", timeout=timeout) as r:
        res = json.load(r)
    if "$$SOE" not in res.get("result", ""):
        raise RuntimeError(f"Horizons: no ephemeris for {command}: {res.get('error', res.get('result', ''))[:300]}")
    return res["result"]


def heliographic_positions(command: str, times) -> pd.DataFrame:
    """Distance from the Sun and heliographic longitude / latitude of one body (JPL Horizons).

    Args:
        command: Horizons id of the body (e.g. "-28" JUICE, "399" Earth).
        times: UTC times (anything pandas.to_datetime accepts).
    Returns:
        DataFrame indexed like `times` with r_au, lon_deg (inertial, in the solar equator; only differences between
        bodies are meaningful) and lat_deg.
    """
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    u = t.unique().sort_values()                      # Horizons returns the times sorted and once each
    body = _horizons_query(command, u).split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    xyz = np.array([[float(v) for v in line.split(",")[2:5]] for line in body])
    r = np.linalg.norm(xyz, axis=1)
    pos = pd.DataFrame({"r_au": r, "lon_deg": np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])),
                        "lat_deg": np.degrees(np.arcsin(xyz[:, 2] / r))}, index=u)
    return pos.reindex(t)


def relative_positions(positions: dict, reference: str) -> dict:
    """Longitude and latitude of every body relative to the reference body (Stonyhurst differences).

    Args:
        positions: {body name: `heliographic_positions` table}, all on the same times, including `reference`.
        reference: name of the reference body (JUICE).
    Returns:
        {body name: DataFrame with dlon_deg (wrapped to -180..180, positive = west of the reference), dlat_deg, r_au}
        for every body but the reference.
    """
    ref = positions[reference]
    return {k: pd.DataFrame({"dlon_deg": (p["lon_deg"] - ref["lon_deg"] + 180) % 360 - 180,
                             "dlat_deg": p["lat_deg"] - ref["lat_deg"], "r_au": p["r_au"]})
            for k, p in positions.items() if k != reference}


def alignment_cells(rel: dict, i: int, aligned_deg: float, weak_deg: float, dlat_min_deg: float) -> tuple[str, str]:
    """The two alignment cells of one table row (format read back by `insitu.parse_bodies`).

    Args:
        rel: output of `relative_positions`; i: position of the row in its tables.
        aligned_deg, weak_deg: |Δlon| limits of the aligned and weak classes; dlat_min_deg: Δlat shown above this.
    Returns:
        (aligned, weak): "name (+0.1°, 1.59 AU); ..." ordered by |Δlon|, with ", Δlat +7.4°" when |Δlat| is above
        dlat_min_deg; "-" when empty.
    """
    cls = {"aligned": [], "weak": []}
    for name, t in rel.items():
        d, dl, r = t["dlon_deg"].iloc[i], t["dlat_deg"].iloc[i], t["r_au"].iloc[i]
        if abs(d) > weak_deg:
            continue
        txt = f"{name} ({d:+.1f}°, {r:.2f} AU" + (f", Δlat {dl:+.1f}°" if abs(dl) > dlat_min_deg else "") + ")"
        cls["aligned" if abs(d) <= aligned_deg else "weak"].append((abs(d), txt))
    return tuple("; ".join(s for _, s in sorted(v)) or "-" for v in (cls["aligned"], cls["weak"]))


def solar_mach_link(t: pd.Timestamp, link_bodies: list[str]) -> str:
    """Solar-MACH link at time t (Stonyhurst coordinates) with the given bodies, 400 km/s spirals."""
    q = "".join(f"&bodies={b.replace(' ', '+')}" for b in link_bodies) + "&speeds=400" * len(link_bodies)
    return SOLAR_MACH_LINK.format(date=f"{t:%Y%m%d}", time=f"{t:%H%M}") + q + "&"


def lower_median(times: pd.Series) -> pd.Timestamp:
    """Median of a set of times; for an even number, the earlier of the two middle ones (an actual prediction)."""
    s = pd.to_datetime(times, utc=True).sort_values()
    return s.iloc[(len(s) - 1) // 2]


def impact_rows_without_fd(predictions: pd.DataFrame, statuses: dict, onsets: dict, window_h: float) -> pd.DataFrame:
    """Groups of NASA predictions that contain an Impact prediction and that no detector confirms.

    Args:
        predictions: one script-05 table at the main tolerance (columns activity_id, predicted_impact_time, group);
            the predictions and their groups are the same in every such table.
        statuses: {detector: script-05 group table (group, impact_type, status)} of the same tolerance.
        onsets: {detector: onsets of its catalogue}, for the FDs listed within ±window_h.
        window_h: FDs farther than this from the predicted arrival are not listed.
    Returns:
        One row per group whose status is not_observed for every detector: predicted_arrival_utc (`lower_median` of
        its predictions), fd_at_juice_within_72h ("M1 +40 h; B2 +40 h": per detector the nearest onset within
        ±window_h, ordered by |lag|; "none"), nasa_cme_ids.
    """
    st = pd.concat({k: g.set_index("group")[["impact_type", "status"]] for k, g in statuses.items()}, axis=1)
    keep = [g for g, r in st.iterrows()
            if (r.xs("impact_type", level=1) == "Impact").all() and (r.xs("status", level=1) == "not_observed").all()]
    rows = []
    for g in keep:
        p = predictions[predictions["group"] == g]
        t = lower_median(p["predicted_impact_time"])
        fds = []
        for k, o in onsets.items():
            lag = (pd.to_datetime(o, utc=True) - t) / pd.Timedelta("1h")
            lag = lag[np.abs(lag) <= window_h]
            if len(lag):
                lg = lag.iloc[int(np.argmin(np.abs(lag.to_numpy())))]
                fds.append((abs(lg), f"{k} {lg:+.0f} h"))
        rows.append({"predicted_arrival_utc": t, "fd_at_juice_within_72h": "; ".join(s for _, s in sorted(fds)) or "none",
                     "nasa_cme_ids": " ".join(p["activity_id"])})
    return pd.DataFrame(rows)


def fd_rows_without_prediction(onsets: dict, predictions: pd.DataFrame, gold: pd.DataFrame, merge_h: float,
                               tol_h: float, gold_tol_h: float) -> pd.DataFrame:
    """Reliable FDs at JUICE with no NASA prediction of any type within ±tol_h.

    Args:
        onsets: {detector: onsets of its catalogue}; onsets of any detector chained within merge_h = one FD.
        predictions: script-05 table (activity_id, predicted_impact_time, impact_type).
        gold: gold-set events (onset, level); certain or probable within ±gold_tol_h of an onset label the FD.
        merge_h, tol_h, gold_tol_h: hours.
    Returns:
        One row per FD found by at least two detectors or matching a certain / probable gold event, whose median
        onset has no prediction within ±tol_h: fd_onset_utc, detectors, gold_set_label, nearest prediction (time,
        type, onset minus prediction in hours, CME id).
    """
    on = pd.concat([pd.DataFrame({"det": k, "onset": pd.to_datetime(o, utc=True)}) for k, o in onsets.items()])
    on = on.sort_values("onset").reset_index(drop=True)
    on["fd"] = (on["onset"].diff() > pd.Timedelta(hours=merge_h)).cumsum()
    g_cp = gold[gold["level"].isin(["certain", "probable"])]
    g_t = pd.to_datetime(g_cp["onset"], utc=True)
    pt = pd.to_datetime(predictions["predicted_impact_time"], utc=True)
    rows = []
    for _, f in on.groupby("fd"):
        levels = {lv for t in f["onset"] for lv in g_cp.loc[(g_t - t).abs() <= pd.Timedelta(hours=gold_tol_h), "level"]}
        label = "certain" if "certain" in levels else ("probable" if levels else "-")
        dets = sorted(f["det"].unique())
        t = f["onset"].median()
        if (len(dets) < 2 and label == "-") or ((pt - t).abs() <= pd.Timedelta(hours=tol_h)).any():
            continue
        k = (pt - t).abs().idxmin()
        rows.append({"fd_onset_utc": t, "detectors": ", ".join(dets), "gold_set_label": label,
                     "nearest_nasa_prediction_utc": pt[k], "nearest_nasa_type": predictions.loc[k, "impact_type"],
                     "fd_minus_prediction_h": int(round((t - pt[k]) / pd.Timedelta("1h"))),
                     "nasa_cme_id": predictions.loc[k, "activity_id"]})
    return pd.DataFrame(rows)


def add_positions(table: pd.DataFrame, time_col: str, bodies: dict, sm: dict) -> pd.DataFrame:
    """Columns juice_distance_au, aligned_0_10deg, weak_10_30deg and solar_mach_link of a Solar-MACH table.

    Args:
        table: rows with UTC times in `time_col`.
        time_col: column with the time of each row (positions are computed at that time).
        bodies: {name in the tables: Horizons id}; its first entry is the reference (JUICE).
        sm: config other_instruments.solar_mach (aligned_deg, weak_deg, dlat_min_deg, link_bodies).
    Returns:
        A copy of `table` with the four columns; times written as "YYYY-MM-DD HH:MM".
    """
    out = table.copy().reset_index(drop=True)
    t = pd.to_datetime(out[time_col], utc=True)
    ref = next(iter(bodies))
    pos = {name: heliographic_positions(str(cmd), t) for name, cmd in bodies.items()}
    rel = relative_positions(pos, ref)
    cells = [alignment_cells(rel, i, sm["aligned_deg"], sm["weak_deg"], sm["dlat_min_deg"]) for i in range(len(out))]
    out.insert(out.columns.get_loc(time_col) + 1, "juice_distance_au", pos[ref]["r_au"].round(2).to_numpy())
    out["aligned_0_10deg"] = [c[0] for c in cells]
    out["weak_10_30deg"] = [c[1] for c in cells]
    out["solar_mach_link"] = [solar_mach_link(x, sm["link_bodies"]) for x in t]
    for c in out.columns:
        if c.endswith("_utc"):
            out[c] = pd.to_datetime(out[c], utc=True).dt.strftime("%Y-%m-%d %H:%M")
    return out
