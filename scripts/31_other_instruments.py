"""Step 31: data of the spacecraft aligned with JUICE (results/solar_mach/README.md).

Usage (from the repo root, after scripts 05 and 37):
    python scripts/31_other_instruments.py
Input : results/solar_mach/{impact_predictions_without_fd,fd_without_nasa_prediction}.csv (Solar-MACH alignments),
        results/tables/nasa_vs_*_tol24h.csv (predicted arrival of every CME, script 05),
        data/interim/radem_psa_hourly.parquet, catalogues of config other_instruments.solar_mach.detectors;
        STEREO-A data, downloaded to data/raw/stereo_a/ on the first run (STEREO Science Center, ~150 MB, ~1 min);
        Solar Orbiter and Parker Solar Probe hourly data (NASA SPDF COHOWeb, ~170 kB per month) to data/raw/
        solar_orbiter/ and data/raw/psp/
Output: results/solar_mach/aligned_spacecraft_check.csv,
        results/figures/other_instruments/<YYYYMMDD>_<spacecraft>.png

For every spacecraft within 10° of JUICE (and the spacecraft with data, other_instruments.weak_spacecraft, within
30°) on the dates of the two Solar-MACH tables:
- expected arrival window at that spacecraft (config other_instruments): NASA prediction rows -> each CME of the row
  keeps the mean speed from the Sun to JUICE of its own predicted arrival (`insitu.expected_arrival`), window = earliest
  to latest estimate ± arrival_margin_h; FD rows (no CME launch time) -> radial transit from JUICE at fd_speed_kms
  (`insitu.radial_transit_window`);
- spacecraft with data (STEREO-A, Solar Orbiter, Parker Solar Probe: `insitu.spacecraft_hourly`): hourly field and
  proton moments ± half_window_d days around the window, one figure, and the maximum of |B| and V in the window
  against the median of the quiet_d days before it;
- the signature read by eye from the figures (config other_instruments.assessment).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import pandas as pd  # noqa: E402

from radem_fd import insitu  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.plotting import plot_insitu_check  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

REFERENCE = {"prediction": "NASA Impact prediction without FD", "fd": "FD without NASA prediction"}


def load_alignments(oi: dict) -> pd.DataFrame:
    """One row per (Solar-MACH row, spacecraft) kept: |Δlon| <= aligned_deg, or <= weak_deg for weak_spacecraft."""
    rows = []
    for kind, f in oi["solar_mach_tables"].items():
        t = pd.read_csv(REPO_ROOT / f, encoding="utf-8-sig")
        tcol, ids = ("predicted_arrival_utc", "nasa_cme_ids") if kind == "prediction" else ("fd_onset_utc", "nasa_cme_id")
        for _, r in t.iterrows():
            for cls, cell in (("aligned", r["aligned_0_10deg"]), ("weak", r["weak_10_30deg"])):
                for b in insitu.parse_bodies(cell):
                    if cls == "weak" and (b["spacecraft"] not in oi["weak_spacecraft"] or abs(b["dlon_deg"]) > oi["weak_deg"]):
                        continue
                    rows.append({"reference": REFERENCE[kind], "kind": kind,
                                 "reference_time_utc": pd.Timestamp(r[tcol], tz="UTC"),
                                 "juice_distance_au": r["juice_distance_au"], "cme_ids": str(r[ids]).split(),
                                 "alignment": cls, **b})
    return pd.DataFrame(rows).sort_values(["reference_time_utc", "spacecraft"]).reset_index(drop=True)


def cme_arrivals(cfg: dict) -> pd.Series:
    """Predicted arrival at JUICE of every CME id (any script-05 table: the predictions do not depend on the
    catalogue)."""
    f = [f for f in sorted(path(cfg, "tables_dir").glob("nasa_vs_*_tol24h.csv")) if "groups" not in f.name][0]
    p = pd.read_csv(f, parse_dates=["predicted_impact_time"])
    return p.drop_duplicates("activity_id").set_index("activity_id")["predicted_impact_time"]


def expected_window(r: pd.Series, arrivals: pd.Series, oi: dict) -> dict:
    """Expected arrival window at the spacecraft of row r and the mean speeds behind it (see the module docstring)."""
    if r["kind"] == "fd":
        a, b = insitu.radial_transit_window(r["reference_time_utc"], r["juice_distance_au"], r["distance_au"],
                                            *oi["fd_speed_kms"])
        return {"window_start_utc": a, "window_end_utc": b,
                "speed_kms": "{}-{}".format(*oi["fd_speed_kms"])}
    est, v = [], []
    for cid in r["cme_ids"]:
        t_juice = arrivals.get(cid, r["reference_time_utc"])
        launch = insitu.cme_launch_time(cid)
        est.append(insitu.expected_arrival(launch, t_juice, r["juice_distance_au"], r["distance_au"]))
        v.append(insitu.mean_speed_kms(launch, t_juice, r["juice_distance_au"]))
    m = pd.Timedelta(hours=oi["arrival_margin_h"])
    return {"window_start_utc": min(est) - m, "window_end_utc": max(est) + m,
            "speed_kms": f"{min(v):.0f}-{max(v):.0f}" if len(v) > 1 else f"{v[0]:.0f}"}


def window_numbers(sw: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp, quiet_d: float) -> dict:
    """Maximum hourly |B| and speed inside the expected window against their median over the quiet_d days before."""
    w, q = sw.loc[a:b], sw.loc[a - pd.Timedelta(days=quiet_d):a]
    return {"max_B_nT": w["B"].max(), "quiet_B_nT": q["B"].median(),
            "max_V_kms": w["V"].max(), "quiet_V_kms": q["V"].median()}


def juice_context(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """RADEM hourly table and the detector onsets at JUICE (the catalogues behind the Solar-MACH tables, config
    other_instruments.solar_mach.detectors, read from paths.tables_dir)."""
    tables = path(cfg, "tables_dir")
    cats = {d: pd.to_datetime(pd.read_csv(tables / f"candidates_{tag}.csv")["onset"], utc=True).tolist()
            for d, tag in cfg["other_instruments"]["solar_mach"]["detectors"].items()}
    return pd.read_parquet(path(cfg, "psa_hourly")), cats


def check_spacecraft(r: pd.Series, win: dict, h: pd.DataFrame, cats: dict, arrivals: pd.Series, cfg: dict) -> dict:
    """Data of the spacecraft of row r around the expected window: figure and numbers of the table row."""
    oi, sc = cfg["other_instruments"], r["spacecraft"]
    w0, w1 = win["window_start_utc"], win["window_end_utc"]
    mid, half = w0 + (w1 - w0) / 2, pd.Timedelta(days=oi["half_window_d"])
    sw, source = insitu.spacecraft_hourly(sc, mid - half, mid + half, oi, REPO_ROOT)
    if not sw[["B", "V"]].notna().any().any():      # e.g. a COHOWeb month published before its data
        return {"data_used": f"{source}: no values in {mid - half:%d/%m/%Y}-{mid + half:%d/%m/%Y} yet"}
    # FD rows: the nearest NASA prediction is drawn too (its CME may be the one behind the FD, see the README)
    marks = [(r["reference_time_utc"], "-", "FD onset at JUICE")] if r["kind"] == "fd" else []
    marks += [(pd.Timestamp(arrivals[c]), (0, (4, 3)), "NASA predicted arrival at JUICE (each CME)")
              for c in r["cme_ids"] if c in arrivals]
    title = (f"{r['reference_time_utc']:%d/%m/%Y} ({r['reference']}): {sc} {r['dlon_deg']:+.1f}° from JUICE, "
             f"{r['distance_au']:.2f} AU (JUICE {r['juice_distance_au']:.2f} AU)")
    fig = plot_insitu_check(sw, h, mid - half, mid + half, (w0, w1), marks, cats, sc, title,
                            f"Data: {source}. Shaded: " + (
                                f"radial transit from JUICE at {win['speed_kms']} km/s." if r["kind"] == "fd" else
                                f"same mean speed from the Sun as to JUICE ({win['speed_kms']} km/s), "
                                f"±{oi['arrival_margin_h']} h."))
    name = f"{r['reference_time_utc']:%Y%m%d}_{sc.replace(' ', '_')}"
    save_figure(fig, path(cfg, "figures_dir") / oi["figures_subdir"] / name,
                dpi=150, exts=("png",))
    return {"data_used": source, **window_numbers(sw, w0, w1, oi["quiet_d"])}


def assessment(r: pd.Series, oi: dict) -> dict:
    """Signature and note read by eye (config other_instruments.assessment) for this row, if given."""
    for a in oi["assessment"]:
        if pd.Timestamp(a["reference_time"], tz="UTC") == r["reference_time_utc"] and a["spacecraft"] == r["spacecraft"]:
            return {"signature": a["signature"], "note": a["note"]}
    return {"signature": "not checked", "note": "no data"}


def main():
    cfg = load_config()
    oi = cfg["other_instruments"]
    rows, arrivals = load_alignments(oi), cme_arrivals(cfg)
    h, cats = juice_context(cfg)
    out = []
    for _, r in rows.iterrows():
        win = expected_window(r, arrivals, oi)
        extra = (check_spacecraft(r, win, h, cats, arrivals, cfg) if insitu.has_reader(r["spacecraft"], oi)
                 else {"data_used": oi["data_used"].get(r["spacecraft"], "none")})
        out.append({**r.drop(["kind", "cme_ids"]).to_dict(), **win, **extra, **assessment(r, oi)})
        print(f"{r['reference_time_utc']:%Y-%m-%d} {r['spacecraft']:<16} window {win['window_start_utc']:%d/%m %H:%M}"
              f" -> {win['window_end_utc']:%d/%m %H:%M}  {extra.get('data_used')}")
    t = pd.DataFrame(out)
    for c in ("reference_time_utc", "window_start_utc", "window_end_utc"):
        t[c] = t[c].dt.strftime("%Y-%m-%d %H:%M")
    cols = ["reference", "reference_time_utc", "juice_distance_au", "spacecraft", "alignment", "dlon_deg", "dlat_deg",
            "distance_au", "speed_kms", "window_start_utc", "window_end_utc", "data_used", "max_B_nT", "quiet_B_nT",
            "max_V_kms", "quiet_V_kms", "signature", "note"]
    t = t.reindex(columns=cols)
    num = ["max_B_nT", "quiet_B_nT", "max_V_kms", "quiet_V_kms"]
    t[num] = t[num].astype(float).round(1)
    t.to_csv(REPO_ROOT / oi["out_table"], index=False, encoding="utf-8-sig")
    print(f"wrote {oi['out_table']} ({len(t)} rows)")


if __name__ == "__main__":
    main()
