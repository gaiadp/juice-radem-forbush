"""Step 35: final FD catalogue and the NASA cases it confirms, for the ESA tutors (src/radem_fd/final_catalogue.py,
NOTES §6.4).

For every detector of config `final.detectors` (keys of `report.detectors`: their catalogue and its script-05 table):
- the final catalogue: every FD with its shape (depth below the pre-event level, minimum, main phase, recovery), SEP
  context, the NASA predictions within ±`final.tol_h` of the onset and the nearest gold-set event;
- the NASA cases: every confirmed prediction of the types `final.impact_types` (one row per prediction, as counted in
  Table I), with the FD that confirms it and the time difference FD onset - predicted arrival; also as a LaTeX table
  for the report;
- one RADEM figure per case (not for the report): SEP channels and the GCR channel around the FD
  (`plotting.plot_fd_detail`), with the NASA predictions confirmed by this FD (black dashed), the other predictions
  (grey) and the onsets of the other final detectors and of the gold set.
The detectors never see NASA: this script only reads their catalogues and the script-05 tables.

Usage (from the repo root), after scripts 05 (on the catalogue of every detector) and 18:
    python scripts/35_final_catalogue.py                       # detectors of config final.detectors
    python scripts/35_final_catalogue.py --detectors M1        # one detector
    python scripts/35_final_catalogue.py --types Impact "Minor Impact" "Glancing Blow"   # all impact types
Input : data/interim/radem_psa_hourly.parquet, the catalogues of report.detectors,
        results/tables/nasa_vs_<name>_tol<T>h.csv (script 05), results/label_quiz/gold/gold_events.csv (script 18)
Output: results/tables/final_<det>_catalogue.csv     one row per FD (versioned: .gitignore keeps final_*.csv)
        results/tables/final_<det>_nasa_cases.csv    one row per confirmed prediction (versioned)
        results/tables/final_<det>_nasa_cases.tex    the same as a LaTeX table (\\input in the report)
        results/figures/nasa_cases_<det>/case<NN>_<YYYYMMDD>_<activity>.png   one figure per case
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import final_catalogue as fc  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import fd_profile  # noqa: E402
from radem_fd.plotting import plot_fd_detail  # noqa: E402


def load_predictions(cfg: dict, det: str, tol_h: float) -> pd.DataFrame:
    """Script-05 table of the catalogue of `det` (one row per prediction), with UTC times and the DONKI link."""
    name = Path(cfg["report"]["detectors"][det]["catalogue"]).stem.replace("candidates_", "")
    f = path(cfg, "tables_dir") / f"nasa_vs_{name}_tol{tol_h:g}h.csv"
    if not f.exists():
        sys.exit(f"{f.name} missing: python scripts/05_nasa_comparison.py --candidates "
                 f"{cfg['report']['detectors'][det]['catalogue']}")
    pp = pd.read_csv(f)
    pp["predicted_impact_time"] = pd.to_datetime(pp["predicted_impact_time"], utc=True)
    if "unformated_link" in pp:                  # the 2025 list has the DONKI link in another column
        pp["link"] = pp["link"].fillna(pp["unformated_link"])
    return pp


def load_catalogue(cfg: dict, det: str) -> pd.DataFrame:
    """Catalogue of `det` (report.detectors), onsets as UTC times, cut to the analysis period."""
    cat = pd.read_csv(REPO_ROOT / cfg["report"]["detectors"][det]["catalogue"])
    cat["onset"] = pd.to_datetime(cat["onset"], utc=True)
    p = cfg["period"]
    end = pd.Timestamp(p["end"], tz="UTC") + pd.Timedelta(days=1)
    return cat[(cat["onset"] >= pd.Timestamp(p["start"], tz="UTC")) & (cat["onset"] < end)].reset_index(drop=True)


def plot_case(h, case, pp, cat_row, others: dict, det: str, tol_h: float, fcfg: dict, out: Path) -> Path:
    """RADEM figure of one NASA case (plotting.plot_fd_detail) -> out/case<NN>_<YYYYMMDD>_<activity>.png."""
    t0 = case["fd_onset"]
    prof = fd_profile(h, t0)
    fore = pp[["predicted_impact_time", "impact_type"]].assign(
        matched=((t0 - pp["predicted_impact_time"]) / pd.Timedelta("1h")).abs() <= tol_h)
    depth = f"depth {cat_row['depth_pct']:+.1f} %" if pd.notna(cat_row["depth_pct"]) else "depth not measured"
    title = (f"Case {case['case']}: NASA {case['impact_type']} {case['activity_id']}, predicted "
             f"{case['predicted_impact_time']:%d/%m/%Y %H:%M} UTC\n{det} FD {case['fd_id']}, onset "
             f"{t0:%d/%m/%Y %H:%M} UTC: Δt = {case['lag_h']:+.1f} h, {depth}")
    fig = plot_fd_detail(h, t0, prof, fore, others, before_d=fcfg["before_d"], after_d=fcfg["after_d"],
                         title=title, onset_label=f"{det} onset (this FD)")
    fig.subplots_adjust(top=0.89)
    f = out / f"case{case['case']:02d}_{case['predicted_impact_time']:%Y%m%d}_{case['activity_id'][:16].replace(':', '')}.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f


def other_onsets(t0, det: str, cats: dict, gold: pd.DataFrame, tol_h: float) -> dict:
    """Nearest onset of the other final detectors and of the gold set within tol_h of t0 (None if there is none)."""
    def nearest(on):
        d = (on - t0).abs()
        return on.loc[d.idxmin()] if len(d) and d.min() <= pd.Timedelta(hours=tol_h) else None
    out = {d: nearest(c["onset"]) for d, c in cats.items() if d != det}
    out["Gold"] = nearest(gold["onset"])
    return out


def run_detector(cfg, det, h, gold, cats, types, plots: bool) -> None:
    """Catalogue table, NASA cases (CSV + LaTeX) and the case figures of one detector."""
    fcfg, tol = cfg["final"], cfg["final"]["tol_h"]
    pp = load_predictions(cfg, det, tol)
    extra = cats[det][[c for c in ("score", "threshold") if c in cats[det]]]    # M1 / LR / M2 score of the peak
    table = fc.catalogue_table(cats[det]["onset"], h, pp, gold, tol, cfg["gold"]["match_tol_h"], extra)
    cases = fc.nasa_cases(pp, table, types)
    tab = path(cfg, "tables_dir")
    table.to_csv(tab / f"final_{det}_catalogue.csv", index=False, float_format="%.2f")
    cases.to_csv(tab / f"final_{det}_nasa_cases.csv", index=False, float_format="%.2f")
    (tab / f"final_{det}_nasa_cases.tex").write_text(fc.latex_cases_table(cases, det, tol, types))
    n_fd = cases["fd_id"].nunique()
    print(f"{det}: {len(table)} FDs, {int((table['nasa_n_predictions'] > 0).sum())} with a NASA prediction within "
          f"±{tol:g} h; {len(cases)} confirmed {'/'.join(types)} predictions by {n_fd} FDs, "
          f"median Δt {cases['lag_h'].median():+.1f} h")
    if plots and len(cases):
        out = path(cfg, "figures_dir") / f"nasa_cases_{det}"
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("case*.png"):           # figures of an earlier run (the cases may have changed)
            f.unlink()
        rows = table.set_index("fd_id")
        for _, c in cases.iterrows():
            plot_case(h, c, pp, rows.loc[c["fd_id"]], other_onsets(c["fd_onset"], det, cats, gold,
                                                                   cfg["gold"]["match_tol_h"]), det, tol, fcfg, out)
        print(f"   -> {out} ({len(cases)} figures)")
    print(f"   -> {tab}/final_{det}_{{catalogue,nasa_cases}}.csv, final_{det}_nasa_cases.tex")


def main():
    """Final catalogue, NASA cases and case figures of every final detector."""
    cfg = load_config()
    fcfg = cfg["final"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detectors", nargs="+", default=fcfg["detectors"], choices=list(cfg["report"]["detectors"]))
    ap.add_argument("--types", nargs="+", default=fcfg["impact_types"])
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    h = pd.read_parquet(path(cfg, "psa_hourly"))
    gold = pd.read_csv(REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    cats = {d: load_catalogue(cfg, d) for d in args.detectors}
    for det in args.detectors:
        run_detector(cfg, det, h, gold, cats, args.types, not args.no_plots)


if __name__ == "__main__":
    main()
