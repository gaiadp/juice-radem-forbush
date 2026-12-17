"""Step 37: the two Solar-MACH tables of results/solar_mach/ (read by scripts/31_other_instruments.py).

Usage (from the repo root, after scripts 05, 18 and the B1 / B2 / M1 catalogues; needs internet for JPL Horizons):
    python scripts/37_solar_mach_tables.py
Input : results/tables/candidates_<tag>.csv and nasa_vs_<tag>_[groups_]tol24h.csv of the detectors of config
        other_instruments.solar_mach.detectors, results/label_quiz/gold/gold_events.csv
Output: results/solar_mach/impact_predictions_without_fd.csv (Impact groups confirmed by no detector within ±24 h),
        results/solar_mach/fd_without_nasa_prediction.csv (reliable FDs without a prediction within ±24 h),
        with JUICE's distance from the Sun and the spacecraft within 10° / 30° of JUICE (results/solar_mach/README.md)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd import solar_mach  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402

PRED_COLS = ["predicted_arrival_utc", "fd_at_juice_within_72h", "juice_distance_au", "aligned_0_10deg", "weak_10_30deg",
             "solar_mach_link", "nasa_cme_ids"]
FD_COLS = ["fd_onset_utc", "detectors", "gold_set_label", "nearest_nasa_prediction_utc", "nearest_nasa_type",
           "fd_minus_prediction_h", "juice_distance_au", "aligned_0_10deg", "weak_10_30deg", "solar_mach_link",
           "nasa_cme_id"]


def main():
    cfg = load_config()
    oi = cfg["other_instruments"]
    sm = {**oi["solar_mach"], "aligned_deg": oi["aligned_deg"], "weak_deg": oi["weak_deg"]}
    tab = path(cfg, "tables_dir")
    tags = sm["detectors"]
    onsets = {k: pd.read_csv(tab / f"candidates_{v}.csv")["onset"] for k, v in tags.items()}
    statuses = {k: pd.read_csv(tab / f"nasa_vs_{v}_groups_tol{sm['tol_h']}h.csv") for k, v in tags.items()}
    preds = pd.read_csv(tab / f"nasa_vs_{next(iter(tags.values()))}_tol{sm['tol_h']}h.csv")
    gold = pd.read_csv(REPO_ROOT / cfg["figures"]["gold_events"])

    p = solar_mach.impact_rows_without_fd(preds, statuses, onsets, sm["fd_window_h"])
    f = solar_mach.fd_rows_without_prediction(onsets, preds, gold, sm["merge_h"], sm["tol_h"], sm["gold_tol_h"])
    for kind, t, tcol, cols in (("prediction", p, "predicted_arrival_utc", PRED_COLS),
                                ("fd", f, "fd_onset_utc", FD_COLS)):
        out = solar_mach.add_positions(t, tcol, sm["bodies"], sm)[cols]
        out.to_csv(REPO_ROOT / oi["solar_mach_tables"][kind], index=False, encoding="utf-8-sig")
        n_al = (out["aligned_0_10deg"] != "-").sum()
        print(f"wrote {oi['solar_mach_tables'][kind]}: {len(out)} rows, {n_al} with a spacecraft within "
              f"{oi['aligned_deg']}°")


if __name__ == "__main__":
    main()
