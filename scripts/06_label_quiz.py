"""Step 6: labelling quiz for experts and team members -> one self-contained offline HTML page.

Usage (from the repo root):  python scripts/06_label_quiz.py
Input : data/interim/radem_psa_hourly.parquet (scripts/01_preprocess_psa.py); config `label_quiz`, `period`
Output: results/label_quiz/label_quiz_<version>.html  (opens in any browser, no internet needed)
        results/label_quiz/label_quiz_<version>_key.csv  (panel code -> dates: keep it, never send it)

The page shows the data in panels of `panel_days` + `tail_days` (FD onsets are marked only in the last
`step_days` before the tail, so every day of the period is labelled once): the GCR channels relative to the
panel median, the SEP channels on a log scale and the data gaps. It shows no NASA prediction, no detector output, no SEP
flag and no date (blind labelling, NOTES §6.3): panels in random order with random codes, x axis in days of the panel.
Answers are kept in the browser, sent to the online collector ("Send answers", if `collector_url` is set in
config/local.yaml; scripts/apps_script/label_quiz_collector.gs) and/or exported as one CSV per annotator
("Download answers"). export_token is never written in the page.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd import label_quiz as lq  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402

MIN_LABEL_COVERAGE = 0.1  # panels whose labelled part is almost all gap are left out


def main():
    """Build the quiz panels, the HTML page and the answer key."""
    cfg = load_config()
    qc, per = cfg["label_quiz"], cfg["period"]
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    nv = lq.nvalid_column(qc["gcr_channels"][0])
    last = h.index[h[nv] > 0].max() + pd.Timedelta("1h")
    end = min(pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D"), last)
    start = pd.Timestamp(per["start"], tz="UTC")
    print(f"Hourly table: {h.index.min()} -> {h.index.max()}; labelled period {start:%d/%m/%Y} -> {end:%d/%m/%Y %H:%M}")

    panels, skipped = [], []
    for w in lq.panel_windows(start, end, qc["panel_days"], qc["step_days"], qc["tail_days"]):
        p = lq.build_panel(h, w["t0"], w["label_t0"], w["label_t1"], w["t1"], qc)
        if p["label_coverage"] < MIN_LABEL_COVERAGE:
            skipped.append(f"{w['label_t0']:%d/%m/%Y}")
            continue
        panels.append(p)
    panels, key = lq.blind_panels(panels, qc.get("blind_seed", 0))

    sim = lq.simulated_hourly(qc["example_seed"], qc["panel_days"] + qc["tail_days"])
    s0, day = sim.index[0], pd.Timedelta(days=1)
    example = lq.build_panel(sim, s0, s0 + (qc["panel_days"] - qc["step_days"]) * day, s0 + qc["panel_days"] * day,
                             s0 + (qc["panel_days"] + qc["tail_days"]) * day, qc)
    example = dict(lq.strip_dates(example), id="EXAMPLE")

    meta = {"version": qc["version"], "storage_version": qc.get("storage_version", qc["version"]), "generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
            "blind": True, "panel_days": qc["panel_days"],
            "step_days": qc["step_days"], "bin_h": example["bin_h"], "y_limits": qc["y_limits_pct"],
            "gcr_channels": qc["gcr_channels"], "sep_channels": qc["sep_channels"], "tail_days": qc["tail_days"],
            "gcr_sum": cfg["psa"]["gcr_combined"], "err_scale": qc.get("err_scale", {}),
            "submit_url": qc.get("collector_url", ""), "submit_token": qc.get("submit_token", "")}
    out = REPO_ROOT / "results" / "label_quiz" / f"label_quiz_{qc['version']}.html"
    lq.render(panels, example, meta, out)
    key_out = out.with_name(f"label_quiz_{qc['version']}_key.csv")
    key.to_csv(key_out, index=False)
    print(f"{len(panels)} panels ({qc['panel_days']} days, labelled part {qc['step_days']} days)"
          + (f"; left out (labelled part almost all gap): {', '.join(skipped)}" if skipped else ""))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB): open it in a browser")
    print(f"Saved {key_out}: panel code -> dates, needed to merge the answers. Do NOT send it with the quiz.")
    print("Answers: sent online to the collector" if meta["submit_url"] else
          "No label_quiz.collector_url in config/local.yaml: offline page, answers only as CSV")


if __name__ == "__main__":
    main()
