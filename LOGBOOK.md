# LOGBOOK — who did what, where to restart

One entry per work session, **newest on top**. Keep it short: the details of the method go in
[`NOTES.md`](NOTES.md), the schedule in [`PLAN.md`](PLAN.md).

Template (copy it):

```markdown
## YYYY-MM-DD — Name — topic
**Done:** what you did (files / branches / notebooks)
**Results:** numbers, figures (path), what you learned
**Problems / doubts:** what is not clear, questions for the tutors
**Next:** exact point where to restart
**AI usage:** (if any) tool + what for — needed for the report appendix
```

---

## 2026-11-20 — Paolo — channel masks, combined channel `gcr`, three SEP flags
**Done:**
- Per-channel masks for the stuck counters (config `psa.channel_masks`: e8, cu5 from 02/11/2025 01:32, cu4
  from 02/12/2025 19:03), applied in `scripts/01_preprocess_psa.py` to the single channel only
  (`preprocessing.channel_mask_minutes`, `mask_channels`), so e2–e7 stay valid. Automatic check in
  `scripts/00_psa_to_interim.py` on the 33 candidate channels → `results/tables/psa_anomalies.csv`.
- Combined GCR channel `gcr` = ch8 + e2–e7 in the hourly table (minute sum, `n_valid_gcr`, baseline, x_rel,
  z; `preprocessing.combined_channel`).
- `preprocessing.aggregate(h, "6h" | "1D")`: exact 6 h / 1 day values from the hourly table (sums of counts,
  valid minutes and expected counts), nothing stored.
- SEP flags on three levels (config `psa.sep`): `sep_flag` = SEP context (ch1/ch2, unchanged, excluded from the
  baseline), `sep_gcr` = contamination (`gcr_z` > 3 robust σ of the quiet hours, ±3 h), `sep_tail` = SEP tail
  (6 h mean of hi2 x_rel > +50%). `scripts/02_baseline_detection.py` now masks `sep_gcr` by default
  (`--sep-mask gcr|context|none`) and marks `onset_in_sep_tail`.
- Earlier the same day: `scripts/02_baseline_detection.py` reads the PSA Parquet (`--channel`, 2025 only);
  daily-noise values of NOTES §3 reconciled (1.3% between neighbouring days vs 2.6% relative to the causal
  baseline); NOTES §10: same conda environment for everyone, no pickle between scripts.
- Docs: NOTES §2.3, §2.5, §5 (steps 3, 5, 7, 11), §6.4, §7; `data/README.md` (columns, `aggregate`); PLAN.
  Tests: 12 (`tests/test_psa.py`).
**Results:**
- Hourly table: 267 columns. `gcr` ≈ 3,570 counts/h; hourly x_rel noise 3.2% (ch8 5.9%).
- `gcr_z` is not N(0, 1): robust std 1.89 on quiet hours (shared counts + slow GCR variations relative to the
  causal baseline) → thresholds must be calibrated on quiet data.
- SEP hours in 2025: context 9.9%, `sep_gcr` 4.3%, `sep_tail` 4.3%. The 647 hours flagged only by the context
  flag have `gcr` x_rel median −2.2% (FD hours, not contamination).
- B1 on `gcr` with `sep_gcr`: 17 candidates, including the January, February, June and October FDs (onsets
  06/01 04 h, 26/02 06 h, 03/06 14 h, 23/10 17 h, depths −10…−17%, all with the onset in an SEP tail). With the
  old context flag it missed January and October.
**Problems / doubts:** the stuck counters (e8/cu4/cu5) are still an open question for the tutors (NOTES §1.3);
SEP thresholds (3σ, ±3 h, +50%) are physical/quiet-data choices, to be checked on synthetic data, not on the
reference FDs (gold set). Script 03 not rerun (it rewrites the versioned figures).
**Next:** NASA matching many-to-one with `undeterminable` (from `sep_gcr` and gaps), null rate from random
times, B1 threshold calibrated on quiet hours, fix of the `0205` date in the NASA loader (PLAN phase 2).
**AI usage:** Claude (Claude Code): implementation of the tests, checks on the 2025 data, NOTES/README updates.

## 2026-11-18 — Gaia — choice of the GCR channels (track A priority)
**Done:** new `scripts/03_channel_selection.py` (+ config block `channel_selection`, `psa.gcr_combined`):
data quality, counting noise, tracking of ch8, SEP response, FD response per group on 4 reference FDs of 2025
(Jan, Feb, Jun, Oct), minute-level correlations (shared counts), greedy forward selection. Tables
`results/tables/chsel_*.csv`, figures for the report `report/figures/chsel_*.{pdf,png}` (versioned). Updated NOTES §1.2, §2.3, §2.4, §5 step 11, §6.3, §7.1 and PLAN.
**Results:**
- Combined GCR channel = **ch8 + ELECTRONS 2–7** (~85,000 counts/day): hourly counting noise 5.1% → 1.9%,
  6 h noise 2.3% → 0.9%; FD depths on the reference FDs unchanged; var/mean of the summed minute counts 1.28.
- Daily scatter of ch8 on quiet days = 2.6% (Poisson 1.0%): real GCR variability dominates at daily scale and
  is not reduced by combining (2.6% → 2.2%) → the gain is at hourly/6 h resolution; detection must use the shape.
- hi2 (tutors' suggestion): SEP response ×27 ch8, FD 0.6× and ~3 days late → SEP feature only. e1: SEP ×8.
  DD: SEP ×1.5–2.6, FD a bit later; the clean DD sensors pass but add < 2% each → left out for now.
- ⚠️ e8 and cu5 (from 02/11/2025 01:32) and cu4 (from 02/12) count ~10⁷ per minute until 22/12 → excluded.
- `scripts/02_baseline_detection.py` could not be rerun: `radem_hourly.pkl` was written by a newer pandas
  (string dtype) → regenerate it, or better port the script to the PSA table (PLAN phase 2).
**Problems / doubts:** cause of the e8/cu anomaly (tutors); the 4 reference FDs are future gold-set events
(used only as a loose coherence check → state it in the report).
**Next:** add the combined channel to `01_preprocess_psa.py`; injector on the 7 channels (track C); show the
`chsel_*` figures at the call of 23 Nov.
**AI usage:** Claude: wrote `03_channel_selection.py` and the figures, ran it on the 2025 PSA data, updated
NOTES/PLAN/LOGBOOK.
**Later (same day):** figures improved (LaTeX-style labels, y axis linear up to +20% and log above so the
SEP peaks stay in the frame, legends outside the plots, group separators in the correlation matrix) and
saved directly in `report/figures/` (new config key `paths.report_figures_dir`); old copies moved to
`results/figures/_to_delete/` (can be deleted). NOTES §2.4: one paragraph per figure (what it shows, what we
conclude); NOTES §1.3: question to the tutors on the e8/cu4/cu5 count anomaly.

## 2026-11-17 — Paolo — NOTES/PLAN update after the PSA download
**Done:** following the download of the PSA raw RADEM files (`sc` + `hk`, 01/12/2024 → 31/12/2025, `data/raw/psa/`), updated NOTES (§1.2–1.4 scope and open questions, §2.3–2.4 channels, §3 inventory and 2025 numbers, §4–§7, §10), PLAN (scope, phases 1–3, extensions), README (Python version, data) and `data/README.md` (PSA layout, how to get the files, quirks). First look at the 2025 data on `RADEM_data.csv`. Branch `paolo-test`.
**Results:**
- Main scope = 2025 (data from 01/12/2024 only for the baseline); rest of Config 2 and Config 1 = possible later extensions (NOTES §1.4).
- The PSA `sc` files contain all channels + `CONFIGURATION_ID` per minute; in Config 2 ELECTRONS, DD and HEAVY_IONS bin 2 also count GCR (NOTES §2.3). Third configuration on 04/08/2024 (proton bin 3 only).
- With ch8 alone: no significant mean drop around the NASA Impact predictions (−0.7%, p ≈ 0.10); SEPs in 10% of the 2025 hours; ±24 h windows cover 58% of 2025 (NOTES §3).
- Code issues found: NASA date typo `0205`, one-to-one NASA matching, baseline `min_periods` depending on the series length (PLAN phases 1–2).
**Problems / doubts:** which PSA channels to combine and whether their counts are independent; configuration ids in 2025; are the CSV timestamps UTC? (NOTES §1.3).
**Next:** PSA loader + checks (CDFs readable, `CONFIGURATION_ID`, PSA PROTONS = CSV ch1–ch8, housekeeping mask), then counts per channel and response to the FDs and SEPs of 2025 (PLAN phase 1).
**AI usage:** Claude (Claude Code): analysis of the documents, code and 2025 data; check of the PSA file contents.

## 2026-11-12 — Claudia — review of NOTES/PLAN and data check
**Done:** read the tutors' brief and slides, Adel's table and plots, the backward catalogue, the NASA lists and `RADEM_data.csv`; reviewed NOTES §1–8; revised NOTES on branch `claudia/plan-review` (PR #1, merged); aligned PLAN with the revised NOTES on branch `claudia/plan-update` (PR #2).
**Results:**
- Main scope = Config 2, 11/07/2024 → 31/03/2026; Config 1 only as extension (NOTES §1.4).
- NASA matching: ±24 h main tolerance (tutor's email), ±12 h as sensitivity.
- ch8 noise on 447 quiet days of C2: Poisson per minute (var/mean ≈ 1.02); 1.3% per day → 3σ ≈ 4%.
- In Config 2 only ch8 counts GCR (ch2–ch7 zero in ~75–97% of the minutes).
- Adel's table has no FB dates/lags except the example; his plots use a different version of the pre-July-2024 data, but match our CSV in Config 2.
**Problems / doubts:** heavy-ion channels (priority); configuration changes in 2026 not visible in the data, to be confirmed.
**Next:** merge PR #2; set up env + `config/local.yaml`, run `01_preprocess.py`; reproduce Adel's plots on 2025 events.
**AI usage:** Claude: explained NOTES/PLAN and the data files, checked data facts on the CSV and Adel's plots, drafted the NOTES revision and the PLAN alignment.

## 2026-11-11 — Gaia — project setup
**Done:**
- Created the repository `juice-radem-forbush` (structure, `src/radem_fd` package, scripts 01–02, notebooks 01–02, tests, LaTeX skeleton).
- Reorganised the project folder: everything that is not code is in `../Materiale/` (articles, data, tutors' material).
- Wrote NOTES.md (from the notes on FD/data/ML + answers of the call of 9 Nov), PLAN.md, LOGBOOK.md.
- `config/local.yaml` (not versioned) points to `../Materiale/...`.

**Results:**
- `scripts/01_preprocess.py` works on the full dataset (16/04/2023 → 31/03/2026, 25,925 hourly bins, 83.7% valid).
- **ch8 has only ~480 (C1) / ~380 (C2) counts per hour** → ~5% Poisson noise per hour, ~1% per day (see NOTES §3). Detection must work at 6 h–1 day resolution or integrate the whole profile.
- B1 first smoke test (x_rel smoothed 24 h, threshold −3%, ≥12 h): ~50 candidates. Artefact at the C1→C2 change (09/07/2024) to be masked.
- Tests: `pytest -q` → 3 passed.

**Problems / doubts:** `RADEM_data.csv` has only proton channels (no heavy-ion channels mentioned by the tutors); C3/C4 dates and energies unknown (NOTES §1.3).

**Next:** set up the environment (`pip install -r requirements.txt`, needed `openpyxl` for the 2025 xlsx), EDA notebook, reproduce Adel's plots, split tracks A/B/C (PLAN phase 1).

**AI usage:** Claude (Claude Code) used to set up the repository structure, template code and to draft NOTES/PLAN from our notes.

## 2026-11-09 — All — first call with tutors
**Done:** call with Marco, Beatrice, Olivier, Adel. Answers and decisions → NOTES §1.2.
**Next:** wait for data (received) and start preprocessing; next call Mon 23 Nov.
