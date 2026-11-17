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
