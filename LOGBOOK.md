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
