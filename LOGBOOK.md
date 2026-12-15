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

## 2026-12-15 — Gaia — repository without the report, more versioned outputs (branch `main`)
**Done:** committed `injector_realism_summary.csv` with the 11-event gold set (the value of the report) and removed
`report/` from the repository (the report is kept outside git). Figures of the report now written by script 30 to
`results/figures/report/` (`config paths.report_figures_dir`) and versioned there. Newly versioned (`.gitignore`):
`models/m1_v4_logreg/` (5 × 6 KB, so README step 11 is `--eval-saved` like M1 and M2),
`results/tables/nasa_vs_*_summary.csv` (Table I, NASA tolerances of the appendix),
`results/label_quiz/gold/gold_events.csv` and `agreement.csv` (kappa of the experts, anonymised). README updated
(structure, step 11, step 20, old step 22 removed, figure paths, pre-trained models).
**Results:** the local logistic models (10/12) give the committed rows of Table I (17 / 17 / 18 candidates, 11 Impact
groups confirmed).
**Problems / doubts:** the ablations of Table I (`m1_v4_b2only`, `m1_v4_noSEP`, `m1_v3`) and `candidates_B1_ch8.csv`
have no command in the README and no versioned model: a clean clone cannot rebuild those rows of
`summary_comparison.csv`.
**Next:** add the ablation commands to the README; Claudia and Paolo: back up local edits of `report/` before pulling.
Afterwards: no mention of the report left in code, config, README (except the section "From the report to the
code", kept for now), `.gitignore` and notebooks: script 30 renamed `30_main_figures.py`, figures in
`results/figures/main/`, config block `report` renamed `figures` (scripts 30, 32, 34, 35, notebooks 03 and 03b),
`paths.report_figures_dir` -> `paths.figures_main_dir`; the local `report/` folder is ignored through
`.git/info/exclude` (not versioned). NOTES and LOGBOOK unchanged (to be removed later).
**AI usage:** Claude: check of the repository, edits of `.gitignore`, README, config, scripts 30 and hash_outputs, renaming, this entry.

## 2026-12-14 — Claudia — final repository, final detector and report rewrite (branch `claudia/final-repo`)
**Done:** after the call with the teaching assistant (README must explain download and reproduction, anonymous quiz file, clear narrative in the report, secondary material in the appendix, clean repository): anonymised gold set (`scripts/07_fetch_quiz_answers.py --anonymise` -> `data/gold/`, annotators expert-A..E), `gold.public_dir` and `gold.exclude_annotators` in the config, `tests/test_quiz_answers.py`; secondary scripts moved to `scripts/extra/`; PLAN.md and TUTOR_QUESTIONS.md removed; pinned `environment.yml` and `requirements.txt`; README rewritten (22-step reproduction table, data download, models); expert names removed from NOTES; full pipeline rerun (scripts 02-35); report rewritten around one story (labels without ground truth -> ladder B0, B1, B2, M1, LR, M2 -> NASA validation); `for_tutors` package rebuilt with the final detector (captions of the FD figures now built from `fd_details.csv`).
**Results:** `pytest -q` 185 passed. Gold set 25 events (14 uncertain, 9 probable, 2 certain; kappa 0.06-0.84). Final detector M1: 18 FDs, 16 of 77 Impact predictions confirmed (chance 0.067), 7 FDs behind them; B1: 22 predictions by 10 FDs (different detector, not a change of gold set). On the 11 certain+probable events B0 and B1 have the same recall (10/11) and precision (0.59); no detector is significantly better than a threshold rule. Median lag Impact groups: M1 +1.9 h, B1 +2.0 h, gold +7.2 h. Report body fits in 4 pages (8 with appendices).
**Problems / doubts:** B0 onset error (3.5 h) is at day resolution, 7 of 11 gold onsets are within 1.5 h of midnight UTC; permission to publish NASA lists, tutor tables and the anonymised quiz answers is still to be confirmed by the tutor; the AI-use appendix of the report is a common draft to be checked by each member.
**Next:** Gaia reads the report (15/12), report to the tutors in the evening; 16/12 AI-use appendix, remove LOGBOOK.md from the delivered repository (copy kept outside), push after the tutor's reply, final checks; submission 17/12 16:00.
**AI usage:** Claude: reviewed and rewrote the report and the README, drafted the anonymisation code and tests, ran the checks on the outputs, drafted the emails to the tutor and the appendix on AI use.

## 2026-12-13 — Paolo — final catalogue and NASA cases for the tutors (branch `main`, uncommitted)
**Done:** tutors' requests (2) "a table with the list of NASA detected cases, with the time difference of the predicted
impact" for the report and (3) "for each case a RADEM plot" (not for the report): `src/radem_fd/final_catalogue.py`
(`catalogue_table`, `nasa_cases`, `latex_cases_table`), config `final` (detectors B1, M1; Impact predictions; ±24 h),
`scripts/35_final_catalogue.py` → `results/tables/final_<det>_catalogue.csv`, `final_<det>_nasa_cases.csv` (versioned
by the `final_*.csv` rule of `.gitignore`), `final_<det>_nasa_cases.tex`, `results/figures/nasa_cases_<det>/`;
`tests/test_final_catalogue.py` (3 tests), `pytest -q` 184 passed. NOTES §6.4, PLAN, README.
**Results:** B1: 17 FDs, 22 confirmed Impact predictions by 10 FDs (as in Table I), median Δt +7.5 h; M1: 18 FDs, 16
predictions by 7 FDs, median +1.2 h. Several predictions share one FD (6 for 27/04/2026).
**Problems / doubts:** the final detector is not chosen yet; B1's Δt include its onset delay (about +10 h on the gold set).
**Next:** choose the final detector, put its table in the appendix of the report, send the case figures to the tutors.
**AI usage:** Claude: code of the module, script and tests, NOTES text.

## 2026-12-12 — Paolo — gold set counted in other ways (branch `main`, uncommitted)
**Done:** `src/radem_fd/gold_schemes.py` (vote matrix of the gold events; weighted / minimum-votes / leave-one-out
counts; Dawid–Skene by EM; agreement weights), config `gold.schemes` (22 counts after expanding "one tutor counted
twice" and "without one tutor"), `scripts/34_gold_schemes.py` → `results/tables/gold_schemes_{events,metrics,
annotators}.csv`, `results/figures/gold_schemes.png`; `tests/test_gold_schemes.py` (7 tests), `pytest -q` 181
passed. NOTES §6.3, §8; PLAN; README; the report `\todo` on weighting the experts now points to the results.
**Results:** the tutors' marks are nested (Adel marked all 25 events; Marco ⊂ Beatriz ⊂ Olivier, Marco ⊂ Miho), so
every count keeps 6, 7, 8, 9, 10, 11 or 14 of the same events (any vote: 25); Dawid–Skene and agreement weights give
back the 11 of the majority. B1's recall lead (10/11 vs 8/11 for M1) comes from 28/01 and 02/07/2026 (3 of 5): without
the 3-of-5 events B1 = M1 = 1.00; with the 2-of-5 events B1 = M1 = 0.79. No paired difference with B1 is significant
under any count (p ≥ 0.25); M1 onset MAE 7.0–8.0 h under all counts, B1 9.7–13.4 h.
**Problems / doubts:** the report paragraph is still to write; the confidence-weighted count is unfair to tutors
who gave confidences (blank counts as 1).
**Next:** report paragraph on weighting the experts (team decision on what to say about the B1 vs M1 recall).
**AI usage:** Claude: tests, NOTES text.

## 2026-12-11 — Paolo — Full run of script 33: B0–B2 vs M1 on the same synthetic FDs (branch `paolo/onset-paired`)
**Done:** ran 33 (all 5 folds) → 21 → 30; paired comparison with M1 / LR on the same FDs and a check of the chance
rate (NOTES §8). Fixes: `heldout_rules_hits.csv` now keeps 4 decimals (depths rounded to 0.01 moved FDs across the
bin edges when the file is read back; the recall table was right); the synthetic panel of script 30 draws every
held-out curve solid (B1 and B2 were still dashed as "other injections"); `utils.save_figure` writes PDFs without
creation date, so re-running a script no longer changes unchanged figures. `pytest -q` 174 passed.
**Results:** recall corrected 3–5 % / 5–8 %: B0 0.30 / 0.64, B1 0.31 / 0.66, B2 0.34 / 0.74, M1 0.38 / 0.71 (report
before: B1 0.27 / 0.67 from other injections). On the same FDs M1 finds more 3–5 % FDs than B1 (222 vs 98 found by
one only, p < 10⁻¹¹) and fewer above 8 % (41 vs 100, slow falls). The plain-window chance is a lower bound (plain
windows avoid real B1 events, FD windows only those deeper than 5 %; only FD windows have SEPs): on FDs ≤ 1 % deep
the hit rates are B1 0.07, M1 0.14, LR 0.27. With these as chance, M1 − B1 at 3–5 % is still +0.09 (+0.03 to +0.15),
but LR falls from 0.41 to 0.30 (it fires after injected SEPs).
**Problems / doubts:** which chance rate to give in the report (plain windows, or both); the first look on folds 0–1
was too optimistic for B1 (raw 3–5 % recall 0.17–0.53 between folds).
**Next:** agree the synthetic columns, sentences and captions of Table I / Fig. 2; B0 catalogue (02b → 05 → 19 → 21)
still not run.
**AI usage:** Claude: paired analysis, chance check, fixes, NOTES / PLAN / LOGBOOK text.






## 2026-12-11 — Paolo — B0, B1, B2 on the same synthetic FDs as M1 (branch `paolo/onset-paired`)
**Done:** `calibration.window_onsets` (onsets of B0 / B1 / B2 on one window of the dataset, in the configuration of
their catalogues) and `scripts/33_heldout_rules.py` (all the windows of `dataset.version`: per-FD hits and the
recall corrected for chance per depth bin, scored as M1 in script 21); script 21 uses this table for B0 / B1 / B2
when it has the threshold of the catalogue (fallback: script 11). Test `test_window_onsets_on_a_dataset_window`;
`pytest -q` 174 passed. NOTES §8, PLAN, README.
**Results:** first look only (folds 0–1, 400 windows per type and fold, ~2.5 min): chance 0 for B0 and B1, 0.16 for
B2 (B2 fires on quiet windows about 0.7 times per month); recall corrected 3–5 % / 5–8 %: B0 0.38 / 0.63, B1 0.41 /
0.64, B2 0.47 / 0.70 (M1 on these windows, report: 0.39 / 0.71). If the full run confirms it, the gap between the
rules and M1 on shallow FDs in Table I came from the two different synthetic sets.
**Next:** full run of 33 (~15–20 min) → 21 → 30; report sentences on the synthetic recall to agree in the team.
**AI usage:** Claude: design, code, test, first-look run, NOTES / PLAN / README / LOGBOOK text.

## 2026-12-11 — Paolo — B0 catalogue for the B0 row of Table I (branch `paolo/onset-paired`)
**Done:** `scripts/02b_b0_catalogue.py`: B0 catalogue (`baseline_b0.run_b0`, gaps version on ch8, config `b0`,
threshold −2 %) → `results/tables/candidates_B0_gaps_ch8.csv`, read by scripts 05, 19 and 21 like the other
catalogues (`--mode literal` for Adel's version, not calibrated). Test
`test_run_b0_gaps_gives_the_onsets_of_the_calibrated_detector` (same onsets as the detector "B0 ch8" of the
calibration); `pytest -q` 173 passed. NOTES §8, PLAN, README.
**Results:** smoke run: 17 candidates in scope at −2 % (B1 17, B2 18), so B0 can be compared at the same number of
candidates. The scripts 05 → 19 → 21 are not rerun yet.
**Next:** run 02b → 05 → 19 → 21 and fill the B0 row of the report.
**AI usage:** Claude: script, test, NOTES / PLAN / README / LOGBOOK text.

## 2026-12-10 — Paolo — NASA 2024 times: offset only for times without a time zone (branch `paolo/onset-paired`)
**Done:** `io.load_nasa_predictions` applies the −1 h of `NASA_TIME_OFFSETS` only to times written without a time zone
(`io._has_time_zone`); test `test_loader_shifts_the_2024_list_only_without_time_zone`. NOTES §1.4 (text and file
table). Rerun here: 05 on every catalogue, 21, 25, 27, 28, 31.
**Results:** two versions of `Juice_impacts_20240101_20241231.csv` circulate with the same name: `;` + `dd/mm/yyyy
HH:MM`, 1 h late (the one the offset was written for), and `,` + ISO times with "Z" (`2024-11-27T11:34Z`), equal to
the raw NASA list (`Juice_impacts_20200101_20260108.xlsx` in the tutors' material). On this machine the second one was
shifted too, so the 2024 predictions were 1 h early (10:34 instead of 11:34): this is why the NASA lag intervals of
the local rerun differed from the report (B1 −5.2 instead of −4 h) and why the windows of the 10/12/2024 rows of
`aligned_spacecraft_check.csv` had moved. After the fix both versions give the raw NASA times.
**Next:** check that the numbers of the report do not change on the other machines (they had the `;` version, which
was already corrected).
**AI usage:** Claude: found the two versions of the file and the raw list, wrote the fix and the test, reran.

## 2026-12-10 — Paolo — Solar Orbiter, Parker Solar Probe and MAVEN for the aligned spacecraft (branch `paolo/onset-paired`)
**Done:** `insitu.read_coho_hourly` / `coho_hourly` / `spacecraft_hourly` / `has_reader` (NASA SPDF COHOWeb merged
hourly field + proton moments, one CDF of ~170 kB per month; config `other_instruments.coho`), script 31 for every
spacecraft with a reader (figures `<date>_<spacecraft>.png`, no figure when the data have no values), weak alignments
of Solar Orbiter and Parker Solar Probe kept (`weak_spacecraft`); `insitu.outside_mars_bow_shock` (Vignes et al. 2000
conic) to check MAVEN; first by-eye reading of the 7 new figures in config `other_instruments.assessment`; 4 tests in
`tests/test_insitu.py` (`pytest -q` 171 passed). NOTES §6.4, PLAN, README, data/README, `results/solar_mach/README.md`.
**Results:** 15 rows instead of 10 in `results/solar_mach/aligned_spacecraft_check.csv`. Solar Orbiter 31/03/2025
(−8°) no (fast hot stream), 10/12/2024 (−27°) no; Parker Solar Probe 17/05/2025 (+8°) unclear (compression on 16/05,
then a data gap), 24/04/2025 (+15°) unclear (short shock-like jump), 31/03/2025 and 13/06/2025 unclear (gaps,
perihelion), 19/04/2025 no; 03/07/2026: no values yet in the COHOWeb files. None of the aligned Impact groups without
an FD shows a clear CME at the other spacecraft. MAVEN: in the window at Mars (11–14/12/2024) the apoapsis (2.3 R_M,
near the terminator) is inside the bow shock (0 % upstream samples on 10–11/12, 16 % on 14/12; with a 10 % margin
none before 18/12): no upstream solar wind, Mars stays at the MEX plot.
**Problems / doubts:** the by-eye readings need a second look by the team. The windows of the 10/12/2024 rows had
moved by 1.4–2.4 h compared with the table of the morning: see the next entry (NASA 2024 times on this machine).
**Next:** team check of the readings; report Future-work sentence; Parker Solar Probe 03/07/2026 when its data are
public.
**AI usage:** Claude: the tests, the first reading of the figures and the NOTES / PLAN / README text.

## 2026-12-10 — Paolo — onset errors of the detectors on the same gold events (branch `paolo/onset-paired`)
**Done:** `scripts/32_onset_paired.py` + config `evaluation.onset_paired`: per detector of `report.detectors` the
signed onset errors on the certain + probable gold events (bias, SD, MAE), the onset bias measured on synthetic FDs
only (script 11 injections for B1 / B2, held-out windows for M1 / LR / M2) and the errors after removing it; per pair
the mean of |e_a| − |e_b| on the events both find, bootstrap interval, sign test. `gold_set.event_lags`,
`evaluation.error_summary` / `paired_onset_comparison` / `synthetic_onset_errors` / `load_heldout` (script 21 uses it
too, output unchanged). `scripts/16_train_m1.py --eval-saved`: scores, metrics and importance of the versioned
`models/m1_v4/` without training. `tests/test_onset_paired.py` (4 tests); `pytest -q` 167 passed. NOTES §8, PLAN,
README.
**Results:** with `--eval-saved` M1 reproduces the report (onset MAE 7.31 h, Impact 16/77, synthetic 0.19 / 0.39 /
0.71, held-out AP 0.844–0.916); retrained on this machine it gave 7.06 h and 18/77. Onset errors (h, bias / SD / MAE):
B1 +10.2 / 4.7 / 10.2, B2 −10.1 / 7.2 / 10.6, LR −0.1 / 15.1 / 10.2, M1 −6.1 / 6.2 / 7.3, M2 −11.5 / 7.9 / 11.5. B1 vs
M1 on the 8 common events: M1 closer by 3.0 h [−1.5, +7.5], p = 0.73 (not significant). Synthetic bias B1 +11.0 h (gold
+10.2): corrected, B1 MAE 3.6 h, M1 5.8 h; the correction does not carry over for B2 and M2 (~10 h earlier on the real
FDs than on the injected ones). Numbers in NOTES §8.
**Problems / doubts:** the report says M1 dates the onset better (abstract, Results, Discussion): to agree in the team
how to rewrite it. The LR models are not versioned, so LR differs slightly between machines (onset MAE 10.2 h here,
9.9 h in the report).
**Next:** report sentences after the team's decision; merge the branch.
**AI usage:** Claude:  tests, runs, NOTES text.

## 2026-12-10 — Gaia — new quiz answers, last-send fix, gold set and rerun (branch `main`)
**Done:** `scripts/07_fetch_quiz_answers.py` → new answers of Miho Janvier (07/12), Marco Pinto (08/12) and revised
ones of Beatriz and Olivier (08/12). Bug: `quiz_answers.latest_submissions` kept every row of the last
`submission_id`, but the page re-sends under the same id, so the old and new marks were counted together (Beatriz,
Miho, Olivier's three sends of 27/11), and Olivier's send of 08/12 under the name "Olivier test 2" was a sixth
annotator. Fix: the last send (`received_utc`) of each annotator, `label_quiz.annotator_aliases` in the config,
two tests in `tests/test_quiz_answers.py`. Rerun with `Claude outputs/rerun_after_quiz.bat` (02, 12, 11, 14, 10, 15,
16, 16 logreg) and `rerun_resume.bat` (23 `--eval-saved`, 24, 20 M1 / LR / M2, 05 on every catalogue, 19, 21, 22,
25, 27, 28, 28 M1, 30), sha256 snapshots before / after (`scripts/hash_outputs.py`), `pytest -q` 157 passed.
New option `scripts/23_train_m2.py --eval-saved`: held-out scores and metrics of the saved M2 models without
training (the scores are not versioned, the models are; scripts 21 and 24 need them).
**Results:** gold set 5 tutors, 25 events (2 certain / 9 probable / 14 uncertain; 03/12: 26, 4 / 8 / 14).
Training set, features and models equal in substance to 03/12 (dataset files differ by a few bytes after the code
clean-up of 05–08/12; B2 catalogues too): M1 held-out AP 0.844 / 0.826 / 0.916 / 0.862 / 0.865 (mean 0.863), LR
0.771 / 0.810 / 0.814 / 0.796 / 0.732, M2 (saved models) 0.830 / 0.840 / 0.926 / 0.887 / 0.854. At 18 candidates
(B1: 17), `summary_comparison.csv`:

| | gold certain | certain + probable | precision strict | onset MAE | NASA Impact | synthetic 2–3 / 3–5 / 5–8 % |
|---|---|---|---|---|---|---|
| B1 | 2/2 | 10/11 | 0.59 | 10.3 h | 22/77 | 0.07 / 0.27 / 0.67 |
| B2 | 1/2 | 8/11 | 0.44 | 10.6 h | 17/77 | 0.10 / 0.32 / 0.76 |
| LR | 2/2 | 8/11 | 0.44 | 9.9 h | 16/77 | 0.28 / 0.43 / 0.78 |
| M1 | 2/2 | 8/11 | 0.44 | 7.3 h | 16/77 | 0.19 / 0.39 / 0.71 |
| M2 | 2/2 | 7/11 | 0.39 | 11.5 h | 15/77 | 0.21 / 0.44 / 0.76 |

NASA chance 6–7 %. Same ranking as on 03/12 (B1 best on the gold set, M1 best onset), intervals overlap.
Solar-MACH selection unchanged (the same 25 Impact groups without an FD within ±24 h).
**Problems / doubts:** the dataset builder still leaves out only the SEP episodes near the config reference FDs,
not near the quiz events (open item "gold events as ignore labels" of phase 3). The report text has the 03/12
numbers. Row 29/12/2024 of `results/solar_mach/fd_without_nasa_prediction.csv` matches no group of the current
catalogues (M1 24/12, B1 25/12 and 31/12).
**Next:** done the same day: both branches merged (PR #15, #16; EDAC notebooks with the new gold set, Solar-MACH
table 2 with 3 rows); report numbers updated from `summary_comparison.csv`, `agreement.csv`,
`injector_realism_summary.csv`, `nasa_lags_tol24h_stats.csv` (compiled: still 4 pages). Main change in the text: the
onset advantage of M1 shrinks (7.3 h vs 10.3 h for B1, was 4.8 vs 13.6 h). Open: rerun `m1_v4_noSEP` (the
SEP-ablation sentence keeps the 03/12 numbers), the other `\todo` of the report.
**AI usage:** Claude: found the duplicate sends, wrote the fix, the tests, `--eval-saved` and the two run files,
checked the outputs (hash comparison, Solar-MACH selection), wrote NOTES / PLAN / LOGBOOK.

## 2026-12-10 — Gaia — data of the aligned spacecraft: STEREO-A and MEX (branch `gaia/other-instruments`)
**Done:**
- Tutors' reply to the Solar-MACH email (08/12): Mars Express summary plot of December 2024, link to the STEREO beacon
  plots, BepiColombo data later. Material in `Project2/Other instruments/`; the MEX plot copied to `data/raw/mex/`.
- `src/radem_fd/insitu.py`: expected arrival of a CME at another spacecraft (each CME keeps its mean speed from the Sun
  to JUICE, transit time ∝ distance), radial transit window for FDs without a launch time, readers of the STEREO-A
  data (merged IMPACT/PLASTIC level 2 at 1 min; PLASTIC level 2 hourly + IMPACT beacon field where the merged file
  stops, i.e. after 30/04/2026), hourly means. `plotting.plot_insitu_check` (field, speed, density, temperature of the
  other spacecraft above the RADEM SEP and gcr panels of JUICE). `tests/test_insitu.py` (6 tests).
- `scripts/31_other_instruments.py` + config `other_instruments`: every spacecraft within 10° of JUICE in the two
  Solar-MACH tables + STEREO-A within 30° → 11 rows; STEREO-A data downloaded from the STEREO Science Center (public)
  into `data/raw/stereo_a/` (199 MB; first run 2 min 50 s, then ~1 min); one figure per STEREO-A row
  (`results/figures/other_instruments/`); table `results/solar_mach/aligned_spacecraft_check.csv` (signature read by
  eye, written in the config with a one-line note); README of `results/solar_mach/` (method, columns, results).
- NOTES §6.4 "Aligned spacecraft", PLAN Solar-MACH item, README (module, script 31), `data/README.md` (sources),
  report Future-work sentence (same length).
**Results:** STEREO-A: 04/01/2025 (−17°) CME **yes** (shock 03/01 21 h, then 1.5 d of cold, slowing plasma; JUICE FD
40–49 h after the prediction, after a large SEP); 24/05/2026 (+10°) and 06/06/2026 (+18°) **no** (fast-stream tail,
hot wind); 10/12/2024 (+8°) **unclear** (small compression, |B| 9 → 13 nT). FD of 29/12/2024 (no prediction within
±24 h): nothing in its window, but a shock at STEREO-A on 31/12 23 h fits the CME of the nearest NASA prediction
(Glancing Blow at JUICE 31/12 04 h) and B1 has an onset at JUICE on 31/12 06 h. MEX (10/12/2024, +0.1°): counts only,
nothing distinctive in the expected window (11–14/12); background ×10 on 18–20/12 together with an SEP at JUICE
(16–19/12). Too few dates for a general conclusion; STEREO-A is 8–18° away and can see another part of a CME.
**Problems / doubts:**
- The FD of 29/12/2024 15:00 in `fd_without_nasa_prediction.csv` (B1 + M1, median onset) does not match an onset of
  the current local catalogues (B1 25/12 20 h and 31/12 06 h; M1 `m1_v4_far1` 24/12 00 h): made with another catalogue
  version? Check with Claudia before quoting it.
- 06/06/2026: at JUICE gcr goes from +5 % to ~0 % (6 h means) in the 30 h after the prediction, not detected by
  B1 / B2 / M1; it starts from a raised level, so not claimed as an FD.
- Signatures are by eye (two criteria in the README), not a detector; the arrival windows assume a constant speed.
*Update after the merge of `main` (catalogues and gold set of 10/12):* the 25 Impact groups of table 1 are unchanged;
table 2 has 3 rows: the FD of 29/12/2024 is gone (the nearest B1 onset, 31/12 06 h, is 2 h from a Glancing Blow
prediction), 05/02/2025 moves to 18:45 (median of B2 05/02 07:30 and M1 06/02 06:00), probable, Psyche +1.2°
(positions from JPL Horizons with sunpy, the 07:30 values of 06/12 reproduced to 0.1°). Its STEREO-A row and figure
are removed; script 31 rerun. Caveat added to 04/01/2025: STEREO-A sees the CME ~2 d before the FD at JUICE although
JUICE is closer to the Sun, so not necessarily the same CME.
**Decision 10/12 (later):** for Mars use MAVEN (field + plasma, same position as MEX), keep the MEX plot as a visual
comparison only; data source and caveats (upstream intervals only) in NOTES §6.4, task in PLAN (Solar-MACH item).
**Next:** send the reply email to the tutors (draft in `Claude outputs/`, not versioned); when the BepiColombo data
arrive: a reader in `insitu.py` and a row of config `other_instruments.data_used` → rerun script 31.
**AI usage:** Claude: found the STEREO-A data products, wrote `insitu.py`, `plot_insitu_check`, script 31, the tests,
the README / NOTES / PLAN / LOGBOOK text and the email draft; first by-eye reading of the figures (to be checked by
the team).

## 2026-12-08 — Claudia — repository review: code, README, report numbers (branch `claudia/edac-check`)
**Done:** metrics files named by model version (scripts 16, 17, 23); `features.num_col`/`flag_col` shared with `m2.py`; wrappers in scripts 11 and 26 removed; `detection`, `preprocessing`, `plotting`, scripts 00 and 25 split into functions < 80 lines; docstring on every function; stale TODOs replaced; `scripts/01_preprocess.py`, `notebooks/01_eda.ipynb`, unused report figures and a stray draft PDF removed; figures of scripts 03, 09, 09b, 11 and 25 in `results/figures`; models `m1_v4` and `m2_v1` versioned; README rewritten; `scripts/hash_outputs.py` added; M1 training vs held-out AP and hyper-parameter rows in `report/main.tex`.
**Results:** rerun of the whole pipeline: 349 of 353 files identical (sha256); the 4 others come from inputs newer than the old outputs (checked against the backup and by running the old and the new code on the same inputs), and `candidates_B2_gcr_low.csv` is identical. 155 tests pass. M1 AP 0.97 on training vs 0.83–0.92 held-out; held-out AP flat across the five boosting configurations (≤ 0.005).
**Problems / doubts:** LR: C was not searched (training AP = held-out AP); B0 row of Table I and the final catalogue sentence are still open in the report.
**Next:** open the PR to `main`; fill the remaining `\todo` of the report (B0 row, tutors' full names, AI-usage lines, canvas).
**AI usage:** Claude: wrote the code clean-up (helpers, function splits, docstrings), the hash-equivalence script, the README and the M1 over/underfitting text; checked the outputs against the backup and compiled the report.

## 2026-12-10 — Gaia — EDAC counters event by event (branch `gaia/edac-events`)
**Done:** branch from `claudia/edac-check` (not yet in `main`). Reran `notebooks/03_edac_quicklook_cb.ipynb` on our local
data (worktree config: inputs read from the main working copy). New `notebooks/03b_edac_events.ipynb`: one figure per
window (RADEM gcr vs pre-onset level, ch1 / hi2, EDAC hourly and cumulative counts with the background slope) for the
certain / probable gold FDs and December 2024, table of hours with counts before / after the onset; figures in
`results/figures/edac/events/`. NOTES §3, PLAN EDAC item, report sentence (Discussion), README / data README.
**Results:** Claudia's numbers reproduced exactly (99.69 % zero hours, 62 counts in 555 d = 0.112 / day, 12 gaps / 9 in
scope, 87 % / 47 % minimum drop, p 0.014 → 0.38 from 2025). Event by event no signature: the counts are isolated bursts;
0–2 hours with counts of CST10721 per 5-day half window (0.33 expected), the strongest SEPs (ch1 ×400–×1600) give 0–1.
Only 16–31/12/2024: 5 hours vs 1.0 expected (p 0.004, not significant after the Bonferroni correction, window chosen a
posteriori), during weak SEPs. Outcome unchanged: no-go.
*Update after the merge of `main` (gold set of 10/12, 11 certain / probable FDs instead of 12):* notebooks 03 and 03b
rerun: N = 4.9 counts expected over 4 d, minimum visible drop 86 % (3 counters 48 %), depths 1–18 %; event by event
0–2 hours with counts of CST10721 per half window, 72 tests (12 windows); SEP tests unchanged (they do not use the
gold set). Report sentence and NOTES updated.
**Problems / doubts:** the Dec 2024 excess has no explanation (counter more active then? weak SEPs?); question for Adel
at most, not worth more time.
**Next:** send the thank-you email to Adel and Olivier (draft ready, not sent); merge `claudia/edac-check` + this branch.
**AI usage:** Claude: reran notebook 03, wrote notebook 03b and its figures, checked the counts, updated NOTES / PLAN /
LOGBOOK / report sentence, drafted the email.

## 2026-12-08 — Claudia — JUICE EDAC counters: timeboxed check, no-go (branch `claudia/edac-check`)
**Done:** read the SWEET paper (Viet et al. 2024); `notebooks/03_edac_quicklook_cb.ipynb` (power, SEP coincidence with a
shifted-times null, counts after the gold onsets, figures `results/figures/edac/`); `paths.edac_csv` in `config/local.yaml`;
NOTES §3 "JUICE EDAC counters", `data/README.md` (source of the file), PLAN EDAC item, EDAC sentence in `report/main.tex`
(Discussion).
**Results:** CST10721 0.112 counts/day outside spikes and gap sums (MEX: 1.375); 12 gold FDs × 4 d → 5.4 counts, minimum
visible drop 87 % (3 counters: 47 %) vs depths 3–18 % → no FD signature; SWEET FD rule inapplicable (94 % of days at 0).
SEP: 16 tests, smallest p 0.014 (driven by Dec 2024; 0.38 from 2025), strongest SEPs give ≤ 1 count. Largest values in
the file are sums over gaps (12 gaps, not 2). Outcome: no-go, no module, no test.
**Problems / doubts:** none for the project; open question for Adel: which memory each counter protects (shielding).
**Next:** thank-you email to Adel and Olivier; check the report still fits 4 pages with the EDAC sentence.
**AI usage:** Claude: read the SWEET paper, wrote the EDAC notebook and figures, ran the power and SEP checks, drafted the
report sentence, NOTES / README / LOGBOOK text and the email, updated PLAN.

## 2026-12-08 — Claudia — report draft v0, report figures, EDAC data, repository review (branch `claudia/report-draft`)
**Done:**
- `report/main.tex`: first full draft (abstract, introduction, data and preprocessing, labels and methods, results,
  discussion; ethics section, Situation 1; appendices: hyper-parameters with search ranges, NASA tolerance, AI usage).
  Project 1 feedback applied: every channel-selection rule written, search ranges of every tuned parameter (no
  optimum at a grid edge), train vs validation section, short captions without footnotes. Open points are red
  `\todo{}` in the PDF. `references.bib` completed (Cane 2000, Riley et al. 2018, Hajdas et al. 2025, DONKI,
  scikit-learn, PyTorch, Barocas et al., Digital Ethics Canvas, Viet et al. 2024); `IEEEtran.cls/.bst` of the course
  template copied into `report/` so that the report compiles locally.
- `scripts/30_report_figures.py` + config `report`: three figures redrawn at printed size from existing outputs only
  (`fig_overview`: whole scope + FD of 23/10/2025 in detail; `fig_detectors`: synthetic recall by depth, gold
  recall / precision, NASA Impact vs chance; `fig_epoch`: superposed epoch with / without a detected FD). Needs
  `scripts/25_superposed_epoch.py --no-figure` run first (curves table). README: script 30 and LaTeX build.
- PLAN: EDAC data and SWEET method from the tutors (07–08/12) as a timeboxed extra item; open points of the
  repository review; report tasks and proposed split of the review.
**Results:** draft body fits 4 pages. Numbers from `summary_comparison.csv` (tutors-only gold set, 03/12), same
number of real candidates (17 B1, 18 others): gold certain + probable B1 11/12, B2 9/12, LR 9/12, M1 8/12, M2 7/12
(intervals overlap); onset MAE M1 4.8 h vs 10.6–13.6 h; NASA Impact 15–22/77 confirmed vs 6–7 % by chance.
EDAC first look: CST10721 is 0 in 99.7 % of the hours in scope (41 hours with counts, median daily sum 0) → an FD of
5–10 % cannot be resolved; the SWEET FD rule (≥ 3 days at 0) does not apply.
Repository review of `main` (after the clean-up of 05/12): `m1_cv_metrics.csv`, `m1_importance.csv`,
`m2_cv_metrics.csv` are overwritten by every model run (now the logistic one, so train vs held-out AP of `m1_v4`
is lost); README out of date; `_num` / `_flag` copied in `features.py` and `m2.py`; 6 functions > 80 lines; 3 stale
TODOs; legacy CSV script (full list in PLAN, phase 3).
**Problems / doubts:** B0 is not in the summary table (catalogue at −2 % never run through 19 / 05 / 21);
synthetic recall of B0–B2 (script 11 injections) and of M1 / M2 (held-out windows) come from different sets;
channel rule (c) of the report to check with Gaia (NOTES §2.4).
**Next:** version the metrics files of scripts 16 / 23 and rerun 16 for `m1_v4`; B0 row of Table I; script 17 on
`m1_v4`; everyone reviews the draft before the call of Fri 11 Dec; EDAC quick-look (≤ 2 h).
**AI usage:** Claude: drafted the report text, bibliography and script 30, reviewed the repository, first look at the
EDAC file, updated PLAN / README / LOGBOOK.

## 2026-12-06 — Claudia — Solar-MACH check of the NASA Impact predictions without an FD (PLAN phase 3)
**Done:**
- Selection: NASA Impact groups (48 h groups, ±24 h, as in `scripts/05_nasa_comparison.py`) with no FD
  for any of B1 `gcr`, B2 `gcr`, M1 `m1_v4_far1` → 25 of 44; groups without usable data excluded. Split:
  no FD within 72 h (19) / FD 40–70 h from the prediction (6). Opposite case: reliable FDs (≥ 2 detectors,
  or gold set tutors only certain / probable) with no NASA prediction of any type within ±24 h → 4.
- Positions: JPL Horizons (the source of Solar-MACH), Stonyhurst longitude / latitude of JUICE and of the
  spacecraft available in Solar-MACH (Earth/L1, STEREO-A, Solar Orbiter, Parker Solar Probe, BepiColombo,
  Mars, Europa Clipper, Psyche), at the predicted arrival (median of the group) or at the FD onset.
  Checked against the Solar-MACH tables on 10/12/2024 and 17/05/2025: identical to 0.1°.
- Criterion: |Δlon| ≤ 10° aligned, 10–30° weak, Δlat shown when > 5°. Longitude only: the CME propagates
  radially; the Parker-spiral connection of Solar-MACH matters for particles, not for the CME.
- Output: `results/solar_mach/` (`impact_predictions_without_fd.csv`, `fd_without_nasa_prediction.csv`,
  `README.md` with every column explained, Solar-MACH link per row); `.gitignore` exception for its CSVs.
  Email draft for the tutors (only alignments, no data suggestions: the tutors choose the data).
**Results:** spacecraft within 10° of JUICE for 4 of the 25: 10/12/2024 Mars +0.1°, BepiColombo +0.8°,
STEREO-A +8.0°; 31/03/2025 Solar Orbiter −8.0° (Δlat −10.6°); 17/05/2025 Parker Solar Probe +8.3°;
24/05/2026 STEREO-A +10.0°. 9 more only within 10–30°, 12 none. Earth/L1 is never within 20° of JUICE on
these dates. Opposite case: the 4 FDs all have a NASA prediction 25–40 h away (3 Glancing Blows); best
aligned 03/07/2026, Parker Solar Probe +4.9°.
**Problems / doubts:**
- The tables are not made by a script of the repository: Horizons is not reachable from our shell, so the
  positions were queried from the browser and the tables built in the Claude session. To regenerate them
  from the repository: a script with `solarmach` or `astroquery` (needs internet).
- 24/05/2026: our NASA list gives an Impact at 11:19, the only DONKI simulation of this CME
  (WSA-ENLIL/46282/1) a Minor Impact at 15:00. Not in the email (we stick to the tutors' data): ask at the
  call of 11 Dec.
- Hera left out (not in Solar-MACH, no field / plasma / particle instruments); Juno not checked (5 AU).
**Next:** send the email (Mon 7 Dec); then wait for the tutors' choice of spacecraft data; if nothing
arrives before 17 Dec → future work in the report. Optional: script to regenerate the tables.
**AI usage:** Claude: selection of the mismatches from our tables, positions from JPL Horizons, alignment
tables, README and email draft; values checked against Solar-MACH.

## 2026-12-06 — Gaia — detail figures of every M1 FD matched with NASA
**Done:** `scripts/28_fd_details.py --catalogue M1` (script 28 rewritten in short functions: events from the gold set
or from a catalogue), `plot_fd_detail(onset_label=…)` with the gold-set onset as extra line, `fd_profile` flag
`measurable` (data gap around the onset), NASA reference prediction chosen within ±24 h. Output
`results/figures/fd_details_M1/` (18 figures: `in_gold_set/` 13, `not_in_gold_set/` 5; gold level in the titles), `results/tables/fd_details_M1.csv`; default run (4 chosen events)
unchanged (depth, lags, main phase checked equal). README, NOTES §6.4.
**Results:** 18 of the 26 `m1_v4_far1` onsets have a NASA prediction within ±24 h (21 groups); 13 are gold-set events
(4 certain, 5 probable, 4 uncertain), 5 are not (16/12/2024 −3 %, 24/12/2024 −8.5 %, 08/10/2025 −0.5 %, 02/11/2025
not measurable: data gap, 06/04/2026 −4.5 %).
**Next:** look at the 5 M1 FDs not in the gold set (false alarms or events missed by the quiz?).
**AI usage:** Claude: generalised script 28, added the data-gap check, ran it, updated README / NOTES / LOGBOOK.

## 2026-12-05 — Gaia — docstrings, script 23 split, default of script 27 (branch `gaia/code-cleanup`)
**Done:** second part of the checklist (open points of the entry below).
- Docstrings with Args/Returns on every public function of `src/radem_fd/` (167 rewritten from the prose style,
  same content) and a docstring on every helper of the scripts. Stale comment fixed in `detection.py` (phase 2
  of B2 "not implemented yet": it is `poisson_fd_fit`).
- `scripts/23_train_m2.py`: `main` (124 lines) split per step (`train_fold`, `held_out_scores`, `score_real`, ...).
- `scripts/27_nasa_lag_distribution.py`: default `--names` = B1_gcr B2_gcr M1_m1_v4_far1 (the catalogues of
  config `evaluation.fd_details`), so it runs without arguments again.
- `scripts/26_b2_noise_model.py`: its copy of `robust_std` now calls `preprocessing.robust_std`.
**Results:** docstring-only changes checked by comparing the code with the docstrings removed (syntax trees
identical for every module). Script 23 run with `main` and with the branch (all folds, 1 epoch, real series, then
`--score-only`): models, scores, null scores and metrics byte-identical. Scripts 26 and 27 (default names vs
explicit names on `main`) byte-identical; tests 150 passed / 1 skipped.
**Next:** review the diff (`git diff main`), commit and merge.
**AI usage:** Claude: docstrings, split of script 23, equivalence checks.

## 2026-12-05 — Gaia — code clean-up from the Project 1 feedback (branch `gaia/code-cleanup`)
**Done:** repository review, code part of the PLAN checklist (Project 1 feedback). Behaviour unchanged: structure,
algorithms and outputs are the same.
- One copy of each shared helper: new `src/radem_fd/utils.py` (`load_script`: a script loaded as a module, was copied
  in scripts 09, 09b, 11, 13, 14; `save_figure`: PNG + PDF, was copied in 03, 09b, 11, 25, 27);
  `synthetic.quiet_gcr_sigma` (sigma of gcr_z on quiet hours, 6 scripts), `synthetic.combined_depth` (gcr depth of
  an injected FD, scripts 09, 11 and `dataset`), `synthetic.load_sep_episodes` (cached SEP episodes, 09 and 10),
  `dataset.drop_curve` (09 and `observed_depth`), `features.load_anchors` (16, 17), `models.roc_auc` (22, 24),
  `psa_download.day_ranges` (00), `preprocessing.robust_std` (03), `evaluation._seconds` (`epoch`); inside modules:
  `preprocessing._add_rate_columns`, `_masked_by_segment`, `tutors._prediction_columns`.
- Long functions split per step: script 03 `main` (356 lines -> one function per criterion and per figure), 05, 09b
  (`summary` + examples), 12, 13, 16, 21, 27; `dataset.build`, `detection.poisson_fd_fit` (`_profile_scan`,
  `_wilks_interval`), `plotting.plot_fd_detail`.
- Docstrings with Args/Returns on the new and split functions and on the public functions that had none
  (`load_config`, `event_metrics`, `feature_names`, `sample_params`, `average_precision`, `m2.build`, ...); comments
  on the why where the code was moved; dead code removed (unused `daily_x` in 03, unused imports).
**Results:** tests 150 passed / 1 skipped (M2, no PyTorch) before and after. Scripts 03, 05 (B1, B2, M1), 09
(summary, V5, REAL), 10, 11, 12, 13, 14, 16, 21, 22, 25, 27, 28 run on copies of the repo with the code of `main` and of
the branch (same data, NASA list rebuilt from the tables of script 05, small `--n` where the run is long): 338
output files (CSV, Parquet, PNG, models) byte-identical.
**Problems / doubts:** changed but not run here: 24 (no PyTorch), 00 (rewrites `data/interim`) and 17 (~20 min).
Their only changes are shared helpers that the scripts run above also use (`models.roc_auc` also checked against the
two old copies on random data). Still
to do for the checklist: Args/Returns in the older docstrings (most functions of `src/` have prose docstrings),
`scripts/23_train_m2.py` `main` (124 lines) to split once it can be tested. Default `--names` of script 27 still
lists `M1_m1_v2_far1`, which no longer exists: pass `--names` explicitly.
**Next:** review the diff (`git diff main`), run 23 with PyTorch, then commit and merge.
**AI usage:** Claude: refactoring (helpers, function splits, docstrings) and the equivalence check of the outputs
before / after.

## 2026-12-04 — Claudia — plan update after the call with the tutors
**Done:** noted the feedback of the call and the tutor's email (NMDB, Solar Mach); updated PLAN (next call Fri 11 Dec 17:00 after the freeze, lag histogram, detailed FDs, Solar Mach check, error-rate idea, repository review); read the Project 1 feedback and extracted a checklist for the final review.
**Results:** Project 1 corrections: compressed sentences, incomplete preprocessing description (only 1 of 4 selection rules), missing search ranges and train/val scores, `_plain` duplicated in 3 files, long functions, uneven docstrings. Goal: bring everything to the call of Fri 11 Dec; tutors contacted by email during the week.
**Problems / doubts:** is an EDAC-like counter in the PSA data? Does the Solar Mach check give usable alignments? Will the data of other spacecraft arrive before 17 Dec?
**Next:** lag histogram + table of good matches (email to the tutors Mon–Tue); plots of 2–3 FDs; Solar Mach by hand on a few dates; ask the tutors about the error-rate data.
**AI usage:** Claude: drafted the PLAN/LOGBOOK update and summarised the Project 1 feedback into a checklist.

## 2026-12-04 — Gaia — package for the tutors, clean-up of the tables
**Done:** `scripts/29_tutor_package.py` → `results/for_tutors/` (not versioned, in `.gitignore`): 10 figures (median
NASA lags, M1 lag histograms all / Impact / Minor + Glancing, gold-set Impact lags, M1 Impact misses, 4 FD details),
`detectors_summary.csv` (B1, B2, M1 + gold set as NASA reference: candidates, gold recall / precision / onset error,
Impact groups matched vs chance, median NASA lag with interval, synthetic recall), `nasa_impact_matches.csv` (Impact
groups matched by a detector or the gold set, onsets and lags), README with the captions. Script 27: gold columns of
the good-matches table renamed `Gold_*` and no longer counted in `n_detectors`. Tables of the superseded models
(`m1_v1`, `m1_v2`: 55 files) moved to `results/tables/_to_delete/`; script 21 rerun (summary table without them).
FD captions rewritten for the tutors (`results/figures/fd_details/captions.md`, copied in the package README): why the
four events were chosen (marked by all three annotators + NASA Impact within a day; four different situations) and a
less technical description of each.
Package reorganised in subfolders: `figures/summary/`, `figures/B1|B2|M1/` (same four figures per detector: lags
all / Impact / Minor + Glancing, Impact misses), `figures/fd_details/` (18 figures); old flat copies moved to
`results/figures/_to_delete/for_tutors_flat/`.
**Next:** write the email (all 4 FDs). Figure notes of script 27 now say "groups"; README of the package explains
329 predictions → 117 groups → 113 usable (44 Impact) vs the per-prediction counts (Impact 77 = 79 − 2 undeterminable).
**AI usage:** Claude: wrote script 29, fixed script 27, moved the obsolete tables, updated README / PLAN / LOGBOOK.

## 2026-12-04 — Gaia — relevant FDs in detail for the tutors (PLAN phase 3)
**Done:** `evaluation.fd_profile` (depth below the pre-event level, main phase, half recovery, SEP peaks),
`plotting.plot_fd_detail` (SEP channels; gcr vs baseline with 6 h and 24 h means; onsets of annotators, B1, B2, M1;
NASA forecasts of the matched group), `scripts/28_fd_details.py`, config `evaluation.fd_details`. Candidates = gold
events certain / probable with a NASA Impact forecast within ±24 h; figures `results/figures/fd_details/`, table
`results/tables/fd_details.csv`. README, NOTES §6.4, PLAN.
**Results:** chosen 05/01/2025 (SEP ×1600 before, −8.0 %, sharp main phase 24 h, half recovery 17 h, NASA +8 h),
23/10/2025 (SEP ×580 before, −13.9 %, main phase 28 h, partial recovery then plateau, NASA +10 h), 27/04/2026 (no SEP,
−9.1 %, main phase 27 h, slow recovery, 8 forecasts, NASA +3 h) and 25/02/2025 (deepest, −17.4 %, onset in the
SEP peak, recovery hidden by the SEP of 28/02, NASA +16 h).
- Check against Cane 2000 and Hajdas et al. 2025: captions written in `results/figures/fd_details/captions.md`;
  fixes: ch1 label ~6–9 → ~4–10 MeV (PSD bin 1 with the cruise matrix, Tables 3 and 11; also in `plot_psa_event`),
  GCR panel now x_rel vs the 14-day baseline with the pre-event level drawn (was shifted with a wrong label),
  `recovery_masked_frac` added (25/02: 59 % of the recovery masked by the SEP of 28/02 → half recovery not usable).
**Problems / doubts:** 05/01: the event sits on the recovery of the December decrease (rate rises above the baseline
afterwards), own recovery not separable; 23/10: possible residual SEP in gcr on 25/10; no solar-wind data at JUICE to
confirm shock / ejecta readings (written as "consistent with" in the captions).
**Next:** the email (the 4 FD figures + captions, lag figures of script 27).
**AI usage:** Claude: wrote `fd_profile`, `plot_fd_detail` and script 28, chose the events with Gaia's criteria
(SEP before, large depth, NASA match), drafted the descriptions.

## 2026-12-04 — Gaia — good matches and lag histograms vs NASA (PLAN phase 3)
**Done:**
- Full rerun of the pipeline on main (02 → 12 → 10 → 15 → 16 → 20 → 05 → 07 → 18 → 19 → 11 → 21 → 25 → 27): B1 `gcr` at
  −3.5 % (17 candidates), B2 `gcr` (18), `m1_v4` catalogues.
- `evaluation.group_lags` (one lag per group of predictions, reuses `candidates_near`; group statuses checked equal to
  script 05), `evaluation.median_ci` (bootstrap) and `sign_test_p`, `plotting.plot_lag_histogram` / `plot_miss_histogram`
  / `plot_median_lags`, `scripts/27_nasa_lag_distribution.py` (reads only the catalogues and the output of script 05;
  chance from the shifted prediction lists, as script 05; gold set added as reference catalogue), tests in
  `tests/test_evaluation.py`. Script 21: median lag of the matched Impact groups with its interval
  (`nasa_impact_lag_median_h`, `_lo`, `_hi`, `nasa_impact_groups_matched`). README, NOTES §6.4, PLAN.
- All figures in `results/figures/nasa_lags/`: per catalogue `lags_<name>_{all,Impact,MinorImpact_GlancingBlow}.png`
  (same y scale), `misses_<name>_Impact.png`, and `median_lag_Impact.png`; tables `nasa_good_matches_Impact_tol24h.csv`,
  `nasa_lags_tol24h_stats.csv`. Older versions of the figures in `results/{figures,tables}/_to_delete/`.
**Results:** (±24 h, groups; lag = FD onset − predicted arrival)
- Impact matched (chance), median lag [95 %]: B1 13 / 43 (3.6) +2.0 h [−4, +12]; B2 9 / 44 (4.2) +4.0 h [−15, +13];
  M1 `m1_v4_far1` 14 / 44 (6.2) +1.9 h [−8, +8]; gold set 13 / 43 (5.8) +3.2 h [−11, +10]; MAE 8–10 h (chance 12 h).
- **NASA early or late?** No detectable systematic error: medians +2…+4 h, all intervals contain 0, sign tests p ≥ 0.18,
  same with the gold onsets (no detector onset bias). Median preferred to the mean (few lags, chance matches spread
  over the window).
- Minor Impact + Glancing Blow at chance level for every catalogue; Impact misses with an FD within ±48 h: 2–6 per
  detector (chance 1.6–3.2).
**Problems / doubts:** ±24 h truncates the lags (FDs 24–36 h before the predicted arrival stay out, see the tolerance
sensitivity); only 9–14 matched Impact groups per detector. NASA lists contain many identical forecasts (same arrival
for several CMEs): the per-prediction counts of script 05 are inflated by them, the group counts are not.
**Next:** email to the tutors with `median_lag_Impact.png`, `lags_<detector>_Impact.png` and the good-matches table.
**AI usage:** Claude: wrote `group_lags`, `median_ci`, `sign_test_p`, the plotting functions, script 27, the script-21
columns and the tests, ran them, interpreted the results, updated README / NOTES / PLAN / LOGBOOK.

## 2026-12-03 (evening) — Claudia — NASA tolerances, gold sensitivity, M1 without SEP, false-alarm estimate
**Done:**
- Superposed epoch analysis written in parallel with Paolo's (branch `claudia/superposed-epoch`, not merged: same
  scripts/25 name; Paolo's version on main is kept). Kept from that branch: NASA matching at 12 / 24 / 36 / 48 h
  (`evaluation.nasa.tolerances_h`), rerun for B1, B2, `m1_v4`, logistic, M2 and `m1_v4_noSEP`; gold set with everyone
  as a sensitivity check (Paolo's CSV in `answers/manual/`, Claudia took the quiz), `gold.exclude_annotators: [Gaia,
  paolo, Claudia Berra]`. PLAN (M2 no-go, false-alarm estimate open with two proposals) and NOTES §6.3 / §6.4 / §7.4.
**Results:**
- Independent check of Paolo's superposed epoch result: same conclusion (Impact without a candidate within ±24 h
  +0.20 %, p 0.33; 5 of the 7 dipping events have a detected FD 25–63 h away → selection effect of the ±24 h split).
- NASA tolerance: ratio to chance 2.2–3.6 at every tolerance for B1 and `m1_v4`; 24 → 36 h adds 4 Impact groups for
  `m1_v4` (FDs 25–30 h before the predicted arrival), 36 → 48 h mostly chance. ±24 h stays the main tolerance.
- No SEP context (`m1_v4_noSEP`, 18 candidates): Impact groups 12/44 (= `m1_v4`), gold certain + probable 0.75
  (`m1_v4` 0.67) → the SEP features are not needed.
- Gold set with everyone: 31 events (2 / 10 / 19); recall certain + probable and precision unchanged for B1, B2,
  `m1_v4` and the logistic baseline.
**Problems / doubts:** duplicated work on the superposed epoch analysis (push to main without a PR): use branches and
PRs for every task. False-alarm estimate of M1 / M2 still open (mirror test vs null hours, PLAN phase 2).
**Next:** call of 4 Dec; then recall vs depth of B0–M1 on the same synthetic windows, B0 in the real-data table,
script 17 on `m1_v4`, final pipeline and catalogue, report outline.
**AI usage:** Claude: wrote the parallel superposed epoch analysis and its checks, interpreted the results, drafted
the PLAN / NOTES / LOGBOOK updates.

## 2026-12-03 — Paolo — whitened B2 (matched filter with the measured noise covariance)
**Done:**
- `src/radem_fd/noise.py` (autocovariance, Matérn 3/2 fit, principal modes), option `red_modes` / `red_var` of `detection.matched_filter_scan`, `calibration.Detector(whiten=True)` and `combine_whitened` (B2 OR whitened), `scripts/26_b2_noise_model.py`, config `detection.b2_noise`, variants in `scripts/13_b2_variants.py` (`--only whitened --tag whitened`). Tests `tests/test_noise.py` (5) + 1 in `tests/test_calibration.py`. NOTES §7 (B2 row), PLAN, README.
**Results:**
- Noise of gcr on quiet hours: white 1.40 × Poisson + slow variations of 2.0 % with a correlation time ℓ = 54 h (Matérn 3/2). With it the B2 score is calibrated (robust std 0.92 instead of 3.79).
- Same injections, same mirror false-alarm rate (0.5 per month): whitened T > 3.5 gains 27 FDs above 3 % and loses 43 against B2; better at 2–5 % and onset (3 h vs 7 h), worse at 5–8 % (0.63 vs 0.76), on slow main phases and on SEPs (15 % vs 9 %). It misses deep gradual FDs (June 2025: T 2.9 vs 21). B2 OR whitened: +28 / −23, not significant, SEP-only 15 %. → B2 kept.
**Problems / doubts:** the optimal filter for a stationary Gaussian noise is not the best detector here: real FDs are large slow excursions, outliers of the noise model.
**Next:** unified evaluation (same injections for B0–M1, mirror test for every detector); whitened score as an M1 feature to try.
**AI usage:** Claude: noise model, implementation, tests, evaluation, docs.

## 2026-12-03 — Paolo — superposed epoch analysis around the NASA predictions
**Done:**
- `src/radem_fd/epoch.py` (events per group of predictions, matrix x(τ) = rate / level − 1, median / mean curves, W over +12…+48 h, bootstrap, null from shifted prediction lists and uniform times, split by a catalogue), `scripts/25_superposed_epoch.py` (`--strict-sep`), config `evaluation.epoch`, `tests/test_epoch.py` (7 tests, full suite 147 passed). Figure `report/figures/superposed_epoch.{png,pdf}` (and `_strict_sep`), tables `results/tables/superposed_epoch_{summary,curves}.csv`. NOTES §6.4, PLAN, README.
**Results:**
- After the Impact predictions the gcr rate falls on average: W −0.88 % [−1.64, −0.18] at +12…+48 h (chance 5–95 % [−0.21, +0.76], p 0.001), minimum ~−1.2 % at +1.6 d. No decrease after Minor Impact (+0.52 %, p 0.75) or Glancing Blow (+0.20 %, p 0.41).
- Impact with / without an onset within ±72 h: B1 `gcr` 12 / 27 events, W −3.58 % / −0.04 % (p of "without" 0.20); M1 16 / 23, −2.75 % / +0.03 % (p 0.22). The average decrease comes only from the events with a detected FD; the others are compatible with chance (95 % bound ~1 % below the chance median) → mostly (B): most Impact predictions without a detected FD give no FD above ~1–2 % at JUICE. Same with all SEP-flag hours left out.
**Problems / doubts:**
- 5 of the 44 Impact events have too few hours without SEP flags before the arrival (long SEPs) and are left out; 4 of them have a B1 FD.
- The chance band is not centred on 0 (median +0.3 %, rising after t): the rate tends to rise after a random time (recoveries); the comparison is with the band.
**Next:** B2 with the measured noise covariance (prewhitened matched filter), then the unified evaluation.
**AI usage:** Claude: power estimate, tests, figure, docs.

## 2026-12-03 — Claudia — M2 (1D CNN), M2 diagnostics, logistic baseline of M1
**Done:**
- Branch `claudia/m2-cnn`: M2 (`src/radem_fd/m2.py`, `scripts/23_train_m2.py`, config `m2`, `m2_v1`): 10 input channels per
  hour (gcr / ch8 / electrons as log(rate / crop median), ch1 / hi2, valid masks, SEP flags), residual dilated 1D CNN
  (29,505 parameters, receptive field 255 h), same labels, folds and anchor hours as M1, 15 epochs (~45 min on CPU);
  scores in the M1 format, so scripts 20 (`--detector M2`), 05, 19, 21 work unchanged; `--score-only` rescoring.
- `scripts/24_m2_diagnostics.py`: (1) same real hours scored as plain windows vs on the real series, (2) maximum score
  near real (gold) vs depth-matched synthetic FDs, (3) every gold event with both scores and its masked hours.
- Real-series inference fixed: crops every 24 h, each hour averaged only over the crops where it lies 72 h ... 144 h from
  the crop ends (positions of the training onsets); was crops every 7 d with triangular weights.
- Logistic-regression baseline of M1: `scripts/16_train_m1.py --model logreg` (`models.build_logreg`), `m1_v4_logreg`.
- `torch` in requirements.txt. 7 new tests (`tests/test_m2.py`, `tests/test_models.py`). PLAN updated.
**Results:**
- M2 AP held-out 0.83 / 0.84 / 0.93 / 0.89 / 0.85 (mean 0.867; m1_v4 0.863).
- Before the inference fix: gold certain 2/4, certain + probable 6/12, onset MAE 10.5 h, AUC real vs synthetic 0.23
  (looked like a domain shift); window maxima of the same real hours ~0.06 (crops every 7 d) to 0.12 (every day, all
  positions) off the window scores. After: correlation of the two paths 0.988 (M1 0.998), window-maximum difference
  median 0.012 (M1 0.000), AUC real vs synthetic 0.39 (M1 0.51): most of the gap was the inference, not the injector.
- At 18 candidates (gold tutors only; synthetic 2–3 / 3–5 / 5–8 / > 5 %): M2 3/4 certain, 7/12 certain + probable,
  precision 0.39, onset MAE 10.6 h, NASA Impact 15/77, synthetic 0.21 / 0.44 / 0.76 / 0.88; m1_v4 3/4, 8/12, 0.44,
  4.8 h, 16/77, 0.19 / 0.39 / 0.71 / 0.85; logistic 4/4, 9/12, 0.50, 12.1 h, 16/77, 0.28 / 0.42 / 0.78 / 0.91 (AP
  held-out mean 0.785, lower than M1 in every fold, train ≈ held-out). → M2 ≈ M1; the logistic regression finds the
  FDs as well but dates them worse; gradient boosting is the best compromise.
- NASA by prediction type (B1, ±24 h): Impact 22/77 (0.29 vs 0.06 by chance), Minor Impact and Glancing Blow groups
  at chance level → FDs go with the Impact predictions (tutor's comment). Arrival-time errors (MAE ~13 h, SD 15–20 h,
  tutors' reference) explain at most 10–25 % of the Impact predictions without an FD.
**Problems / doubts:** M2 scores saturated near 1 (threshold 0.992): the ranking of the top peaks is fragile. Small
residual gap of M2 between real and synthetic FDs (AUC 0.39, 12 real events). False-alarm estimate of M1 / M2 still open.
**Next:** call of 4 Dec (M2 no-go proposal, logistic baseline, NASA by type); superposed epoch analysis around the NASA
predictions; final pipeline (M1 m1_v4) and catalogue; report outline.
**AI usage:** Claude: explained and wrote M2, its diagnostics and the logistic baseline with tests, found the inference
issue, summarised the results, updated PLAN and LOGBOOK.

## 2026-12-02/03 — Claudia — M1 v3 run, B2 features in M1 (m1_v4), M1 figures, gold set tutors only, injector realism
**Done:**
- Ran the M1 v3 chain locally (01 → 02 → 12 → 10 → 15 → 16 → 20 → 05; quiz 07 → 18; 11 → 19 → 21).
- Branch `claudia/m1-b2-features`: B2 phase 1 per hour (`features.b2_hourly`) on the synthetic windows and on the real
  series, features `b2_score_max`, `b2_depth`, `b2_amp_ch8`, `b2_amp_elec` (read at the hour of the maximum score within
  ±12 h); `m1.only_families` and `--m1-version` / `--only-families` in scripts 16 and 20; features `m1_features_v2`,
  model `m1_v4`, ablations `m1_v4_b2only` (B2 features only) and `m1_v4_noSEP` (no SEP context).
- Figures of the M1 candidates: `plotting.plot_m1_event`, `scripts/04_plot_candidates.py --detector M1 --tag <catalogue>`.
- Gold set tutors only: config `gold.exclude_annotators: [Gaia, paolo]` (`gold_set.exclude_annotators`): team members
  are not blind to the detectors; their answers are kept for a sensitivity check; Claudia does not take the quiz.
- Injector realism check (NOTES §6.3, check 1): `scripts/22_injector_realism.py`, `evaluation.merge_onsets` /
  `depth_matched_sample`.
- 9 new tests. PLAN updated (phase 2 closed except the false-alarm estimate of M1; leftovers moved to phase 3); slides.
**Results:**
- Gold set tutors only: 26 events (4 certain / 8 probable / 14 uncertain), panel kappa 0.04–0.30 (Adel marks 25 FDs,
  Beatriz 5); onsets spread > 24 h: events 2 (05/02/2025), 3 (25/02/2025), 7 (03/06/2025).
- At ~18 candidates (gold certain / probable+ [95 %] / all; strict precision; onset MAE; NASA Impact ±24 h):
  B1 −3.5 % (17) 0.75 / 0.92 [0.75–1.00] / 0.46; 0.65; 13.6 h; 22/77 · B2 T 9.5 0.75 / 0.75 [0.50–1.00] / 0.46; 0.50;
  11.8 h; 17/77 · m1_v4 0.75 / 0.67 [0.42–0.92] / 0.46; 0.44; 4.8 h; 16/77 · B2 features only 0.75 / 0.67 / 0.42; 0.50;
  26.2 h · no SEP context 1.00 / 0.75 / 0.58; 0.50; 8.7 h. All intervals overlap: the gold set cannot separate them.
- Synthetic held-out recall, 2–3 / 3–5 / 5–8 / > 5 %: m1_v4 at 18 candidates 0.19 / 0.39 / 0.71 / 0.85 (m1_v3 0.15 /
  0.34 / 0.70 / 0.84; B2 features only 0.14 / 0.22 / 0.60 / 0.82); B1 / B2 at 0.5 per month (script 11) 0.07 / 0.27 /
  0.67 / 0.87 and 0.10 / 0.32 / 0.76 / 0.89. AP held-out m1_v4 0.83–0.92 (m1_v3 0.82–0.93, B2 only 0.56–0.72, no SEP
  context mean 0.860 vs 0.863). Importance by family (m1_v4): drop 0.275, b2 0.155, coherence 0.134, sep 0.034.
- Injector realism (AUC real vs depth-matched synthetic FDs, 0.5 = indistinguishable): 0.70 [0.60–0.79] with the
  B1 + B2 candidates (25, includes false alarms), 0.63 [0.47–0.77] with the gold certain + probable events (12). Most
  separating features: half-recovery time (real 56 h, synthetic 32 h), GCR slope before the onset (real < 0), SEP size
  (gold FDs: ch1 / hi2 maxima ~2x the synthetic ones).
- Figures for the call (`results/figures/candidates_M1_m1_v4_n18_as_B2_gcr/`): 18 textbook FD, 11 ~3 % drop seen by M1
  and B2 only, 14 FD inside a large SEP (B2 onset 46 h off), 16 probable false alarm (slow variation).
**Problems / doubts:** false-alarm estimate of M1 (null hours far from known events, favourable to M1, vs mirror test,
which M1 saw in training): open, question to the group. B2 features overlap with drop / coherence. Near the end of a
synthetic window the B2 scan sees fewer hours than on the real series (not measured). Olivier's collector row has 84
panels for 28.
**Next:** call of 4 Dec (gold-set consensus on events 2, 3, 7, who annotates, injector realism, CIR-like drops, M2
go / no-go); phase-2 leftovers in PLAN phase 3; NOTES §7.2 paragraph on the B2 features.
**AI usage:** Claude: guided the run of the M1 v3 chain, wrote the B2 features, the ablation options, the M1 figures,
the gold-set exclusion and the injector realism check with tests, summarised the results, updated PLAN and LOGBOOK.

## 2026-12-02 — Claudia — review of B1 / B2 (Paolo) and M1 v2 / gold set (Gaia)
**Done:**
- Review of the calibrated thresholds (mirror test, null data), B2 phase 1 / 2, two detector heads, M1 v2 (mirror windows), gold-set aggregation and metrics.
- PLAN: item "M1 v3" (`synthetic_v4` / `m1_v3`, run order of scripts 01 → 21 and quiz fetch).
**Results:** none (no runs).
**Problems / doubts:** M1 false-alarm estimate still open (mirror test vs null hours); B1 `gcr` gold recall still at −3 %.
**Next:** run the M1 v3 chain and the gold comparison; decide the M1 threshold (mirror test) and the B2 score as an M1 feature for the call of 4 Dec.
**AI usage:** Claude: explained the B0–M1 methods and the gold-set metrics, drew the method diagram, drafted the PLAN item and this entry.

## 2026-12-01 — Gaia — dataset regenerated with the new SEP flags and the B2 ignore labels
**Done:**
- Pipeline rerun for the dataset builder: `scripts/01_preprocess_psa.py` (new SEP flags, `fallback_reference`), `scripts/12_b2_catalogue.py --threshold 6 --out results/tables/candidates_B2_gcr_low.csv`, `scripts/10_build_dataset.py`.
- Fix in `src/radem_fd/synthetic.py` (`fd_profile`, `fd_depth_v2`, `sep_shape`): `RuntimeWarning: overflow encountered in exp` in the dataset builder. `np.where` evaluates both branches, so the recovery / decay exponential was also computed before the onset (large negative times) and overflowed there; its argument is now clipped at 0 (`np.maximum(..., 0)`). Values unchanged (the clipped branch is never selected); full suite 99 passed.
- `scripts/15_m1_features.py` rerun on the new `synthetic_v2`: same ranking as 25/11, slightly better separation (`gcr_drop48` AUC 0.10, was 0.12–0.13); `sep_ch1_max` 0.58 overall / 0.40 vs SEP-only windows (no shortcut); `coh_sig24/48` 0.52–0.54 (exclusion kept).
- Check of the M1 code and hyper-parameters before the training (held-out folds 0 and 2, AP on the held-out anchors): code correct (month folds, ignore anchors out, null hours scored by the held-out model). Held-out AP flat across configs: config `m1.gbm` 0.848 (fold 0) / 0.851 (fold 2); `min_samples_leaf` 500 0.847; 15 leaves × 400 iterations 0.846; no class weight 0.845. AP reaches its plateau at 200–300 iterations and drops after ~400 (800: 0.844, train 0.993) → config unchanged. ~19 s per fold on 2 CPUs.
- Real null hours within 48 h of a B2 T > 6 event (12 % of the null hours far from B1 / reference events) get high M1 scores (median 0.55 vs 0.02 elsewhere; synthetic plain negatives 0.015): they are *ignore* anchors in the builder, so M1 sees them as FD-like dips. Not a real/synthetic shift, but the M1 false-alarm count depends on how these hours are treated (open choice of the false-alarm estimate, NOTES §7.4).
- `scripts/17_m1_hyperparams.py` (config `m1.sweep`): the hyper-parameter check above as a reproducible script for the report: learning curves (AP train / held-out / held-out FDs < 4 %) of 5 configurations on all folds, summary table and figure `results/figures/m1_hyperparams.png`. Tested on fold 0 with a reduced sweep; full run still to do.
- Gold set code (NOTES §6.3 "Aggregation", implemented): `src/radem_fd/gold_set.py`, `scripts/18_gold_set.py` (consensus of the quiz answers: events, levels certain / probable / uncertain, soft label, pairwise agreement), `scripts/19_gold_comparison.py` (catalogues vs gold set: recall per level, precision agreed / minority / none, onset lag, bootstrap CIs); config `gold`; `tests/test_gold_set.py` (5 tests, full suite 122 passed). Checked end to end on a copy of the repo with fake answers built on the real panel codes. Real answers not fetched yet (the collector is not reachable from Claude's sandbox: run `scripts/07_fetch_quiz_answers.py` locally).
- Quiz answers v1.3 fetched (3 annotators: Adel 25 FDs marked in 28 panels, Beatriz 5 in 25, Olivier 12 in 27). Fixes to `gold_set.py` after the first real run: (1) the onset gaps assumed nanosecond timestamps, the local pandas reads microseconds → every mark chained into one event; now unit-safe; (2) a mark whose onset falls before the earliest minimum of the current event joins it (the 26/02/2025 FD was marked with onsets 24, 25 and 27 Feb → 3 events before); (3) blank confidence (Beatriz never set one) = not given, no longer blocks *certain*. 2 tests added (7 in `test_gold_set.py`).
- Gold set: 26 events = 4 certain, 8 probable, 14 uncertain (12 of them marked by Adel only or by one annotator). To discuss together: events 2 (03–07/02/2025, onsets 98 h apart), 3 (26/02/2025, 63 h), 7 (03/06/2025, 38 h). Agreement low: pairwise event F1 0.29–0.44, panel kappa 0.04–0.30 (different thresholds: Adel marks the most, Beatriz the fewest).
- B2 catalogue generated locally (`scripts/12_b2_catalogue.py --threshold 9.5`: 18 candidates, as Paolo's). `scripts/20_m1_catalogue.py`: M1 catalogue from the cross-fitted `null_scores.parquet` of script 16 (every month scored by the fold model that did not use it; 13,992 h), peaks with 48 h NMS, threshold at 0.5 / 1 false alarm per month on the null hours far from known events (0.989 / 0.968: 19 / 30 candidates) or at the same number of candidates as B1 `gcr` (23) and B2 `gcr` (18).
- Gold comparison (script 19, ±48 h; 4 certain, 12 probable+ events): recall probable+ B1 `gcr` 0.92 (11/12, 23 candidates), B2 `gcr` 0.75 (18), M1 0.67 at 18 candidates / 0.75 at 23, B0 0.33; precision strict 0.39–0.50 for B1 / B2 / M1 (6–9 candidates with no mark near them); 95 % intervals ±0.2–0.25, all overlapping → no significant difference with 12 events. Onset MAE vs gold: M1 5.4 h (18 candidates), B1 11.1 h, B2 11.8 h. B2 misses the certain FD of 23/10/2025 (13 %); every detector except B2 misses the certain event of 05/02/2025 (3.2 %, onsets 98 h apart: to discuss). B1 `gcr` is at −3 % (between 0.5 and 1 false alarm per month), laxer than B2 / M1 at 0.5.
- `scripts/21_summary_table.py`: one table with gold, NASA and synthetic recall for every catalogue. M1 synthetic recall (held-out windows, corrected for chance, at the threshold of each real catalogue): at 0.5 false alarms / month (threshold 0.989) 0.09 / 0.22 / 0.52 at 2–3 / 3–5 / 5–8 % depth, 0.74 above 5 %; at 1 / month 0.36 / 0.50 / 0.78, 0.89. Lower than B2 `gcr` at 0.5 / month in NOTES §7.4 (0.25 / 0.48 / 0.75): the real threshold of M1 is very high because the real null hours near B2 T > 6 dips get high scores (they are ignore anchors in training) and count as false alarms. NASA columns still to fill (script 05 for B1 ch8, B2 and the M1 catalogues: `Materiale` is not readable from Claude's sandbox) and B0–B2 synthetic columns (script 11).
- Mirror windows (hard negatives) in the dataset builder: `dataset.TYPES` + "mirror", config `type_frac` 0.50 / 0.20 / 0.15 / 0.15, `mirror_days`, `mirror_clear_h`; dataset `synthetic_v3`, M1 `m1_v2` (v1 kept: dataset `synthetic_v2`, outputs copied to results/tables/m1_v1/ and results/figures/m1_v1/). Reason: M1 v1 permutation importance AP drop 0.55 for the drop family vs ≤ 0.11 for the others, false alarms on real non-FD dips (NOTES §6.3). Tests: mirror counts = `calibration.mirror_table`, type counts from the config (full suite 125 passed). Script 20 writes the score folder in the catalogues (`source`), script 21 uses it (v1 and v2 catalogues side by side).
- M1 v2 (mirror windows, `synthetic_v3`) vs v1, script 21 (Gaia's run): at 0.5 false alarms / month on the real null hours v2 has 22 candidates (v1 19) and synthetic recall (corrected) 0.28 / 0.45 / 0.75 at 2–3 / 3–5 / 5–8 % (v1 0.09 / 0.22 / 0.52; B2 `gcr` at 0.5 / month 0.25 / 0.48 / 0.75); at 1 / month 0.46 / 0.63 / 0.89. Gold probable+ recall at 18 candidates 0.75 (v1 0.67), precision strict 0.50 (v1 0.44) = B2 `gcr`; at 1 / month (33 candidates) certain 4/4, probable+ 0.92 (= B1). Gold onset MAE 8.8 h (v1 5.4 h). Differences of one gold event: not significant. Why: real null scores lower overall (far hours median 0.067 → 0.044, p90 0.76 → 0.57; near B2 T > 6 dips median 0.55 → 0.40) → lower threshold at the same false-alarm rate; but the highest false-alarm peaks are still the same dips (6 of the top 8 far peaks near B2 T > 6, none probable+ in the gold set). Importance: drop family 0.55 → 0.47, coherence 0.11 → 0.19 (asymmetry and SEP unchanged). Held-out synthetic AP 0.876 → 0.848 (harder negatives in the held-out folds, not comparable). NASA columns of v2 to fill (script 05).
- NASA columns of the summary table (Impact predictions confirmed at ±24 h, chance from the shifted list): at 23 candidates B1 `gcr` 25/78 (0.32 vs 0.08), M1 v1 23/77, M1 v2 20/77 (0.26 vs 0.08); at 18 candidates B2 `gcr` 17/77 (0.22 vs 0.07), M1 v2 17/77 (0.22 vs 0.06), M1 v1 20/77; B1 ch8 28/77 (27 candidates). Overall: on the synthetic injections B2 ≈ M1 v2 > B1; on the real series (gold set, NASA) B1 `gcr` is as good or better at the same number of candidates, M1 v2 = B2. Possible reasons to check: small numbers (12 gold events, 77 predictions); injector shapes vs real FDs (B1 does not assume a shape); annotators saw 6 h points and the daily mean, i.e. smoothed decreases as B1 does.
- Decision: only the v1.3 answers of the quiz count (config `gold.versions: ["v1.3"]`).
**Next (open at the end of the session):** (1) commit and push today's changes (Gaia); (2) gold events as ignore labels in the builder (`dataset.exclude_catalogues`, `labels_only: true`) + regenerate + retrain, and make `scripts/10_build_dataset.py --gold` a check only (it rebuilds the dataset today); (3) B2 as M1 features; (4) check of the injector against the real FDs (B1 recall vs depth on the gold set vs V5) — on the real series B1 is as good as B2 / M1 v2, on the synthetic data it is the weakest; (5) discuss gold events 2, 3, 7 and do our own quiz labelling; (6) `scripts/17_m1_hyperparams.py` on the final model; (7) open decisions for the call of 4 Dec: false-alarm estimate for M1 (mirror vs null), CIR-like dips = FD or not.
**AI usage:** Claude: overflow fix, feature-check reading, hyper-parameter check and script 17, gold-set code (scripts 18–19, tests), LOGBOOK / NOTES / PLAN / README.

## 2026-11-30 — Paolo — calibrated thresholds in the config
**Done:**
- Config: new block `detection` with the thresholds at 0.5 false alarms per month (B1 `gcr` −3.5 %, ch8 −4.75 %; B2 `gcr` T 9.5, ch8 4.5); `b0.threshold` −5 % → −2 % (B0-gaps on ch8). `scripts/02_baseline_detection.py` and `scripts/12_b2_catalogue.py` read them by default (`--threshold` still overrides; script 12 uses the calibration table only with `--target-far`); script 02 has `--out`.
- Dataset builder: hosts kept away from B1 `gcr` at −3.5 %; ignore labels also from B1 `gcr` at −2 % (`candidates_B1_gcr_low.csv`, new) and B2 `gcr` at T > 6, both `labels_only` and at ~1.5 false alarms per month in the mirror test. Dataset not regenerated yet.
- Rerun: 02 (`gcr`, ch8, `gcr` −2 %) → 12 (B2 catalogue identical) → 11 → 14 `--recall` → 04 (B1 `gcr`, ch8) → 05 (B1 `gcr`, B1 ch8, B2 `gcr`). Not rerun: 13 (variants of 29–30/11, on the injections of the B1 catalogue at −3 %). NOTES §6.3, §6.4, §7 (B0, B1, B2 rows), §7.4; PLAN; README.
**Results:**
- B1 catalogues: `gcr` 23 → 17 candidates (the 6 dropped are drops of −3.3 to −4 %; the 11 deeper than 5 % kept, onsets 0–7 h later), ch8 27 → 14. NASA at ±24 h: B1 `gcr` Impact 22/79 (0.29 against 0.06, p 0.001), 16 of 17 candidates near a prediction; B1 ch8 23/79; B2 `gcr` 17/79 (unchanged).
- Dataset builder (`dataset.prepare`, 1,200-window build): possible starts 2,952 FD / 2,808 negative (were 2,963 / 1,989), months with negative windows 13 of 20 (were 10), usable host hours per fold 549–596 (473–525); ignore share 24–27 % of the hours of the negative windows, 34 % in the FD windows; `near_real` 21 % of the null hours (26 %).
- Script 11 rerun: same thresholds; the injection hosts depend on the strong FDs of the B1 catalogue, so the 1,200 injections are a new sample. Recall at 0.5 per month, 3–5 % / 5–8 %: B2 `gcr` 0.32 / 0.76 (29/11 sample 0.48 / 0.75), B1 `gcr` 0.27 / 0.67 (0.29 / 0.70), B0 ch8 0.29 / 0.57 (0.20 / 0.53); SEP-only episodes with a detection B2 `gcr` 9 %, B1 `gcr` 3 %.
- Null data (script 14): B1 unchanged; for B2 `gcr` the *others* estimate (now with fewer B1 events) gives T 10.5 / 10 / 8 at 0.25 / 0.5 / 1 per month, 0.50 per month at T 9.5 → mirror thresholds still consistent.
**Problems / doubts:**
- The recall per depth bin moves by up to 0.16 between two samples of 600 FDs (1–2 standard errors: ~0.05–0.06 per bin plus the chance correction). Pairwise on the same injections B2 `gcr` stays better than B1 `gcr` in both samples (FDs found only by B2 / only by B1 at 3–5 %: 15 / 5, before 21 / 3) → for the report more injections (e.g. 2,400 FDs) and bootstrap CIs; until then quote pairwise comparisons, not single recall values.
**Next:** dataset regenerated with the new flags, B1 at −3.5 % and the two low-threshold catalogues (with Gaia: `candidates_B1_gcr_low.csv` and `candidates_B2_gcr_low.csv` are not versioned, make them first, README); more injections for the final B0–B2 comparison; M1.
**AI usage:** Claude: config and scripts 02 / 12, reruns, docs.

## 2026-11-30 — Paolo — B2 events in the dataset builder, B1 / B2 thresholds on the null data
**Done:**
- Low-threshold B2 catalogue: `scripts/12_b2_catalogue.py --threshold 6 --out results/tables/candidates_B2_gcr_low.csv` (31 candidates). New option `labels_only` of the entries of `dataset.exclude_catalogues` (`dataset.load_catalogues`, `dataset._excluding`): its events only make the anchors near them *ignore*, they exclude no host and do not mark `near_real`. Config: B1 as before + B2 T > 6 with `labels_only: true`; clear error if a catalogue file is missing. Dataset not regenerated yet.
- Thresholds on the null data: `calibration.null_far_table`, `scripts/14_null_thresholds.py` (estimates *raw*, *others* = catalogues of the other detector kinds + reference FDs, *reference* = reference FDs only; `--recall` = recall on the same V5 injections as script 11). 2 tests (full suite 99 passed). NOTES §6.3, §7 (B2 row), §7.4; PLAN; README.
**Results:**
- B2 T > 6: 14 candidates more than 3 d from every B1 candidate, all coherent (|z| ≤ 2.2). As host exclusions (like B1) they would cut the possible negative starts from 1,989 to 771 (months with negative windows 10 → 5 of 20) and the FD starts from 2,963 to 2,345, and at T > 6 the mirror test counts as many false alarms as real candidates (27 vs 26). As ignore labels: hosts unchanged; ignore share of the hours 0 → 14 % in the SEP-only / plain windows and 22 → 34 % in the FD windows (1,200-window build).
- Thresholds at 0.5 false alarms per month (mirror / null *others* / *reference* / *raw*): B2 `gcr` T 9.5 / 8 / 10.5 / 11.5, B1 `gcr` −3.5 / −3.5 / −4.25 / −5.25 %. For all five detectors and the three rates the mirror threshold lies between *others* and *reference* → mirror thresholds kept.
- Recall at 3–5 %, 0.5 per month, B2 `gcr` vs B1 `gcr`: 0.48 / 0.29 (mirror), 0.56 / 0.29 (*others*), 0.39 / 0.19 (*reference*), 0.24 / 0.12 (*raw*): B2 better with every estimate; the absolute recall changes by a factor ~2.
**Problems / doubts:**
- No null estimate is unbiased: *others* favours a detector whose false alarms coincide with catalogue events of the others (B0 ch8, compared with both B1 and B2, would get −1 % at 0.5 per month and recall 0.40 at 3–5 %, above B1 `gcr`); *reference* and *raw* count real FDs as false alarms. M1 / M2 with `near_real` from B1 ∪ B2 would be in the position of B0 → proposal: mirror test as the operating point of every detector, M1 / M2 included (NOTES §7.4), to decide with the team.
- The low-threshold B2 catalogue in `near_real` would hide the false alarms of the detectors compared with it (41 % of the null hours instead of 26 %) → only for the labels.
**Next:** dataset regenerated with the new SEP flags and the B2 ignore labels (with Gaia; `candidates_B2_gcr_low.csv` is not versioned: script 12 `--threshold 6` first); choice of the false-alarm estimate for M1 / M2; M1.
**AI usage:** Claude: dataset-builder option, tests, docs.

## 2026-11-30 — Paolo — SEP flags, B2 variants at the same false-alarm rate, B2 on the two detector heads
**Done:**
- SEP flags (`preprocessing.derive_hourly`, config `psa.sep`): `fallback_reference` (on) = where the causal baseline is missing, `sep_gcr` and `sep_tail` use a centred 14-day median of the same channel (`centred_reference`, ≥ 72 h without `sep_flag`); `decay_x` (off) = `sep_gcr` extended forward while ch1 stays above x times its reference (`extend_while`). x_rel and z unchanged. 3 tests in `tests/test_psa.py`.
- B2: option `quadratic` (quadratic local background) in `matched_filter_scan`; bank reduced to fall 3 / 10 / 30 h × τ 1 / 2.5 / 6 d (`BANK_FALL_H`). `calibration.Detector` with `mask`, `bank_fall_h`, `quadratic`, `shape_filter` and `calibration.normal_mask`; 2 tests. `scripts/11_threshold_calibration.py`: the injections come from a generator (`injected_windows`, same windows as before, checked).
- `scripts/13_b2_variants.py`: every variant of the flags and of B2 calibrated with its own mirror test and evaluated on the same 1,200 V5 injections (FDs gained / lost counted pairwise).
- Pipeline rerun with the new defaults: 01 → 02 (`gcr`, ch8) → 11 → 12 → 04 `--detector B2` → 05 → 13. NOTES §2.5, §7 (B2 row), §7.4 (all of Config 2); PLAN; README (scripts 04, 12, 13).
- B2 on the two detector heads: `detection.matched_filter_parts` (ch8 and electron part with the template chosen on `gcr`), `detection.coherence_z`, `calibration.b2_parts`; option `coherence_max` of `calibration.Detector`; overdispersion of the electron part in `calibration.PHI`; columns `p1_depth_ch8`, `p1_depth_electrons`, `coherence_z` in the catalogue of script 12 and in the B2 figures; script 13 `--only` / `--tag` (variants on the same injections without rerunning all). 2 tests. Full suite: 97 passed.
**Results:**
- Fallback reference: the SEP spike of 19/01/2026 is now in `sep_gcr` (20 h) and is no longer a B2 candidate; no change on the injections; B1 catalogues identical.
- At 0.5 false alarms per month, FDs above 3 % depth lost / gained against B2 `gcr`: longer `sep_gcr` on the ch1 decay 19–21 / 0–5 (it would also drop the real FDs of 05/01/2025 and 23/10/2025; B1: 12–18 / 0), `sep_flag` masked 50 / 1, shape filter 31 / 0, quadratic background 37 / 17. All rejected. The 100 h templates add no coverage (the 9-template bank keeps ≥ 94 % of the score of the exact shape over the injector ranges) but add false alarms: without them 39 more FDs found at 0.25 per month (none lost), 3 / 3 at 0.5, 11 / 2 at 1.
- Calibration on all of Config 2 (16.3 months without SEP hours), 0.5 false alarms per month: B0 ch8 −2 %, B1 `gcr` −3.5 %, B1 ch8 −4.75 %, B2 `gcr` T 9.5, B2 ch8 T 4.5. Recall at 3–5 % / 5–8 %: B2 `gcr` 0.48 / 0.75, B1 `gcr` 0.29 / 0.70, B0 ch8 0.20 / 0.53; SEP-only episodes with a B2 `gcr` detection 9 % (was 11 %). At 0.25 per month B2 `gcr` now has T 10.5 (was 13) and recall at 3–5 % 0.39 (was 0.15).
- B2 catalogue (`gcr`, T > 9.5): 18 candidates (14 with the phase-2 onset); the mid-November 2025 event moves from 14/11 to 17/11 (B1: 18/11); NASA Impact confirmed 17/79 at ±24 h (B1 `gcr` 25/79 with 23 candidates).
- Two heads: independent counting noise (correlation of the hourly differences 0.004; φ 1.03 for ch8, 1.29 for the electron part). The coherence z is well calibrated on quiet hours (robust std 0.97, |z| > 3 in 0.3 % of the hours, vs robust std 3.4 for T: the slow variations cancel between the heads). All 18 real candidates are coherent (|z| ≤ 2.1). As a veto (|z| > 3 / > 4) no gain: same mirror false alarms, same real candidates, same SEP-only false detections, 5 / 1 injected FDs lost at 0.5 per month (ch8 too noisy to see an SEP decay stronger in ch8) → kept as columns and M1 features, not as a veto.
**Problems / doubts:**
- Only 2–16 mirror events per detector and rate: thresholds uncertain by ±25–70 %.
- The fallback reference changes `sep_gcr` / `sep_tail` of the hourly table and of the injected windows (`synthetic.rederive`): the dataset of the builder should be regenerated with the same flags.
- The shape filter fails because a main phase longer than the recovery e-folding time is common: 17 % of the V5 shapes (slow main phases, τ ≈ 1 d), and the best phase-1 template of the strong real FDs of 05/01/2025, 26/02/2025 and 23/10/2025 (30 h / 1 d). The fall / recovery asymmetry needs a non-parametric measure (M1 feature of §7.2).
**Next:** B2 catalogue at a low threshold for the B1 ∪ B2 exclusions of the dataset builder, then dataset regenerated with the new SEP flags; B2 thresholds on the null data of the dataset (§7.4); M1 (coherence among its features).
**AI usage:** Claude: flag options,  comparison script, tests, NOTES/PLAN/README/LOGBOOK.

## 2026-11-29 — Paolo — B2 phase 2, B2 catalogue and figures, error analysis of B2
**Done:**
- B2 phase 2 in `src/radem_fd/detection.py`: `poisson_fd_fit` (Poisson likelihood of the hourly counts with a log-linear background; onset by profile likelihood on a 3 h grid refined to 0.5 h, 68 % / 95 % intervals, depth error from the Fisher information × φ, flag `reliable`) and `fd_model_rate` (fitted model as a rate, for the figures). 4 tests in `tests/test_b2.py`.
- `scripts/12_b2_catalogue.py`: phase 1 + phase 2 on the real series → `results/tables/candidates_B2_<channel>.csv` (onset = phase 2 if its fit is reliable, else phase 1; threshold from the calibration table at 0.5 false alarms per month).
- `scripts/04_plot_candidates.py --detector B2` with `plotting.plot_b2_event` (rate with the fitted model and background, phase-1 score with the threshold, both onset estimates, profile intervals); panels 1–2 and the legend shared with the B1 figures through helpers (B1 figures unchanged, byte for byte). 1 test in `tests/test_plotting.py`. Full suite: 90 passed.
**Results:**
- Phase 2 on 155 V5 injections into the real `gcr` counts: median onset error +1 h (phase 1: +7 h); mean absolute error 11 h with the rule "phase 2 if reliable" (phase 1: 16 h). Profile intervals far too narrow (coverage 25 % for 68 %, 46 % for 95 %) → the onset uncertainty must come from the error quantiles of the injections.
- Real catalogue (`gcr`, T > 9.5): 19 candidates, 13 with the onset from phase 2; NASA Impact confirmed 16/79 (B1: 25/79).
- Expected at this operating point: about 8 of the 19 candidates are false alarms (mirror rate 0.5 per month × 16.4 months), plus SEP-induced ones (11 % of the injected SEP-only episodes); recall at 3–5 % depth 0.48.
- Error analysis on the figures, three causes:
  - **Slow background waves:** 07/11/2025, no SEP; fitted fall 90 h with a 6 h recovery, i.e. the opposite of an FD shape. The linear local background does not follow week-long waves.
  - **SEP decay not covered by the flags:** `sep_gcr` is an hourly 3σ test (≈ +9 % on `gcr`). After the SEP of 28/02/2025 (`gcr` ×7), `sep_gcr` stops at 02/03 06:00 with `gcr` still at +8.6 % and ch1 at ×14; `sep_tail` is already off. The B1 candidate of 03/03/2025 is mostly this decay on top of the recovery of the FD of 26/02 (level after the SEP 50.5 counts/min, before it 44.5); B2 stays below the threshold there (T 7.1).
  - **No SEP flags where the baseline is missing:** after the gap of 22/12/2025 the causal baseline is missing for 435 h (121 of them with `sep_flag`), so `sep_gcr` / `sep_tail` cannot be computed. The SEP spike of 19/01/2026 (+35 % on `gcr`) is not masked and becomes B2 candidate 16 (B1 cannot run there).
- 16/03/2025 may be a real event (B1 onset 17/03 11:00, NASA Impact 17/03 11:34); the B2 onset is 27 h earlier (start of a slow ramp).
**Problems / doubts:**
- A longer SEP mask also hides the onsets of real FDs (every strong FD follows an SEP): the trade-off must be measured on injections.
- SEPs of the shock that causes the FD vs other SEPs: the ESP peak at the shock arrival is not reproduced by V5 (SEP episode placed 6–96 h before the onset, no timing link), so M1 cannot learn it from V5. The most robust signature available in RADEM is the `gcr` level after the SEP vs before it.
**Next:** SEP flags (fallback reference where the baseline is missing; contaminated period closed on ch1); B2 variants (shape check, bank without the 100 h templates, `sep_flag` masked, quadratic background), all compared with script 11 at the same false-alarm rate; NOTES §7 B2 / §7.4 and README for phase 2 and the full-Config-2 calibration.
**AI usage:** Claude: phase 2, catalogue and figure scripts, tests, error analysis, LOGBOOK.

## 2026-11-27 — Paolo — B2 phase 1 and threshold calibration with the mirror test (branch `paolo/b2-calibration`)
**Done:**
- B2 phase 1 in `src/radem_fd/detection.py`: `fd_shape`, `fd_template`, `template_bank`, `matched_filter_scan` (weighted least squares of level + slope + template amplitude in a window common to all templates, 72 h before / 168 h after t0, computed for all hours at once with convolutions), `matched_filter_bank` (best of 12 templates, plus `T_rise` = same search for rises), `b2_candidates`. The sketch `template_matching` is removed (unused). 7 tests in `tests/test_b2.py`.
- Calibration: `src/radem_fd/calibration.py` (mirror test, threshold at a target false-alarm rate, hit window, recall corrected for chance), `scripts/11_threshold_calibration.py` (B0 ch8, B1 and B2 on `gcr` and ch8; V5 injections, hosts without injection, SEP-only episodes), 4 tests in `tests/test_calibration.py`. Full suite: 85 passed.
- NOTES §3, §7 (B2 row), §7.4 (mirror test); PLAN phase 2; README.
**Results:**
- Checks of B2: on simulated Poisson counts T ~ N(0, 1) under the null and the injected depth and onset are recovered; on the real data the convolution scan equals a direct weighted fit at every hour tested.
- Real series (01/12/2024 → 22/12/2025, `gcr`): robust std of T 3.4 instead of 1, depth scatter ~2 % vs 0.5–0.6 % of counting noise (slow variations and neighbouring events) → B2 thresholds only from the data.
- Design choices from tests: per-template windows made the onset ~60 h early (window now common); 72 h / 168 h gave a better recall on FDs injected into the real counts than 120 / 240 h and 168 / 336 h; the 12-template bank keeps ≥ 94 % of the score of the exact shape (the 3 × 3 bank of the spec: ≥ 95 %).
- Mirror test, 0.5 false alarms per month: B0 ch8 −3 %, B1 `gcr` −4.75 %, B2 `gcr` T 9.5 (today's B1 −3 % ≈ 0.9 per month, B0 −5 % ≈ 0.1). Recall above 5 % depth: B2 `gcr` 0.92, B1 `gcr` 0.81, B0 ch8 0.78; at 5–8 %: 0.83 / 0.48 / 0.40. Table in NOTES §7.4.
**Problems / doubts:**
- B2 `gcr` fires on 17 % of the SEP-only episodes (B1 0 %) and gives twice as many real candidates as B1 at the same mirror rate: at the same number of real candidates its gain is mostly at 5–8 % depth.
- Only 2–11 mirror events per detector on 11 months: thresholds uncertain, to rerun on all of Config 2.
- B2 onset late by about half the main phase for slow FDs; side lobes of the opposite sign around strong events.
- Differences from the spec of 24/11 (NOTES §7): background fitted together with the amplitude (not only from the 72 h before t0), one channel per run (not ch8 and electron part separately), 12-template bank.
**Next:** catalogue script for B2 on the real series (B1 ∪ B2 exclusions of the dataset builder, scripts 04 / 05); B2 thresholds on the null data of the dataset (§7.4) vs the mirror test; ch8 + electron part; phase 2 (Poisson fit of the onset).
**AI usage:** Claude: B2 phase 1 tests, checks on simulated and real data, NOTES/PLAN/LOGBOOK/README.

## 2026-11-25 — Claudia — M1: window features and training script (branch `claudia/m1-features`)
**Done:**
- `src/radem_fd/features.py` rewritten (NOTES §7.2, "Implementation 25/11"): 38 features at any anchor hour, relative to the pre-anchor level, gap / `sep_gcr` hours left out (NaN, never 0), B2 columns pluggable from the config (`features.b2_columns`, `b2_score_col`). Windows laid end to end with 168 empty hours → vectorised, ~3 s per fold, a window never sees another one. Old `make_windows` / `label_windows` removed (unused; the first dropped every window with a NaN).
- `scripts/15_m1_features.py` (was 11, renamed 01/12 after Paolo's scripts 11–14): features at every usable hour of the 5 folds (`train` = training sample: all positives, one negative every 3 h, no ignore anchors) and of the null data → `data/processed/synthetic_v2/m1_features_v1/`; check of every feature alone (AUC per fold, AUC vs SEP-only windows, NaN rates) → `results/tables/m1_feature_check.csv`, `results/figures/m1_feature_hist.png`.
- `src/radem_fd/models.py` + `scripts/16_train_m1.py` (was 12): HistGradientBoosting (config `m1`), group k-fold on the 5 folds, out-of-fold scores at every hour of the held-out windows and null hours, AP train / held-out, permutation importance per feature and per family, figure of example score series. `coh_sig24/48` excluded from the inputs (below).
- Tests: `tests/test_features.py` (15), `tests/test_models.py` (3).
**Results** (feature check on `synthetic_v2`, 25/11):
- Best single features: `gcr_drop48` / `gcr_drop96` (AUC 0.12–0.13, separation ~0.77), then drop144, minimum, drop24 (~0.67), drop12 (0.49), drop6 (0.30). No feature suspiciously good. `_sig` versions = same ranking as the % ones (same count level everywhere).
- Non-monotonic features (`gcr_t_min_h`, `gcr_fall_h`, `sep_ch1_max`) have AUC ~0.5 but clearly different histograms → AUC alone is no reason to drop a feature.
- `sep_ch1_max`: AUC 0.57 overall, 0.40 vs SEP-only windows → the SEP is not a shortcut for "FD".
- `coh_sig24/48` ~0.5: the dataset has no single-head negatives (injector drops both heads) → the model cannot learn their meaning → excluded from M1, to be used as a flag on real candidates.
- Gaps: 7.9 % of the real (null) hours have a missing hour in the 72 h before, 0 % of the synthetic anchors (all NaN hours of the windows are in the last 72 h of the span: long real gaps only enter at the edge, min_valid_frac 0.8) → train/real difference.
- Noise: `gcr_drop24_sig` robust std 2.5 on real null hours far from events (drop48: 3.1), 2.2–2.7 on synthetic negatives → hosts representative; Poisson σ underestimates the real scatter, thresholds only from null data (§7.4).
**Problems / doubts:**
- Script 12 written and tested on simulated data only: **not yet run on the real dataset**. On simulated data the score forms a plateau up to ~24 h before the onset (the 6–24 h ignore band is not trained) → onset from the peak imprecise (fine for detection); check on real data.
- For the group: builder v3 with short-gap augmentation and single-head-step negatives? Common evaluation code for B0/B1/B2/M1 (peak picking 48 h, threshold at 0.5 / 1 false alarm per month on null hours outside `near_real`, recall vs depth by class): who writes it (Paolo, with the thresholds?). M1 saves score series as `window_id, time, score` and `time, fold, near_real, score`.
**Next:** (01/12: `main` merged into the branch; Paolo's new SEP flags (30/11) and B2 ignore labels change the hourly table and the dataset, so everything is regenerated first; README "Reproduce")
1. `pytest -q` (whole suite, incl. Paolo's tests).
2. `python scripts/01_preprocess_psa.py` → `python scripts/12_b2_catalogue.py --threshold 6 --out results/tables/candidates_B2_gcr_low.csv` → `python scripts/10_build_dataset.py` (~5 min; overwrites `synthetic_v2`).
3. `python scripts/15_m1_features.py` (the check table will differ a little from 25/11: new flags and ignore labels).
4. `python scripts/16_train_m1.py --folds 0`, then all folds: AP train vs held-out (overfitting?), importance, `results/figures/m1_score_examples.png` (plateau before the onset?).
5. B2 as M1 features: Paolo's B2 score / amplitudes on ch8 and the electron part and their coherence z (30/11) are not in the hourly table of the windows yet → compute them per window (and on the null data) and list the columns in config `features.b2_columns` / `b2_score_col`, then rerun 15 and 16.
6. Common evaluation → table B0/B1/B2/M1 for the call of Fri 4 Dec. Threshold of M1: null data with `near_real` (§7.4) or the mirror test for every detector (Paolo's proposal, 30/11) → decide at the call.
**AI usage:** Claude: wrote the feature / model code, scripts 15–16 and the tests, explained the check results, ran data checks on the outputs, drafted this entry and the NOTES/PLAN updates.

## 2026-11-24 — Gaia — review of the session (models, builder, dataset)
**Done:** re-read the code and re-checked the reasoning of today against the data. Fixes in `dataset.py` / config / tests, dataset `synthetic_v2` regenerated, NOTES §6.3, §7, §7.1, §7.4 corrected.
**Results:**
- **Bug (important): warm-up too short.** Plain windows (no injection) must equal the real table, but their `gcr` x_rel differed in 14 % of the hours by up to 1.8 % (size of a small FD) → models would be trained on slightly different x_rel than the real series. Cause: `sep_flag` needs 28 d of history (14-d median + 14-d MAD), the baseline 14 d more of `sep_flag`. `dataset.warmup_d` 15 → 43 (window cut at the table start): now identical (float32 rounding only). New test `test_plain_windows_have_the_derived_columns_of_the_real_table` (the simulated table got small ch1 bursts every 9 days so that the test fails with 15 d; checked). The V5 study (21 d before the onset) had the same limitation, small effect (B1 check 0.70 vs 0.73).
- **Concept (important): false-alarm count on the null data.** Real FDs in the null data are not "the same bias for every detector" (a more sensitive detector finds more of them) → `null.near_real` column; count false alarms outside it, with the union of the catalogues of all detectors (NOTES §7.4).
- FD onsets now only on hours with `gcr` data (an onset in a gap is an invisible positive); months without hosts spread over the folds (all 5 had gone to one fold); `load` takes the label tolerances from the dataset's `config_used.yaml`; docstring of `anchor_labels` corrected.
- Corrected statements: the 8 B1 candidates lost by `make_windows` include three of the *four* deepest (not "the three deepest"); negatives ±7 d did not leave "too few hosts" (1,339 vs 1,989 starts, 8 vs 10 months) — the real reason for 3 d is that only a real onset inside a negative window is a wrong label.
- Documented: M1 training anchors in [visible start + 72 h, visible end − 144 h]; SEP templates from all months (scalars, not a background leak); neighbouring months only ≥ 4 d apart → slightly optimistic out-of-fold numbers; cross-fitting recommended for the real catalogue.
- Checked and kept: labels (±6 h / 6–24 h ignore / < 2 % ignore / ±48 h real), depth formula of `gcr`, block margins and visible spans, fold balance (473–525 usable h per fold), reproducibility, CV + gold set as test, model choices of NOTES §7.
- Tests: 16 for the builder, full suite 74 passed. Dataset v2 regenerated (~5 min, cloud workspace), B1 recall above 5 % 0.70 (per fold 0.65–0.81).
- Final check (same evening): invariants verified on the saved dataset (12,000 windows of 336 h, visible spans inside their month, ≥ 4 d between folds, onsets 72–192 h into the span and on data, labels at the onsets, no positive in negative windows, plain = real counts, exclusions respected, `near_real` at every real onset); injected depth = nominal `depth_gcr` inside plateaus (−0.0002 ± 0.0003); nominal vs observed depth correlation 0.91. README: script 10 added.
**Next:** B2; then regenerate with B1 ∪ B2 exclusions; gold set check (`--gold`) after the quiz.
**AI usage:** Claude: review of code and reasoning, data checks, fixes, tests, regeneration, NOTES/LOGBOOK.

## 2026-11-24 — Gaia — dataset builder v2: cross-validation folds instead of train/val/test
**Done:** decision: no train/val/test split of the synthetic data; models tuned by group k-fold on month blocks, retrained on all folds, real test = gold set of the quiz (+ NASA). `dataset.py`: `month_blocks` (no split), `assign_folds` (5 folds balanced by usable host hours after the exclusions, greedy), `prepare`, pools over all months, `gold_overlap`, hours saved as `hours/fold-<k>-part-*.parquet`, `load(dir, folds=[...])`, null data of every month with its fold; config `dataset.n_folds`, `n_windows` 12000, version `synthetic_v2`; script 10: summary per fold, `--check` per fold, `--gold FILE`. Tests updated: 14 (folds balanced and deterministic, folds disjoint by day, gold overlap, load by fold); full suite 72 passed. NOTES §6.3, §7 (recommended approach, M2 go/no-go), §7.1, §7.3, §7.4, §8; PLAN phases 2–4. Jul–Nov 2024 not added (decision 24/11).
**Results:** `data/processed/synthetic_v2/` (12,000 windows, ~100 MB, ~4 min in Claude's cloud workspace, checked locally with `dataset.load`). Usable host hours per fold 473–525, 3 months with windows per fold, 64–73 distinct visible days per fold (v1 val: 62 days, one month = 65 %). B1 recall on the FD windows 0.70 above 5 % ch8 depth (per fold 0.65–0.81; V5 0.73). Old v1 moved to `data/processed/_to_delete/` (can be deleted).
**Next:** B2 (PLAN phase 2); regenerate with B1 ∪ B2 exclusions once B2 exists, and check the gold set with `--gold` after the quiz.
**AI usage:** Claude: fold assignment, builder/script/test changes, regeneration and checks, NOTES/PLAN/LOGBOOK.

## 2026-11-24 — Gaia — dataset builder v1 (branch `gaia/dataset-builder`)
**Done:** `src/radem_fd/dataset.py` (month blocks + stratified split, allowed visible spans, real-event catalogues from the config, FD / SEP-only / plain windows with the V5 injector + `rederive`, hourly labels at loading time `anchor_labels` / `add_labels`, `electron_counts`, `observed_depth`, `save` / `load`); `scripts/10_build_dataset.py` (`--scale`, `--out`, `--check` = B1 recall on the val FD windows); config block `dataset`; `tests/test_dataset.py` (12 tests: split, visible spans inside one block and splits disjoint, counts per type, no window dropped, reproducibility, events only in FD windows, exclusions, plain = host and FD thinning only removes counts, gaps kept as NaN, hand-made label cases, save/load roundtrip, catalogue loader, clear error when the exclusions cover a split). Full suite: 70 passed. NOTES §6.3 (spec replaced by the implemented version), PLAN, `data/README.md`.
**Results:** `data/processed/synthetic_v1/` (12,000 windows, ~100 MB, ~4 min; generated in Claude's cloud workspace because the local shell stops after 3 min, same code and inputs; checked locally with `dataset.load`: val labels identical to the summary). Summary `results/tables/dataset_synthetic_v1_summary.csv`. B1 recall on val FD windows: 0.70 above 5 % ch8 depth (V5 0.73), 0.89 above 14 %, 0.03 at 2–5 %. Hosts: train 7 of 10 months used (161 visible days), val 3 of 5 (62 days, Feb 2026 = 65 % of the windows), test 5 of 5 (119 days).
**Problems / doubts:** weak val set (months with reference FDs mostly excluded; stratification by SEP fraction does not balance the usable hours) → options in NOTES §6.3. Changes from the first spec: negatives 3 d (not ±7 d) from real events, plus *ignore* labels ±48 h around real events; hours saved as folders of parts (`hours_<split>/part-*.parquet`, the transfer limit is 25 MB per file). Old single files of the first save moved to `data/processed/synthetic_v1/_to_delete/` (can be deleted).
**Next:** decide the fix of the val split and regenerate; then B2 (PLAN phase 2).
**AI usage:** Claude: design and implementation of the builder, script, tests, run and checks, NOTES/PLAN/LOGBOOK.

## 2026-11-24 — Gaia — schedule change and re-evaluation of the models
**Done:** next call moved to **Fri 4 Dec** (no call on Mon 30 Nov). Models moved forward: they are trained and tuned on synthetic data only, so they start now without waiting for the quiz (gold set = test only). Re-evaluated B2 / M1 / M2 against what we found so far → NOTES §1.2b (schedule), §7 rewritten (table rows B2, M1, M2, *opt.*; re-evaluation; §7.1, §7.2; new §7.4 operating point), §8 final table; PLAN phases 2–4 rebuilt (phase 5 merged into 4).
**Results:**
- Check on the hourly table (scope 01/12/2024 → 06/07/2026): 10.3 % of the hours are NaN or `sep_gcr`; 32 % of the 9-day windows (72 h + 144 h) contain at least one; `features.make_windows` (drops any window with a NaN) would lose 8 of the 23 B1 candidates on `gcr`, including three of the four deepest (−17 %, −14 %, −10 %; corrected in the review below).
- Decisions (NOTES §7): B2 = Poisson likelihood-ratio matched-filter bank with a **local background** on ch8 + electron part (local scatter 0.7 %/day vs 2.0 % of x_rel), also the main feature of M1; M1 = HistGradientBoosting on revised features (local level, B2 scores, ch8 vs electron coherence, SEP context, NaN allowed); M2 = fully convolutional 1D CNN with per-hour onset output and mask channels, go / no-go Tue 8 Dec; window 72 h + 144 h, labels ±6 h positive / 6–24 h ignore; no CIR negatives (slow class stays positive, real slow dips without SEP tagged "possible CIR"); all detectors compared at the same false-alarm rate set on null windows of the validation blocks (§7.4). Dropped: Isolation Forest, autoencoder, matrix profile; rigidity slope, distance from the Sun and configuration id as features.
- M1 feature added (NOTES §7.2): fall time (to 80 % of the depth) / recovery half-time ratio, NaN + flag if the recovery is not reached. Dataset builder: window mix 50 % FD / 25 % SEP-only / 25 % plain; real events to exclude from the hosts read from catalogue files in the config (v1 B1, later B1 ∪ B2).
- Synthetic training set: not built yet (the study of 22/11 saved only one summary row per event). Spec of the dataset builder added to NOTES §6.3; PLAN item points to it.
**Problems / doubts:** date of the call after 4 Dec unknown; operating point (0.5 vs 1 false alarm per month) to fix with the first B2 results.
**Next:** dataset builder (target Fri 27 Nov) → B2 (Sun 29 Nov) → M1 (Wed 2 Dec) + realism check, as in PLAN phase 2.
**AI usage:** Claude: re-evaluation of the model choices against NOTES/LOGBOOK, NaN/mask check on the hourly table, NOTES §7 / PLAN / LOGBOOK updates.

## 2026-11-23 — Gaia — quiz v1.3 regenerated
**Done:** `scripts/06_label_quiz.py` after Claudia's commit b5c5904 (v1.3: 7-day tail on the right): `results/label_quiz/label_quiz_v1.3.html` (28 panels, with *Send answers* to the collector) + `label_quiz_v1.3_key.csv` (differs from v1.2: longer tail).
**Next:** test submission named TEST, `deleteTestRows`, send v1.3 to the tutors; answers of v1.2 (if any) stay in sheet `answers_v1.2` with key v1.2.

## 2026-11-23 — Gaia — automatic collection of the quiz answers (prepared, not active)
**Done:** new files only (the quiz template is being changed by Claudia): `scripts/apps_script/label_quiz_collector.gs` (Apps Script web app: answers in a Google Sheet, one sheet per quiz version, submission log, optional e-mail with the CSV), `src/radem_fd/quiz_answers.py` (last submission of each annotator, CSV e-mailed by hand accepted too), `scripts/07_fetch_quiz_answers.py`, `tests/test_quiz_answers.py` (3 passed). Changes to the template (*Send answers* button, text/plain POST, CSV as fallback), `06_label_quiz.py` (`submit_url`/`submit_token` in META) and config applied after merging Claudia's quiz changes (page timeout 60 s; test `test_render_passes_the_collector_to_the_page`; quiz tests 10 passed). NOTES §6.3, PLAN.
**Results:** collector set up (Google Sheet `FD_QUIZ` of Gaia, Apps Script project "RADEM quiz collector", web app deployed, notifications to Gaia and Claudia; URL and tokens in `config/local.yaml`). Test from a https page: ping and export OK, POST answered `{"ok":true}` in ~3 s and readable by the page; first call after a pause took ~40 s (cold start) → page timeout to be 60 s; one POST sent at the same time as a GET failed on Google's side (CSV fallback covers it). Test rows in sheet `answers_test`. Quiz regenerated as **v1.2** (Claudia's changes + *Send answers*): `results/label_quiz/label_quiz_v1.2.html`, 28 panels, same codes and order as v1.1 (same `blind_seed`, key file identical).
**Problems / doubts:** to test from a page opened with file:// that the response of Apps Script can be read (otherwise "Sending failed" although the answers arrived: harmless, duplicates are removed).
**Next:** create the Google Sheet + deploy the script, put URL and tokens in `config/local.yaml`, apply the template changes, regenerate the quiz, test a submission end to end.
**AI usage:** Claude: design of the collection, collector script, answers module, fetch script, tests, template patch.

## 2026-11-22 — Gaia — synthetic injector v2 and comparison of injectors
**Done:**
- `preprocessing.derive_hourly`: baselines, x_rel, z and SEP flags of the hourly table in one function, used by `scripts/01_preprocess_psa.py` (hourly table regenerated: identical to the previous one) and by the injector; `sep_contamination_flag(sigma=…)`.
- `synthetic.py` v2: `sample_fd_v2`, `fd_depth_v2` (one/two steps, slow class, plateau, recovery, pre-decrease), `sample_sep_v2` (real SEP episodes, jitter, boost), `inject_v2` (binomial thinning on ch8, electron part of gcr, hi2, ch1, ch2 + added Poisson SEP counts), `rederive`, `sep_episodes`, `sep_pool` (no gold-set episodes). Config `synthetic.fd` / `.sep` / `.hosts`. Tests `tests/test_synthetic_v2.py`.
- `scripts/09_injector_study.py` (+ `09b_injector_summary.py`): variants V0 (v1 injector), V1 (shapes), V2 (+SEP), V3 (+any host, second FD), V4 (+slow class), V4G (no gold SEPs), V5 (+boost), SEPONLY, NULL, REAL; tables `results/tables/injector_study_*.csv`, figures `report/figures/injector_study_recall`, `injector_study_coverage`, `injector_examples`.
**Results:** SEPs are the decisive change (worst distance of the real candidates deeper than 4 % to the synthetic set 4.5 → 1.1–1.4; flag rates close to the real ones only with SEPs); chosen V5 (no gold-set leakage, coverage as V4); B1 recall on V5: 73 % above 5 % depth (V0: 91 %), 0.70 with SEP, 0.58 slow; SEP-only gives a B1 candidate in 9 % of the cases. Details NOTES §6.3.
**Problems / doubts:** CIR-like slow dips positive or separate class; events below 2 % depth for training; host days reused many times (272 days).
**Next:** dataset builder (month-block split, negatives, "ignore" label), detection-limit curve for B1/B0, then M1. Injector frozen as V5: validation checks planned in PLAN phases 3 (real vs synthetic classifier with the M1 features) and after the quiz (B1 recall on the gold set vs V5). Slide of the injector: what it injects + selection criteria. TUTOR_QUESTIONS 22 (quiz v1.1), 23 (slow decreases). Old v1 example figure moved to `results/figures/synthetic_injection_examples_v1.png` (not versioned).
**AI usage:** Claude: analysis of the v1 injector, refactor of the derived columns, injector v2, study script, tests, figures, NOTES/PLAN/LOGBOOK.

## 2026-11-22 — Gaia — pipeline rerun on all of Config 2, slides for the call of 23/11
**Done:**
- Rerun on the PSA files of 15/11/2024 → 06/07/2026: `00_psa_to_interim.py --no-compare` (anomaly check done separately: the run stopped after the minute table on a 3-minute limit), `01_preprocess_psa.py`, `02_baseline_detection.py --channel gcr` and `--channel ch8`, `03_channel_selection.py`, `06_label_quiz.py`, `pytest` (48 passed). B0 catalogues saved in `results/tables/candidates_B0_{literal,gaps}_ch8.csv`.
- `scripts/03_channel_selection.py`: titles and console labels give the analysis period instead of "2025"; quarterly x ticks on the long figure.
- Slide deck for the tutors (Claude Slides artifact): context (baselines as preparation before ML), B0-literal vs B0-gaps, channel selection, B1 vs B0, B1 on two FDs, label problem, synthetic injector, gold set and quiz. New figures: `report/figures/b0_literal_vs_gaps_oct_nov_2025.png`, `b1_method_jan_oct_2025.png`, `synthetic_injection_examples.png`.
- NOTES §2.4 (update 22/11), §3 noise table (486 quiet days of Config 2, `gcr` without e2), §7 B0 and B1 rows.
- Quiz v1.1 blind to dates (`src/radem_fd/label_quiz.py` `blind_panels`, template, `scripts/06_label_quiz.py`, config `label_quiz.version` / `blind_seed`, test): random order, random codes, x axis in days of the panel, no date in the page; key file `results/label_quiz/label_quiz_v1.1_key.csv`; answers in hours from the panel start. Regenerated: `results/label_quiz/label_quiz_v1.1.html` (28 panels). NOTES §6.3: v1.1 and aggregation proposal.
**Results:**
- 00: 823,859 minutes, 574 of 599 days, `CONFIGURATION_ID` 2 throughout; anomalous counters all covered by `psa.channel_masks`.
- 01: `gcr` = ch8 + e3–e7, median 3,068 counts/h (1.8% Poisson per hour); SEP hours in scope: context 8.8%, `sep_gcr` 1.8%, tail 3.0%.
- 02: B1 23 candidates on `gcr` (same as Claudia's run of 21/11), 27 on ch8; reference-FD onsets 06/01 03 h, 26/02 07 h, 03/06 10 h, 23/10 17 h; the FD of 18/11/2025 is found.
- 03: greedy now selects ch8 + e3–e7 by itself (e1, e2 out because of the 2026 bursts); hourly noise 5.05% → 1.99%, daily scatter 2.54% → 2.05%.
- B0 on all of Config 2: days distorted by gaps 42/583 (literal) vs 0; |x_rel| > 30% on 43 vs 6 days; 7 infinite days after the gap of 23/12/2025 → 13/01/2026 in the literal version.
- 04, 05, 08 run locally (they read `../Materiale/`): 23 candidate figures in `results/figures/candidates_B1_gcr/`; NASA comparison Impact 25/78 confirmed (0.32 vs 0.08), 18/23 candidates near a prediction, ±12 h Impact 10/74 (0.14 vs 0.04), median lag of confirmed Impact +11.5 h; tutors' tables 273 + 32 rows. Same NASA numbers as Claudia's run of 21/11.
- Local runs (evening): `00_psa_to_interim.py` with the CSV comparison: zero shift, 99.83% of 683,899 common minutes identical on all 8 channels (ch8 99.83%: the doubled 14/10/2025), 139,960 minutes only in PSA (the CSV stops on 31/03/2026), none only in the CSV. `05_nasa_comparison.py` on the B0 catalogues: B0-gaps 4 candidates, Impact 7/77 confirmed (0.09 vs 0.02), B0-literal 5 candidates, 7/77 (B1: 25/78).
- Slides: scope box (Config 2 only, 01/12/2024 → 06/07/2026) on the context slide; final slide with the 7 most urgent questions (TUTOR_QUESTIONS 1, 4–8, 13–15, 18, 19, 21–23).
**Problems / doubts:** none left open from today.
**Next:** B0 through the NASA comparison (`scripts/05_nasa_comparison.py --candidates results/tables/candidates_B0_gaps_ch8.csv`, and literal); common false-alarm rate for B0/B1; injector check on quiet periods.
**AI usage:** Claude: reran the pipeline, fixed the labels of script 03, computed the B0 and noise numbers, made the figures and slides, updated NOTES and this entry.

## 2026-11-21 — Claudia — B0 baseline, tutors' tables, reproduction of Adel's plots
**Done:** B0-literal and B0-gaps in `src/radem_fd/baseline_b0.py` (event view as in Adel's plots + causal detector) with tests; tutors' tables in `src/radem_fd/tutors.py` + `scripts/08_tutor_tables.py` (clean Parquet in `data/processed/`, NASA activity_id via DONKI id) with tests; `notebooks/02_reproduce_tutor_plots.ipynb` redone on the PSA hourly table; config blocks `b0`, `tutors`; NOTES §3, §7 (B0); PLAN phase 1 B items ticked.
**Results:**
- Adel's baseline = mean of the daily sums below their mean, positions 1–13 of the window list (window t_pred ± 14 d, missing minutes and gap days = 0): reproduces 154/154 of his 2025 plots on his data; from the PSA hourly table 123/154 identical, the other 31 all contain 14/10, 12/07 or a gap-edge day.
- The "no peak" baseline is ~1.7% below the 13-day mean → depths underestimated; after a gap the literal baseline collapses to the partial day.
- B0 detector (−5%, ≥ 2 days, provisional) on the whole scope: gaps 4 candidates = the 4 reference FDs; literal 5 (extra −100% at the 22/12/2025 gap; Oct FD depth −100% vs −12%).
- Tutors' tables: matching 273 rows (272 with a NASA id), catalogue 32 rows (31 with a NASA id).
**Problems / doubts:** catalogue certainty "lmedium" read as medium; B0 threshold not calibrated; ask the tutors (at least Adel) to do the blind quiz too.
**Next:** run the B0 catalogues through `scripts/05_nasa_comparison.py`; calibrate the B0 threshold at the B1 false-alarm rate; synthetic injector on quiet periods (last open point of phase 1); after the blind quiz, compare the gold set with the tutors' tables.
**AI usage:** Claude: reconstructed Adel's baseline from his html plots, drafted baseline_b0.py, tutors.py, script 08, tests, notebook 02, and the NOTES/PLAN/LOGBOOK updates.

## 2026-11-21 — Claudia — scope extended to all of Config 2
**Done:**
- `scripts/00_psa_to_interim.py`: `CONFIGURATION_ID` scan over all the downloaded `sc` files (`results/tables/psa_configuration_ids.csv`, `--config-ids-only`), warning if the id changes in the period; `--from/--to/--out`; anomaly check on monthly medians, one row per channel and month.
- `io.load_nasa_predictions`: 2024 list shifted by −1 h (`NASA_TIME_OFFSETS`), before dropping duplicates. Tests: `tests/test_psa.py` (PSA bundle structure, configuration runs, monthly anomalies), new `tests/test_nasa.py`.
- `io._fix_prediction_years`: also fixes a wrong month (launch month or the next one) when no year works.
- `config/default.yaml`: `period` 15/11/2024 (warm-up) → 01/12/2024 → 06/07/2026; channel masks for the electron head in Mar–Apr 2026. `scripts/05` docstring. NOTES §1.3, §1.4 (rewritten), §2.3, §5; PLAN; TUTOR_QUESTIONS 4, 6, 9, 10, 14, 18.
- Rerun 00 → 01 → 02 → 05 → 06 on the new period. The 2025-only B1 tables are kept locally in `results/tables/scope2025/`.

**Results:**
- Config 2 (id 2) until 07/07/2026 17:39, then id 3 (→ 05/08/2026) and id 4 (→ 12/10/2026) → `period.end` = 06/07/2026.
- Script 00 on 01/12/2024 → 31/12/2025 reproduces the old minute table exactly (551,249 rows, all columns). New period: 823,859 minutes, 574 of 599 days.
- Electron head 2026: bursts on 18–19/03, 24/04, 26/04 and e1–e7 at −90% on 19–21/03 with ch8 flat → masked; without the mask B1 found a −75% "FD" on 19/03/2026.
- Baseline restarts: 14/01 → 26/01/2026 (289 h, 121 h with `sep_flag`) and 01/11 → 07/11/2025 (146 h).
- B1 on `gcr`: 23 candidates (3 in Dec 2024, 16 in 2025 — the 01/01/2025 one is now part of the 28/12/2024 one — 4 in 2026).
- NASA, 329 predictions (264 distinct times), ±24 h: Impact 25/78 confirmed (0.32 vs null shift 0.08, p 0.001); groups 0.18 vs 0.12 (p 0.006); FD candidates with a prediction 18/23 (0.78 vs 0.52, p 0.006). 2025 only: groups 0.20 vs 0.13, FD 15/17.
- CME `2026-01-22T01:26:00-CME-001`: impact `2026-12-28T05:00Z` read as 28/01/2026 05:00 (month typo; the loader now also tries the launch month) → it matches the B1 candidate of 28/01/2026 04:00.
- Stuck counters: e8 and cu5 until 25/02/2026 01:01, cu4 until 22/12/2025, normal afterwards.
- Quiz v1 regenerated: 28 panels, 01/12/2024 → 06/07/2026. pytest: 34 passed.

**Problems / doubts:**
- The 28/01/2026 reading of the 2026 CME is an inference (not visible on the public DONKI page) → TUTOR_QUESTIONS 9.
- The masks of e8 / cu5 / cu4 still run until the end of the data; shorter masks proposed in NOTES §1.4, to apply at the next regeneration of the hourly table (TUTOR_QUESTIONS 4). No effect on `gcr`.
- The anomaly check only flags counts that are too high; drops (19–21/03/2026) were found with x_rel per channel.
- The candidate of 01/12/2024 06:00 starts at the first hour of the scope (onset truncated).

**Next:** B0 checks on the new hourly table (other track); at the call of 23/11 ask TUTOR_QUESTIONS 4, 6, 9, 14, 18 (updated or added today); quiz review on Monday.

**AI usage:** Claude: wrote the configuration-id scan, the monthly anomaly check and the NASA fixes (2024 offset, month typo) with tests, proposed the 2026 masks from the checks, updated NOTES, PLAN, TUTOR_QUESTIONS and this entry.

---

## 2026-11-21 - Label quiz v1 and PSA download

Done:
- Downloaded RADEM raw PSA products (Config 2 files) with the PSA Python bundle scripts.
- Dropped e2 from the combined GCR channel.
- Built the blind labelling quiz v1 (panels, practice panel, CSV export) with tests.
- Added TUTOR_QUESTIONS.md for the Monday call.

Results:
- pytest: 29 passed.
- Quiz generator: 17 panels for 2025.

Problems:
- PSA archive returns HTTP 401 from our network; used the PSA search-page Python scripts instead.
- Quiz covers 2025 only until the period is extended to Config 2.

Next:
- Extend period to the end of Config 2, add config-id check in script 00, fix NASA 2024 +1 h.
- Rerun 00 -> 01 -> 02 on the extended data.
- Tutor review of the quiz on Monday; script 07 to merge answers.

AI usage: Claude: reviewed quiz code and tests, drafted quiz template and labelling instructions, drafted TUTOR_QUESTIONS.md and this entry.

## 2026-11-21 — Paolo — candidate figures, `sep_gcr` refined, NASA comparison (script 05)
**Done:**
- Candidate figures: `plotting.plot_psa_event` (three panels: SEP context ch1/hi2; rate of the channel with
  6 h values and baseline; x_rel with the B1 curve, threshold, onset and minimum; SEP flags, gaps and NASA
  predictions ±24 h drawn on top) and `scripts/04_plot_candidates.py` →
  `results/figures/candidates_B1_<channel>/*.png` + `index.csv`. `scripts/02_baseline_detection.py` saves the
  B1 parameters in the candidate table, so the figures redraw the same curve. `plot_event` unchanged.
- `sep_gcr` counts an hour above the threshold only within ±6 h of `sep_flag` or `sep_tail` (config
  `psa.sep.gcr_context_pad_h`), then ±3 h as before.
- NASA loader: an impact time with a wrong year gets the year of the CME launch from the `activity_id` (the
  `0205-08-17` typo of the 2025 list), with a warning; only `.csv` / `.xlsx` files are read.
- New `scripts/05_nasa_comparison.py` + functions in `evaluation.py`: many-to-one matching, groups (48 h from
  the first prediction of a group), `undeterminable` status (> 50% of the window without data, without baseline
  or with `sep_gcr`), all candidates in the window, `ambiguous`, two null models (random times; whole
  prediction list shifted by ±7–60 days), candidate–prediction pairs within ±72 h for the lag distribution.
  `scripts/02_baseline_detection.py` now only detects. Config `evaluation.nasa` (tolerances 24 and 12 h).
- Docs: NOTES §1.3 (questions on hi2 and e2), §2.3, §2.5, §6.4, §7; README; `data/README.md`; PLAN.
  Tests: 20.
**Results:**
- `sep_gcr`: 371 → 226 hours (4.3% → 2.6%), B1 candidates unchanged. The 145 hours removed had no SEP within
  79 h: 67 h of baseline lag (13–16/01, 02/05, 22–23/06, 14–19/07: all GCR channels +4…+7%, ch1 and hi2
  flat) and 78 h from the e2 step below (12–16/11). Real SEP onsets are kept: `gcr` rises up to 4 h before
  ch1 crosses its threshold.
- Robust std 1.89 of `gcr_z`: 1.13 from hour to hour (√1.28, shared counts) plus ~1.4 from slow GCR changes
  relative to the causal baseline; with a centred 7-day median it would be 1.25.
- ⚠️ ELECTRONS bin 2 steps up by ~+30% relative to e3–e7 from 10/11/2025 ~15 UTC to the end of the data
  (8 → 11 counts/min) → `gcr` +4%; after it an FD looks shallower on `gcr` (18/11: ch8 −7.4%, `gcr` −1.4%
  daily). Not masked yet.
- NASA, B1 on `gcr`, ±24 h: Impact 21/56 confirmed (37.5%) against ~10% by chance (p < 0.001); Minor Impact
  10% and Glancing Blow 13%, at chance level; groups with an Impact 12/32 against 13%; 15 of the 17 candidates
  near a prediction against 58% expected; 14 predictions undeterminable. ±12 h: Impact 19% against 5%.
  B1 on ch8: Impact 31% at ±24 h.
**Problems / doubts:**
- e2 in `gcr`: drop it (ch8 + e3–e7, ~8% more noise) or restart the baseline of `gcr` at the step? To decide
  together (channel choice, §2.4) and to ask the tutors (NOTES §1.3).
- The SEP response of hi2 relative to `gcr` changes a lot between events (~77 in January, ~16 in October):
  question for the tutors (NOTES §1.3).
- The candidates of 01/01 and 03/01 (baseline lag) confirm 7 predictions; the lags are not reliable while the
  onset comes from the 24 h centred mean.
- The 2026 list has an impact time 340 days after its CME (`2026-01-22T01:26:00-CME-001`), outside the scope.
**Next:** B1 threshold at a fixed false-alarm rate and onset refined on hourly data, then rerun script 05;
decision on e2; superposed epoch analysis; tutors' tables (PLAN phases 1–2).
**AI usage:** Claude (Claude Code): plotting function, analysis and change of `sep_gcr`, NASA
loader fix, tests, NOTES/README/PLAN updates.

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
