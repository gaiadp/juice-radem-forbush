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

## 2026-11-25 — Claudia — M1: window features and training script (branch `claudia/m1-features`)
**Done:**
- `src/radem_fd/features.py` rewritten (NOTES §7.2, "Implementation 25/11"): 38 features at any anchor hour, relative to the pre-anchor level, gap / `sep_gcr` hours left out (NaN, never 0), B2 columns pluggable from the config (`features.b2_columns`, `b2_score_col`). Windows laid end to end with 168 empty hours → vectorised, ~3 s per fold, a window never sees another one. Old `make_windows` / `label_windows` removed (unused; the first dropped every window with a NaN).
- `scripts/11_m1_features.py`: features at every usable hour of the 5 folds (`train` = training sample: all positives, one negative every 3 h, no ignore anchors) and of the null data → `data/processed/synthetic_v2/m1_features_v1/`; check of every feature alone (AUC per fold, AUC vs SEP-only windows, NaN rates) → `results/tables/m1_feature_check.csv`, `results/figures/m1_feature_hist.png`.
- `src/radem_fd/models.py` + `scripts/12_train_m1.py`: HistGradientBoosting (config `m1`), group k-fold on the 5 folds, out-of-fold scores at every hour of the held-out windows and null hours, AP train / held-out, permutation importance per feature and per family, figure of example score series. `coh_sig24/48` excluded from the inputs (below).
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
**Next:** (needs `data/processed/synthetic_v2/`, else `python scripts/10_build_dataset.py`, ~5 min)
1. `pytest -q tests/test_features.py tests/test_models.py` → 18 passed.
2. `python scripts/11_m1_features.py` (rerun: the files now hold every hour + `train`; the check table must equal the one of 25/11).
3. `python scripts/12_train_m1.py --folds 0`, then all folds: AP train vs held-out (overfitting?), importance, `results/figures/m1_score_examples.png` (plateau before the onset?).
4. Common evaluation (with Paolo) → table B0/B1/B2/M1 for the call of Fri 4 Dec; B2 columns into M1 when available.
**AI usage:** Claude: wrote the feature / model code, scripts 11–12 and the tests, explained the check results, ran data checks on the outputs, drafted this entry and the NOTES/PLAN updates.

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
