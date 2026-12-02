# PLAN — schedule by call

Simple index: *what* is due at each call. *How* → [`NOTES.md`](NOTES.md) (§ in brackets).
Tick `[x]` when done and write the details in [`LOGBOOK.md`](LOGBOOK.md).

**Key dates:** lab registration form 12 Nov · team of 3 by 18 Nov · calls 9 and 23 Nov, **next call Fri 4 Dec** (change of 24/11: no call on Mon 30 Nov; later dates fixed at each call) · models from 24 Nov (synthetic data, no need to wait for the quiz) · freeze Thu 10 Dec ·
**final submission Thu 17 Dec 2026, 16:00** (report PDF + link to the final GitHub commit).

**Scope:** all of Config 2 covered by the PSA data, from 01/12/2024 to 06/07/2026, the last day with only
`CONFIGURATION_ID` 2 (decision 21/11, replaces the 2025-only scope of 17/11; NOTES §1.4); data from
15/11/2024 only as warm-up of the baseline. Config 1 only as a possible extension (end of this file).

Suggested split (3 parallel tracks, rotate if needed):
**A** data & preprocessing · **B** labels, NASA matching & evaluation · **C** synthetic data & models.

---

### Phase 1 · until call Mon 23 Nov — data, preprocessing, first look
*(optional quick call Fri 13 Nov 17:00 if blocked)*
- [x] Repository + structure + notes (Gaia, 11/11)
- [x] Everyone: environment set up (conda env `radem-fd`), data local, PSA pipeline (`scripts/00_psa_to_interim.py` → `01_preprocess_psa.py`) runs; Windows fixes in phase 4 (README)
- [x] Read Cane 2000 + RADEM article + NOTES §2 (everyone)
- [x] A — EDA: gaps, count levels, noise vs resolution (§3, §4); configuration ids over the whole period → Config 2 extension (phase 2)
- [x] A — Preprocessing for 2025, PSA version (`scripts/01_preprocess_psa.py`): gaps, quality mask, SEP flag on hourly ch1–ch2, fixed `min_periods` of the baseline, all candidate channels (§1.4, §5)
- [x] A — PSA loader + checks (`scripts/00_psa_to_interim.py`): `CONFIGURATION_ID`, PSA PROTONS = CSV ch1–ch8 (except a corrupted day in the CSV), counts per channel (§2.3, §3, §5)
- [x] A — **Priority:** choose the GCR channels to combine (`scripts/03_channel_selection.py`, Gaia 18/11): **ch8 + ELECTRONS 2–7**, hourly noise 5.1% → 1.9% (final, 22/11: ch8 + e3–e7, 2.0%); hi2 only as SEP feature; e8/cu4/cu5 anomalous from 02/11/2025 (§2.3, §2.4)
- [x] B — Load the 2025 NASA list + tutors' tables: fix the `0205` date typo, groups of predictions (§3, §6.4). NASA part done (`io.load_nasa_predictions`, groups in `scripts/05_nasa_comparison.py`); tutors' tables done 21/11 (`src/radem_fd/tutors.py`, `scripts/08_tutor_tables.py` → `data/processed/`; they contain the labels: open them only after the blind quiz)
- [x] B — Reproduce Adel's plots on 2–3 events of 2025 (e.g. 02/06/2025 and the reference FDs): daily sums must match (§5 sanity checks). Done 21/11 (`notebooks/02_reproduce_tutor_plots.ipynb`, PSA hourly table): 123 of his 154 plots of 2025 identical, the other 31 all contain a day where his CSV differs from the PSA files (14/10, 12/07, gap edges); his baseline rule reconstructed (§3, §7 B0)
- [x] C — Synthetic injector: check it on quiet periods (§6.3). Done 22/11: injector v2 (wider shapes, SEP before the FD from real episodes, per-channel depth, flags recomputed with the real pipeline) chosen with `scripts/09_injector_study.py` (variant V5)
- [x] C — Injector on the channels of the combined channel (ch8 and electron part, own depth ratio) + hi2, ch1, ch2 (§6.3, 22/11)
- [x] Questions for the call (§1.3): collected in `TUTOR_QUESTIONS.md` (channel choice ch8 + e3–e7 and the e2 step, e8/cu4/cu5 anomaly, configuration ids, SEP response of hi2, label quiz)
- [x] Call 23 Nov done: slides shown; only the quiz questions were asked, the others are dropped; slow, possibly recurrent decreases (CIR-like) are not studied, as they are not caused by CMEs (TUTOR_QUESTIONS.md, NOTES §1.2b)

### Phase 2 · 23 Nov → call **Fri 4 Dec** — baselines, synthetic dataset, first models
*(change of 24/11: no call on Mon 30 Nov. The models start now: they are trained and tuned on synthetic data
only, so they do not wait for the quiz; the gold set is only their test. Model choices re-evaluated 24/11,
NOTES §7. Order of the C items = dependencies: dataset builder → B2 → M1 → checks.)*
- [x] A — Add the combined channel (`psa.gcr_combined`) to `scripts/01_preprocess_psa.py` as channel `gcr`: summed counts, baseline, x_rel, z (§5 step 11); per-channel masks for the stuck counters e8/cu4/cu5 (§2.3, §5 step 3); `preprocessing.aggregate` for 6 h / 1 day (§5 step 5)
- [x] A — Port `scripts/02_baseline_detection.py` to the PSA hourly table (`--channel`, 2025 only); it misses the Jan and Oct FDs because of the broad SEP flag (NOTES §2.5, §7)
- [x] A — Redefine the SEP flag as contamination of the GCR channels: three levels `sep_flag` (context) / `sep_gcr` / `sep_tail` (NOTES §2.5); B1 now finds the Jan, Feb, Jun and Oct FDs on `gcr`
- [x] A — Extend the pipeline to all of Config 2 (Claudia, 21/11): `CONFIGURATION_ID` check in `scripts/00_psa_to_interim.py` (Config 2 until 07/07/2026 17:39), NASA 2024 list −1 h fix, config `period`, baseline restart after the long gap accepted, masks for the electron-head anomalies of Mar–Apr 2026; rerun 00 → 01 → 02 → 05 and the quiz (§1.4)
- [ ] B — Gold set: quiz v1 built (`scripts/06_label_quiz.py`, now v1.3, 28 panels; tutors accepted on 23 Nov); automatic collection of the answers (Apps Script + Google Sheet, CSV as fallback). Still open: independent labelling by the 3 students + tutors, consensus, blind (RADEM data only; compare with Adel afterwards) (§6.3). Target: answers collected by Fri 4 Dec, consensus right after the call. **01/12:** answers of the 3 tutors (v1.3 only) collected and merged (`scripts/18_gold_set.py`: 26 events, 4 certain / 8 probable / 14 uncertain, low agreement); still open: our own labelling (3 students), discussion of events 2, 3, 7 (onset spread). Consensus and comparison code ready 01/12 (`scripts/18_gold_set.py`, `scripts/19_gold_comparison.py`, NOTES §6.3 "Aggregation")
- [ ] B — Evaluation code: event metrics; NASA matching many-to-one on groups, with `undeterminable` status and null rate from random times; superposed epoch analysis with medians and SEPs masked (§6.4, §8). Matching, `undeterminable` and null rate done (`scripts/05_nasa_comparison.py`); still to do: superposed epoch analysis, and recall vs depth / false alarms per month at a common false-alarm rate on the synthetic blocks (§7.4)
- [ ] A — Baselines B0 (literal + gaps handled) and B1 (threshold at a fixed false-alarm rate); multi-channel coherence with the PSA channels (§7). B0 done 21/11 (`src/radem_fd/baseline_b0.py`, config `b0`); B0 catalogues and NASA comparison done 22/11 (Impact 7/77 for both B0 versions, B1 25/78). B0 and B1 thresholds on the null data done 30/11 (`scripts/14_null_thresholds.py`, NOTES §7.4: consistent with the mirror ones, kept); **calibrated thresholds in the config since 30/11** (`detection`: B1 `gcr` −3.5 %, ch8 −4.75 %; `b0.threshold` −2 %), B1 `gcr` catalogue 17 candidates (was 23 at −3 %). Label-free cross-check done 27/11 (mirror test, `scripts/11_threshold_calibration.py`), rerun on all of Config 2 on 29/11: at 0.5 false alarms per month B0 ch8 −2 %, B1 `gcr` −3.5 % (today's −3 % lies between 0.5 and 1 per month)
- [x] C — **Dataset builder** (NOTES §6.3 "Dataset builder"): done 24/11 on branch `gaia/dataset-builder` (`src/radem_fd/dataset.py`, `scripts/10_build_dataset.py`, config `dataset`, 16 tests; reviewed 24/11: warm-up 43 d). **No train/val/test split (decision 24/11):** months in 5 cross-validation folds balanced by usable host hours, real test = gold set. `data/processed/synthetic_v2/` (12,000 windows: 50 % FD / 25 % SEP-only / 25 % plain); B1 check matches V5 (0.70 above 5 %). Labels derived at loading (`dataset.load(dir, folds=[...])`). To redo with the new SEP flags (30/11) and B2 at T > 6 as ignore labels (`labels_only: true`, config ready 30/11, NOTES §6.3), and after the quiz (`--gold`)
- [ ] A/C — **B2 (target Sun 29 Nov):** Poisson likelihood-ratio matched-filter bank with a local background on ch8 + electron part, masked hours weight 0, score series + peak picking; replaces `detection.template_matching` (§7 B2). Detection-limit curves B1 vs B2 at the same false-alarm rate (§6.3, §7.4). **Phase 1 done 27/11** (Paolo, branch `paolo/b2-calibration`): `detection.matched_filter_scan` / `matched_filter_bank` / `b2_candidates`, one channel per run, 12 templates, window 72 h / 168 h, 7 tests; first recall curves vs B0 / B1 at the same false-alarm rate with the mirror test (§7.4: B2 `gcr` best, but more SEP-sensitive). **Phase 2 and catalogue done 29/11:** `detection.poisson_fd_fit` (Poisson fit of the onset, §7 B2), `scripts/12_b2_catalogue.py` (18 candidates on `gcr`, NASA Impact 17/79), figures `scripts/04_plot_candidates.py --detector B2`; variants compared at the same false-alarm rate (`scripts/13_b2_variants.py`): bank reduced to 9 templates (no 100 h main phase), fallback reference of the SEP flags after long gaps; shape filter, `sep_flag` mask, quadratic background and a longer `sep_gcr` rejected (NOTES §2.5, §7). ch8 and electron part with the same template + coherence z done 30/11 (well calibrated, all real candidates coherent; no gain as a veto: kept as columns and M1 features, NOTES §7). Low-threshold catalogue for the dataset builder done 30/11 (T > 6, 31 candidates, ignore labels only: as host exclusions they would halve the negative windows, NOTES §6.3). Thresholds on the null data done 30/11 (`scripts/14_null_thresholds.py`): consistent with the mirror ones, which are kept (config `detection.b2`: T 9.5 on `gcr`, 4.5 on ch8); B2 beats B1 with every estimate, but the recall per depth bin moves by up to 0.16 between two samples of 600 injections → pairwise comparisons, more injections for the report (NOTES §7.4). Open: which false-alarm estimate for M1 / M2 (proposal: mirror test for every detector)
- [x] C — **M1 hard negatives (01/12):** mirror windows in the builder (`synthetic_v3`, 15 %, NOTES §6.3) after M1 v1 flagged real non-FD decreases (drop features dominant); rerun 10 → 15 → 16 → 20 → 19 / 21 as `m1_v2`, compare with `m1_v1` (kept). Done 01/12: synthetic recall at 0.5 / month 0.22 → 0.45 (3–5 %), = B2; gold and NASA unchanged within the noise; top false alarms still on B2 T > 6 dips (LOGBOOK 01/12)
- [ ] C — **M1 (target Wed 2 Dec):** *01/12: features, training (`m1_v1`, `m1_v2` with mirror windows), real catalogue and comparison done; still open: B2 score / amplitudes / coherence z as features (`features.b2_columns`, code to compute them per window), ablations (B2 alone, without SEP features), full run of `scripts/17_m1_hyperparams.py` on the final model.* Features of §7.2 (rewrite `features.window_features`: multichannel, local level, B2 scores, SEP context, NaN allowed) + HistGradientBoosting with group k-fold on the 5 folds (out-of-fold scores, threshold on the out-of-fold null data, §7.1, §7.4; 30/11: proposal to use the mirror test instead, the null estimate with `near_real` from B1 ∪ B2 favours M1); recall vs depth split by SEP before / slow / two-step vs B1, B2; ablations B2 score alone and M1 without SEP features (§7, §7.4) Features done 25/11 (`features.py`, `scripts/15_m1_features.py`, check of every feature, NOTES §7.2 "Implementation 25/11"); training script `scripts/16_train_m1.py` written and tested on simulated data, not yet run on the real dataset (branch `claudia/m1-features`, LOGBOOK 25/11 → Next)
- [ ] C — Injector realism check with the M1 features: classifier real vs synthetic windows, AUC ≈ 0.5 = no visible difference (moved here from phase 3, §6.3)
- [x] A — First runs of B2 and M1 on the real series → candidate catalogues → `scripts/05_nasa_comparison.py`. Done 01/12: B2 `gcr` (T 9.5, 18 candidates), M1 from the cross-fitted scores (`scripts/20_m1_catalogue.py`, 0.5 / 1 per month and same number of candidates as B1 / B2), NASA for all; one table `scripts/21_summary_table.py`
- [ ] A — Figures of the top M1 candidates (`scripts/04_plot_candidates.py` has B1 / B2 only)
- [ ] B/C — *(optional before the call)* M2 started: crop loader (14 days, masks as channels), small fully convolutional 1D CNN, first training on CPU (§7, §7.1); `torch` in `requirements.txt`
- [ ] For the call of Fri 4 Dec: table B0/B1/B2/M1 from the cross-validation on the synthetic data (out-of-fold recall vs depth at the same false-alarm rate), first real-data catalogues of B2 and M1 with their NASA comparison, gold-set status; fix the date of the next call; go / no-go for the extensions (with this schedule, most likely no-go)

### Phase 3 · 4 Dec → freeze **Thu 10 Dec** — M2, real-data evaluation, final pipeline
*(next call: date to be fixed on 4 Dec)*
- [ ] C — M2 trained by cross-validation (2 folds for the decision); **go / no-go Tue 8 Dec**: kept only if it beats M1 at the same false-alarm rate; otherwise it stays in the report as a negative result (§7)
- [ ] B — Once the gold set exists: recall on the gold set (certain / uncertain separately) and precision@k for B0–M2, bootstrap CIs (§6.3, §8) — *recall per level, precision agreed / minority / none and bootstrap CIs done 01/12 (`scripts/19_gold_comparison.py`, `21_summary_table.py`); gold events still to add to the builder as ignore labels (`labels_only`) + retrain, and `scripts/10_build_dataset.py --gold` should only check (today it rebuilds the dataset); 98 % of the windows are within 14 d of a gold event, so cross-fitting (done) instead of host exclusion;* B1 recall vs depth on real FDs vs V5 synthetic FDs (check only, never tune the injector on it)
- [ ] A — Error analysis on real data: top false positives / negatives, tag "possible CIR" (no SEP, slow main phase) (§7, §7.3)
- [ ] C — Onset refinement: Poisson fit of the parametric profile on the candidates of the chosen detector → onset ± uncertainty (§6.4)
- [ ] B — Final run on the whole scope (01/12/2024 → 06/07/2026) → FD catalogue + NASA matching table v1 (±24 h main, ±12 h), lag distribution, graded validation (§1.4, §6.4)
- [ ] All — Choose the final pipeline from the cross-validation (comparison table B0–M2, §7.4, §8), retrain it on all folds, then test it on the gold set; report outline + list of figures (§9)
- [ ] Freeze experiments Thu 10 Dec (only fixes afterwards)

### Phase 4 · 10 Dec → **Thu 17 Dec 16:00** — final results, report, submission
- [ ] Final tables/figures with bootstrap CIs (§8): synthetic numbers out-of-fold, real performance on the gold set (never used for tuning)
- [ ] Report draft complete, incl. ethics section and AI-usage appendix (§9); send it to the tutors by Mon 14 Dec (or before the call of that week)
- [ ] README reproducibility: run everything from a clean clone
  - `environment.yml`: fix the pytest crash on a fresh install (`platformdirs` plugin not found: pin a working `platformdirs` or add `variables: {PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"}`); check it installs on Windows and Linux
  - `requirements.txt`: exact versions exported from the working environment (course: "including version numbers")
  - PSA data: download script (`scripts/download_psa.py`, standard library only, COSMOS account since Nov 2026) or step-by-step instructions that work on Windows too (course: "ideally automatic download scripts"); say that `00_psa_to_interim.py` needs `RADEM_data.csv` unless `--no-compare`
  - `pytest -q` passes on Windows and Linux
- [ ] Integrate tutors' feedback
- [ ] Proofreading (external person), page limit, figure labels
- [ ] Final commit + link `.../tree/<commit-hash>`; submit on mlcourse.epfl.ch (target: 16 Dec evening)

---

### Extensions · only if the main pipeline is finished (decision at the call of 4 Dec; with the compressed schedule most likely no-go)
- [ ] Config 2 before 15/11/2024 (Jul–Nov 2024, extra quiet data for the injection): not downloaded yet; the rest of Config 2 is now in the main scope (phase 2)
- [ ] Config 1 (30/08/2023 → 04/07/2024): configuration masks and normalisation (NOTES §1.4, §5 steps 3, 4, 6), then rerun detection and NASA matching
