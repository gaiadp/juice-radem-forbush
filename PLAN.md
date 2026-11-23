# PLAN — schedule by call

Simple index: *what* is due at each call. *How* → [`NOTES.md`](NOTES.md) (§ in brackets).
Tick `[x]` when done and write the details in [`LOGBOOK.md`](LOGBOOK.md).

**Key dates:** lab registration form 12 Nov · team of 3 by 18 Nov · calls every Monday from 23 Nov ·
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

### Phase 2 · 23 Nov → call Mon 30 Nov — baselines and evaluation framework
- [ ] B — Gold set: quiz v1 built (`scripts/06_label_quiz.py`, branch `claudia/label-quiz`, tutors accepted on 23 Nov to do it; regenerated on the new scope on 21/11, 28 panels); still open: independent labelling by the 3 students + tutors, consensus, blind (RADEM data only, before running models; compare with Adel afterwards) (§6.3)
- [ ] B — Gold set: quiz v1 built (`scripts/06_label_quiz.py`, branch `claudia/label-quiz`, tutor review 23 Nov; regenerated on the new scope on 21/11, 28 panels); still open: independent labelling by the 3 students + tutors, consensus, blind (RADEM data only, before running models; compare with Adel afterwards) (§6.3); automatic collection of the answers prepared 23/11 (Apps Script + Google Sheet, CSV as fallback), applied 23/11 on top of Claudia's changes, active when the quiz is regenerated with `collector_url` in config/local.yaml
- [ ] B — Evaluation code: event metrics; NASA matching many-to-one on groups, with `undeterminable` status and null rate from random times; superposed epoch analysis with medians and SEPs masked (§6.4, §8). Matching, `undeterminable` and null rate done (`scripts/05_nasa_comparison.py`); superposed epoch analysis to do
- [x] A — Add the combined channel (`psa.gcr_combined`) to `scripts/01_preprocess_psa.py` as channel `gcr`: summed counts, baseline, x_rel, z (§5 step 11); per-channel masks for the stuck counters e8/cu4/cu5 (§2.3, §5 step 3); `preprocessing.aggregate` for 6 h / 1 day (§5 step 5)
- [x] A — Port `scripts/02_baseline_detection.py` to the PSA hourly table (`--channel`, 2025 only); it misses the Jan and Oct FDs because of the broad SEP flag (NOTES §2.5, §7)
- [x] A — Redefine the SEP flag as contamination of the GCR channels: three levels `sep_flag` (context) / `sep_gcr` / `sep_tail` (NOTES §2.5); B1 now finds the Jan, Feb, Jun and Oct FDs on `gcr`
- [x] A — Extend the pipeline to all of Config 2 (Claudia, 21/11): `CONFIGURATION_ID` check in `scripts/00_psa_to_interim.py` (Config 2 until 07/07/2026 17:39), NASA 2024 list −1 h fix, config `period`, baseline restart after the long gap accepted, masks for the electron-head anomalies of Mar–Apr 2026; rerun 00 → 01 → 02 → 05 and the quiz (§1.4)
- [ ] A — Baselines B0 (literal + gaps handled) and B1 (threshold at a fixed false-alarm rate); multi-channel coherence with the PSA channels (§7). B0 done 21/11 (`src/radem_fd/baseline_b0.py`, config `b0`); its threshold (−5%, provisional) to calibrate at the same false-alarm rate as B1; B0 catalogues saved 22/11 (`results/tables/candidates_B0_{gaps,literal}_ch8.csv`): NASA comparison done 22/11 (Impact 7/77 for both B0 versions, B1 25/78)
- [ ] C — Template matching + Poisson fit B2, onset refinement (§6.4, §7)
- [ ] C — Synthetic dataset v1 + hard negatives (time-block splits, ±14 d buffer around gold-set events), detection-limit curve for B1/B2 (§6.3); dataset builder on top of `synthetic.inject_v2` + `rederive`: month-block split of the hosts before injecting, negatives = plain windows + SEP-only (±7 d from every B1 candidate), events < 2 % depth labelled "ignore"
- [ ] For the call: first baseline results vs gold set and NASA

### Phase 3 · 30 Nov → call Mon 7 Dec — ML models
- [ ] C — M1 (gradient boosting on features) trained on synthetic (§7.2)
- [ ] C — Injector realism check (cheap, with the M1 features): classifier real vs synthetic windows (AUC ≈ 0.5 = no visible difference) (§6.3)
- [ ] B — Once the gold set exists: B1 recall vs depth on real FDs vs on V5 synthetic FDs (bootstrap CIs; check only, never tune the injector on it) (§6.3)
- [ ] C — M2 (1D CNN) if M1 works (§7)
- [ ] A — Error analysis on real data: top false positives / negatives (§7.3)
- [ ] B — Full run on 2025 → FD catalogue + NASA matching table v1, ±24 h main tolerance (§1.4, §6.4)
- [ ] All — Report outline + list of figures (§9)
- [ ] For the call: comparison table B0–M2, choose the final pipeline; go / no-go for Config 1

### Phase 4 · 7 Dec → call Mon 14 Dec — final results and report draft
- [ ] Freeze experiments by ~10 Dec (only fixes afterwards)
- [ ] Final tables/figures with bootstrap CIs (§8)
- [ ] Report draft complete, incl. ethics section and AI-usage appendix (§9)
- [ ] README reproducibility: run everything from a clean clone
  - `environment.yml`: fix the pytest crash on a fresh install (`platformdirs` plugin not found: pin a working `platformdirs` or add `variables: {PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"}`); check it installs on Windows and Linux
  - `requirements.txt`: exact versions exported from the working environment (course: "including version numbers")
  - PSA data: download script (`scripts/download_psa.py`, standard library only, COSMOS account since Nov 2026) or step-by-step instructions that work on Windows too (course: "ideally automatic download scripts"); say that `00_psa_to_interim.py` needs `RADEM_data.csv` unless `--no-compare`
  - `pytest -q` passes on Windows and Linux
- [ ] For the call: send the draft report to the tutors before the call

### Phase 5 · 14 Dec → **Thu 17 Dec 16:00** — submission
- [ ] Integrate tutors' feedback
- [ ] Proofreading (external person), page limit, figure labels
- [ ] Final commit + link `.../tree/<commit-hash>`; submit on mlcourse.epfl.ch (target: 16 Dec evening)

---

### Extensions · only if the 2025 pipeline is finished (decision at the call of 7 Dec)
- [ ] Config 2 before 15/11/2024 (Jul–Nov 2024, extra quiet data for the injection): not downloaded yet; the rest of Config 2 is now in the main scope (phase 2)
- [ ] Config 1 (30/08/2023 → 04/07/2024): configuration masks and normalisation (NOTES §1.4, §5 steps 3, 4, 6), then rerun detection and NASA matching
