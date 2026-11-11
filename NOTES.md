# NOTES — method, decisions and practical tips

The reference document for **how** and **what** to do. [`PLAN.md`](PLAN.md) only says *when*;
[`LOGBOOK.md`](LOGBOOK.md) says *what has been done*. Update this file when a decision is taken
(write the date and the source, e.g. "call 23/11").

Contents
1. [Project goal and tutors' decisions](#1-project-goal-and-tutors-decisions)
2. [Physics recap](#2-physics-recap)
3. [Data inventory](#3-data-inventory)
4. [Data difficulties](#4-data-difficulties)
5. [Preprocessing pipeline](#5-preprocessing-pipeline)
6. [The label problem (core of the project)](#6-the-label-problem-core-of-the-project)
7. [Detectors and models](#7-detectors-and-models)
8. [Evaluation](#8-evaluation)
9. [Report, ethics, AI usage](#9-report-ethics-ai-usage)
10. [Working conventions](#10-working-conventions)

---

## 1. Project goal and tutors' decisions

### 1.1 Goal
- **Main goal (tutors):** evaluate the NASA-simulated CMEs (WSA-ENLIL+Cone, DONKI) by flagging
  which predicted arrivals at JUICE correspond to a Forbush decrease (FD) in RADEM.
- **Secondary goal:** give the FD date/onset time and the **time lag** between the prediction and
  the observed decrease, so that NASA can improve its model.
- NASA itself does not know whether its predictions are right. A prediction **does not**
  necessarily produce a decrease in the data.

**Concrete deliverables we aim at**
1. A catalogue of FDs detected in RADEM (onset time ± uncertainty, depth, quality flag).
2. A matching table NASA prediction ↔ FD (`confirmed` / `not observed` / `undeterminable`).
3. Statistics: fraction confirmed per impact type, lag distribution (bias, MAE, std).
4. The detection limit of our method (minimum detectable depth), from synthetic data.
5. A clear comparison with baselines (tutors' method, simple threshold) → this is what the
   course grades ("improvement over baseline, measured fairly").

### 1.2 Answers from the call of 9 Nov 2026 (Marco, Beatrice, Olivier, Adel)
| Topic | Decision |
|---|---|
| Raw counts vs fluxes | **Raw counts only** (the archive only has raw data). |
| Channels | Use more channels: proton ch8 for the GCR decrease; ch1–ch2 for SEP context; **the 2 heavy-ion channels, especially the larger one** (to be obtained, see 1.3). |
| Configuration changes | Tutors shifted the dataset by a mean/minimum value; anything else is fine, we only care about relative variations. Not an issue if we study only 2025. |
| Data source | Official: **ESA PSA** (browse plots, then download what is needed). **AMDA** for quick plots (they like external feedback on it). The tutors already sent us the data. |
| Ground truth | No confirmed list. Past work = a qualitative catalogue of possible FDs, cross-checked with NASA (see §3). |
| NASA lists | Mainly **2025**; 2024 has few predictions; 2023 not available; they will ask for 2026. Some events are replicated. |
| Time tolerance | Start with **±6 h**, then enlarge to **±24 h**. Literature: models predict arrival times with mean absolute error ~13 h and std 15–20 h (best performers: bias −1 h, MAE 13 h, std 15 h). ±24 h is conservative and a good start. |
| Impact type | Arrival time matters more than the type. **Minor Impact and Glancing Blow = CME hitting on the side → weaker effect expected.** Useful to separate *Impact* from *Minor + Glancing*. |
| Strategy | Start from the **most obvious CMEs** that certainly have an impact. First **reproduce Adel's plots** to check the data. |
| Next calls | Mon 23 Nov, then weekly on Mondays. Optional quick call Fri 13 Nov 17:00. |

### 1.3 Open questions (ask by email or at the next call)
- [ ] Which are exactly the **2 heavy-ion channels**? `RADEM_data.csv` only has the 8 proton
      channels: we need to download them (PSA/AMDA) or ask for them.
- [ ] Real energies of the channels in **configurations C3 and C4** (EAICD v1.0 only covers C1, C2), and exact dates of C3/C4.
- [ ] Are the timestamps UTC? Are missing minutes real gaps (they are missing rows in the CSV)?
- [ ] Can we use the tutors' table (Yes/Maybe/No) and the backward catalogue as test labels? What does "Unevaluated" mean?
- [ ] NASA predictions for 2026 (we have a 2026 csv: is it complete?) and 2023–2024.
- [ ] Can they confirm a few "sure" FDs to use as anchor events (e.g. 24/03/2024, the big dip of 2024)?
- [ ] What output format is most useful for them (table like Adel's? per-event plots?).

---

## 2. Physics recap

### 2.1 The signal
- An FD is a decrease of the **galactic cosmic rays (GCR)** caused by the passage of a CME
  (magnetic bubble that shields GCR coming from outside the Solar System).
- Typical shape (Cane 2000): **fast decrease** (minimum in < 1 day), **slow recovery** (~1 week,
  up to 2 weeks), depth of a few % up to ~20%, sometimes in **two steps** (shock, then ejecta).
- Reference example: CME of **24/03/2024 18:00** (slide 11).

### 2.2 From Cane (2000)
**Types of CME-related decreases (Fig. 4)**
- **Shock + ejecta** (path A): two-step decrease. 1st step at shock arrival (the turbulent,
  compressed *sheath* deflects the GCR), 2nd step when entering the ejecta (closed field lines, GCR enter with difficulty). Slow recovery afterwards.
- **Shock only** (path B, crossing the flank of the shock without touching the ejecta): single, more gradual, usually smaller decrease. **Do not exclude it**: still a CME-driven FD.
- **Ejecta only** (slow CME without shock): short decrease, only while the ejecta passes, often small.
- Mapping to NASA types (hypothesis, consistent with the tutors' answer): *Impact* ≈ path A
  (most visible); *Glancing Blow* ≈ path B (small single decrease or nothing); *Minor Impact* = weak/slow CME.

**Indicative threshold**: >80% of short decreases deeper than **4%** are two-step (Cane et al. 1996).
The 4% refers to neutron monitors (few GV); at RADEM's lower rigidity FDs are deeper, so the threshold must be recalibrated. Depth is smaller with daily averages than with hourly ones.

**FD vs recurrent decrease (corotating streams / CIR) using energetic particles**
- Energetic particles together with the GCR decrease → shock driven by a CME (even seen only on the flank). Corotating streams **do not produce particle increases above a few MeV** at 1 AU (in Fig. 5 the increase stays < 20 MeV and peaks days after the shock), while for CMEs it arrives **within a few hours** of the shock.
- Particles **above ~50 MeV** with the decrease → the CME left the Sun with a flare.
- **For RADEM:** the low-energy bins (ch1 ~5 MeV, up to ~60 MeV) help separate FD from CIR. An increase in those channels shortly before the drop in ch8 points to a CME.
- CIR decreases recur every **~27 days** (solar rotation, as seen from JUICE's position): check the autocorrelation.

**General FD characteristics (§3.2)**
- **Depth:** largest FDs reach 10–25% in neutron monitors; at the lower rigidities seen by spacecraft they are larger (IMP 8, ~2 GV: about ×2).
- **Rigidity dependence:** depth ∝ P^−γ, γ ≈ 0.4–1.2 (lower energy → deeper decrease).
- **Precursor increase:** many FDs show an increase just before the drop (reflection/acceleration at the shock).
- **Recovery:** exponential, mean ~5 days (range 3–10 days).
- **Frequency:** more frequent near solar maximum (we are close to it); ~0.1 CME/day at Earth (~36/yr); < 10 FDs > 10% per cycle. Many small "Forbush effects" are due to corotating streams. Near 1:1 correspondence between LASCO CMEs and IMP 8 cosmic-ray depressions → decreases are a reliable CME signature.

### 2.3 RADEM channel energies (EAICD, Annex A and B)
**Warning:** the "theoretical" proton channels (4–7, 7–12.5, …, 80–125, >125 MeV, which are also
the column names of `RADEM_data.csv`) are design estimates (EAICD §3.3). Real sensitivities depend
on the configuration. **ch8 is NOT ">125 MeV".**

Periods (Annex A): **Config 1** 30/08/2023 → 09/07/2024 (interruptions: switch-off 04–06/03/2024,
test 30/04/2024, calibration 20–27/05/2024); **Config 2** from 09/07/2024. EAICD v1.0 (July 2025)
does not cover C3 and C4 (2026).

| PROTONS bin | Config 1: protons | Config 2: protons | Config 2: other |
|---|---|---|---|
| 1 | >5.2 MeV | 5.7–8.9 & >70 MeV | electrons >20 MeV |
| 2 | >8.43 | 8.9–14.2 & 80–173 | |
| 3 | >14.3 | 14.7–22.7 | |
| 4 | >22.6 | 22.7–31.5 | |
| 5 | >36.3 | 37.5–45.0 | |
| 6 | >57.4 | 58.0–70.0 | |
| 7 | >68.0 | 70.0–78.0 | |
| 8 | >68.0 | **>56.0 (integral)** | electrons >10 MeV, alpha >100 MeV |

- **Config 1:** all channels integral (">threshold") and also sensitive to electrons; all overlap.
- **Config 2:** bins 3–7 differential and narrow (5–78 MeV); bin 8 is the only integral high-energy proton channel. RADEM points anti-sunward.
- Other channels that in Config 2 see high-energy protons, i.e. GCR: ELECTRONS 1–8 (protons >45–70 MeV), DD (>40–50 MeV), CUSTOM 4–5 (>70 MeV). CUSTOM 7 = sum of all PROTONS.
- Count uncertainty: √N (EAICD §6.1.1.1).

### 2.4 Rigidity dependence — how to use it
A real FD lowers **all** GCR-dominated channels **together**, deeper at lower rigidity.
1. **Cross-channel coherence features:** relative drop `A_i` per GCR channel, ratios, slope of `log A_i` vs `log P_i` (≈ −γ), correlation between channels in the window. FD: all drop; SEP: channels **increase**, much more at low energy; noise: uncorrelated.
2. **Combine channels to reduce noise** (probably the most useful): weighted sum / multichannel matched filter of the GCR channels (ch8 + heavy-ion + ELECTRONS / CUSTOM 4–5 / DD if available). Different detector heads → largely independent counts → less Poisson noise. Exclude SEP periods.
3. **Synthetic data:** scale the drop in each channel as P_i^−γ, γ random in [0.4, 1.2].
4. *(Optional, later)* physics penalty in the loss if the detected energy dependence is unphysical.

**Caveats:** little rigidity leverage inside RADEM (GCR channels have thresholds ~40–70 MeV, effective rigidity dominated by the GCR spectrum peaking at hundreds of MeV → small differences between channels). Bins 3–7 in C2 (< 78 MeV) count few GCR: SEP channels, noisy for FDs. Config 1: all channels contaminated by electrons. Cross-channel features must be computed **per configuration**. **First check:** on 2–3 clear FDs in Config 2, measure the drop in each GCR channel.

---

## 3. Data inventory
(Gaia's copy is in `../Materiale/`; layout for the repo in `data/README.md`.)

| File | Content | Notes |
|---|---|---|
| `RADEM_data.csv` (92 MB) | Minute raw counts, proton ch1–ch8, **16/04/2023 → 31/03/2026** | 1.32 M rows; missing minutes = missing rows; header with theoretical energies. **No heavy-ion / electron channels.** |
| `Juice_impacts_2024…csv` | 25 NASA predictions (Nov–Dec 2024) | `;` separator, `dd/mm/yyyy HH:MM` |
| `Juice_impacts_2025…xlsx` | NASA predictions 2025 (main list) | needs `openpyxl` |
| `Juice_impacts_2026…csv` | 115 NASA predictions 2026 | `,` separator, ISO + `Z`; RADEM data stop on 31/03/2026 |
| `raw_lists_tutors/` | older/raw versions of the NASA lists (2020–2026) | for reference |
| `matching_date_collection_html_links_correctedv3.xlsx` | Adel's table, 273 predictions → **5 Yes, 26 Maybe, 190 No, 52 Unevaluated**; FB date, time lag, comment, html plot | impact types: 178 Glancing Blow, 61 Impact, 34 Minor Impact |
| `html_matching_adel/*.html` (1.2 GB) | Adel's interactive plots per predicted date | for visual comparison |
| `possible forbush_noJuno.xlsx` | Backward catalogue: ~25 candidate FDs (Nov 2024 → 2025) with **certainty** (2 high, ~9 medium, 14 low), strength (20 "<10%", 3 ">10%"), comments ("with SEP", "1 day delay", "repeat"), CME parameters | our best "expert labels" |
| `MLproject-JUICE-RADEM-9-Nov-2026.pptx`, `RADEM_CME_Student_Project_Brief 1.docx` | slides of the call, project brief | |
| `Articoli/` | Cane 2000, FD classification, CME arrival forecasting, RADEM EAICD, RADEM article | |

**First numbers measured (11/11, `scripts/01_preprocess.py`)**
- Minute coverage of the grid: **83.7%** (gaps!).
- **ch8 ≈ 480 counts/h in C1, ≈ 380 counts/h in C2** (median). ⚠️ Much lower than the ~8000/h
  assumed in the earlier notes → Poisson noise: **~5% per hour, ~2% per 6 h, ~1% per day.**
  A 3σ detection needs a drop of ~15% (1 h), ~6% (6 h), ~3% (1 day). This is why the tutors used
  daily sums, and why template fitting / combining channels matters (§7).
- ch1: ~285 counts/h in C1 → ~33 counts/h in C2 (channel becomes differential).
- At the C1→C2 change (09/07/2024) x_rel shows an artificial −70%: mask ±1 day around configuration changes.
- 24/03/2024 event: x_rel ≈ +10% on 23–24/03 (precursor / SEP contamination of ch8), then ≈ −7% on 25–26/03 → consistent with the tutors' comment "increase before but clear decrease afterwards".

---

## 4. Data difficulties
1. **Poisson noise** (see numbers above): relative noise 1/√N. Time resolution is a trade-off between noise and precision on the onset.
2. **Configuration changes** (C2 July 2024, C3, C4 in 2026): sharp level jumps without physical origin.
3. **Gaps and calibration periods** to exclude (CAVEATS in the readme, Annex A).
4. **SEP:** strong peaks, often right before the FD (particles accelerated by the shock of the same CME): they hide the onset and bias the baseline. They also contaminate ch8 (it is integral).
5. **Slow variations:** solar cycle, JUICE's distance from the Sun (flybys!), recurrent 27-day decreases (CIR) with a shape similar to an FD.
6. **Scarce and imprecise labels:** NASA list = predictions, not observations (error of many hours; a predicted impact does not guarantee an FD). Rare events → strong class imbalance.
7. **Overlapping events:** several CMEs predicted within a few days (same predicted time for several activity_id) → one FD may correspond to several predictions, and recoveries overlap.

---

## 5. Preprocessing pipeline
Implemented in `src/radem_fd/preprocessing.py`, run by `scripts/01_preprocess.py`. Parameters in `config/default.yaml`.

1. **Load & clean:** parse UTC times, sort, drop duplicate timestamps, rename `ch1..ch8`.
2. **Regular minute grid:** missing minutes → **NaN, never 0** (a 0 would look like a huge decrease).
3. **Exclusions:** calibration/test/switch-off periods → NaN. Also mask ±1 day around each configuration change (TODO).
4. **Configuration id** per timestamp (C1, C2, C3, C4). Never compute anything (baseline, normalisation, features) across a configuration change.
5. **Resampling by SUMMING counts** (not averaging rates) over 1 h (storage), 6 h and 1 day (detection). Keep `n_valid` minutes per bin; bins with coverage < 80% → NaN; rate = counts / n_valid; error = √counts / n_valid.
6. **Configuration normalisation:** divide each configuration by its median over a quiet period (multiplicative, since an FD is a relative effect). Tutors used an additive shift: compare both quickly, keep the simplest that removes the jump. The detrending of step 8 removes the jump anyway if the baseline is computed per configuration.
7. **SEP flag:** robust z-score (rolling median + MAD) on ch1/ch2 > 5σ (cf. Fig. 36 of the RADEM article). Use it (a) to exclude points from the baseline, (b) as a feature, (c) to mark "undeterminable" predictions. TODO: also use the ch1/ch8 ratio (an SEP raises low energies much more).
8. **Baseline & detrending (key step):** `B(t)` = rolling **median** of the **previous** 14 days (try 7–27), excluding SEP-flagged points, computed within each configuration. `x_rel = C/B − 1`.
   - Median: robust to SEP peaks. **Causal** (past only): a centred window would include the FD itself and its 1–2-week recovery → baseline pulled down → depth underestimated.
   - Removes the slow trend (solar cycle, distance) and configuration jumps.
   - Watch out: if a previous FD is still recovering, the baseline is too low (overlapping events) → flag events closer than ~10 days.
9. **Poisson z-score:** `z = (C − B·n)/√(B·n)` → significance independent of the resolution and of the count level (C1 vs C2).
10. **Optional:** Anscombe `2√(C + 3/8)` (Poisson → ~Gaussian, constant variance), useful as input to the CNN. Smoothing (moving average / Savitzky-Golay) **only for visualisation and threshold baselines**: it smears the sharp onset.
11. **Combined GCR channel** when we have the heavy-ion channel(s): sum of counts of channels with coherent FD response (check first, §2.4).

**Sanity checks to do:** reproduce Adel's 3-panel plots (ch1–2 / ch8 / % deviation) for 24/03/2024 and some "Yes"/"Maybe" events; compare with AMDA quick-looks; distribution of x_rel in quiet periods should be ≈ Gaussian with σ ≈ 1/√N.

---

## 6. The label problem (core of the project)

### 6.1 What we have
| Source | What it really is | Use |
|---|---|---|
| NASA predictions | **Hypotheses**, not labels: time error ~13 h MAE / 15–20 h std, many false alarms (most Glancing Blows produce nothing visible), possible missed CMEs | **Only in the final validation step.** Never to train the detector. |
| Tutors' matches (5 Yes, 26 Maybe, 190 No) + backward catalogue (2 high, ~9 medium) | Few, noisy expert labels, only around predicted dates | **Test set** (never training) |
| Physics of the FD shape (§2) | Prior knowledge | **Synthetic labels** (injection) |

### 6.2 Principle: detection must be independent of NASA
If we trained the detector on NASA predictions ("window around a predicted impact = positive"),
(1) validating NASA with it would be **circular**, (2) the model would learn NASA's timing errors
and false alarms as if they were truth, (3) ~60 "Impact" predictions with ±1 day uncertainty
are far too few and too noisy as positives. So the pipeline is in **two separate stages**:

```
RADEM counts ──► preprocessing ──► FD detector (no NASA info) ──► FD catalogue (onset, depth, score)
                                                                     │
NASA predictions ───────────────────────────────────────────────────► matching ±Δ ──► confirmed / not observed /
                                                                                      undeterminable + lag
```

### 6.3 How we get labels: three layers
1. **Unsupervised / physics-based detection (no labels needed):** threshold on z-score with
   persistence + multi-channel coherence; template matching (drop + exponential recovery);
   optional change-point (ruptures/PELT). Gives candidates and the baselines.
2. **Synthetic supervision (main training set):** inject artificial FDs into *real quiet periods*
   (no SEP, no known FD, no gap) → unlimited, exactly labelled data (onset known to the hour).
   - **Injection by binomial thinning** of the counts: `C' ~ Binomial(C, f(t))` with `f ≤ 1` the
     FD profile → the result is exactly Poisson with mean `f·λ`, so the noise stays realistic
     (implemented in `synthetic.py`).
   - **Domain randomisation** of the profile: depth 1–20% (log-uniform), fall time 2–24 h,
     recovery τ 2–10 days, two-step with p≈0.4 (shock then ejecta, delay 4–12 h), optional
     precursor increase, optional SEP spike in ch1–2 before the onset, per-channel depth ∝ P^−γ.
   - **Hard negatives:** CIR-like decreases (slower fall, no SEP above few MeV, 27-day recurrence),
     SEP alone, configuration jumps, gaps, pure noise. Otherwise the model learns "any dip = FD".
   - Split the quiet periods in **time blocks** (e.g. by month) between train/val/test before injecting.
   - Uses: train the ML models; measure the **detection limit** (recall vs depth curve) and the
     onset timing error; tune thresholds at a fixed false-alarm rate.
   - Risk: **synthetic-to-real gap** → always check on the real expert-labelled events (layer 3) and look at the false positives on real data.
3. **Real expert labels = test set only.** Build a small "gold set":
   - tutors' **Yes** + **Maybe** we confirm + catalogue **high/medium**;
   - plus ~10–20 obvious events we label ourselves with a **protocol**: each of us labels the same
     candidate plots independently (FD yes/no/unsure, onset hour, depth), then compare
     (inter-annotator agreement) and keep the consensus. Write the protocol in `data/README` or here.
   - Also "sure negatives": quiet periods with no prediction and no visible dip.
   - Never tune hyper-parameters on it repeatedly (otherwise it is no longer a test set): tune on synthetic/val.

*Optional extensions (only if time):* self-training (add high-confidence real detections as pseudo-labels and retrain); PU-learning using NASA *Impact* as unlabeled-positive mix — **only as an ablation**, clearly declaring the circularity.

### 6.4 Matching with NASA (final stage)
- For each prediction `t_pred`: look for a detected FD onset in `[t_pred − Δ, t_pred + Δ]`, Δ = 6, 12, 24 h (tutors); also report the lag distribution with a wide window (e.g. ±3 days) to see a systematic bias of NASA.
- Status: **confirmed** (FD found), **not observed** (good data, no FD above the detection limit), **undeterminable** (gap, SEP contamination, ongoing recovery of a previous FD).
- **Groups of predictions:** several CMEs predicted within a few hours → match the group to one FD; do not count it as several hits.
- **Graded validation (better than yes/no):** for each prediction take the max detector score in the window → probability-like confidence, with a null distribution from random windows without predictions.
- **Superposed epoch analysis (cheap and robust, good for the report):** average x_rel aligned on `t_pred`, separately for *Impact* and *Minor+Glancing*, with a null from random times. Shows the mean FD profile and the mean lag even if single events are buried in noise.
- **Onset refinement (secondary goal):** around each candidate, fit the parametric profile (onset, depth, fall time, τ) to the **hourly counts** with a Poisson likelihood → onset ± uncertainty (profile likelihood or bootstrap). Lag = onset − t_pred.
- Detections without any prediction: CIR (27-day recurrence, no SEP) or CMEs not modelled by NASA → interesting for the report.

---

## 7. Detectors and models
Ladder from simple to complex; each step must be compared to the previous one with the same metrics (§8).

| ID | Method | Training | Notes |
|---|---|---|---|
| **B0** | Reproduction of the tutors' method: daily sums of ch8, baseline, % deviation, threshold | none | the "standard baseline" to beat |
| **B1** | Threshold on smoothed x_rel / z-score with min duration, multi-channel coherence, SEP mask | none | implemented (`detection.threshold_detector`); first run 11/11: ~50 candidates at −3%, 24 h smoothing |
| **B2** | **Template matching / matched filter** with the FD profile, then Poisson fit | none (template from physics) | probably the strongest classical method: integrates the signal over days → sensitive to ~1–2% depths |
| **M1** | Gradient boosting (HistGradientBoosting / LightGBM) or Random Forest on window features | synthetic | interpretable (feature importance) |
| **M2** | 1D CNN on multi-channel windows (Anscombe/z-score input), output P(onset in window) (+ onset regression) | synthetic | needs many labels → synthetic makes it possible |
| *opt.* | change-point (ruptures PELT), Isolation Forest, autoencoder, matrix profile (stumpy) | none | only if time, as extra comparisons |

**Recommended main approach:** B2 + M1/M2 trained on synthetic injections, evaluated on the real
gold set and on NASA matching; B0/B1 as baselines.

### 7.1 Sliding windows
- Hourly series; window = 3 days before + 4 days after the anchor (~168 points); stride 1–3 h.
- Label (synthetic): positive if the true onset is within ±6 h of the anchor.
- Inference on the whole series → score time series → peak picking with non-maximum suppression (min distance ~2 days) → candidate list.
- Offline analysis: using the "future" (the recovery after the onset) is allowed and helpful.
- Channels: ch8 (or combined GCR), ch1–2 (SEP), heavy-ion; plus masks (gap, SEP flag, configuration).

### 7.2 Window features (M1)
Depth of the main drop; fall slope; time to minimum; recovery slope / fitted τ; template-fit
amplitude and χ²/likelihood ratio vs "no FD"; pre-window std; z-score of the drop; ratios between
channels and cross-channel correlation; SEP flag & timing of the low-energy increase relative to
the drop (CME: hours; CIR: days, < 20 MeV); max energy channel reached by the increase; distance
from the Sun; configuration id. Library for automatic features: `tsfresh` (optional).

### 7.3 Practical tips
- Fix seeds; log every experiment (config + metrics) in `results/tables/` and in the LOGBOOK.
- Class imbalance: `class_weight="balanced"`, evaluate with PR-AUC not accuracy.
- Look at the errors: plot the top false positives and false negatives on real data each week.

---

## 8. Evaluation
- **Splits chronological / by event, never random:** adjacent windows are almost identical → random split = leakage. For synthetic data, split the quiet host periods by time blocks.
- **Event-level metrics**, not per time step: a detection is correct if within ±Δ (6/12/24 h) of the true onset → precision, recall, F1; onset timing error (MAE in hours).
- **Synthetic test:** recall vs depth (detection-limit curve), false alarms per month on real quiet data, timing error.
- **Real gold set:** recall on gold events; precision@k by manual check of the top-k detections.
- **NASA:** confirmed fraction by impact type and Δ; lag distribution (bias, MAE, std, compared with the literature 13 h / 15–20 h).
- Small numbers → **bootstrap confidence intervals** everywhere.
- Final table of the report: B0, B1, B2, M1, M2 × (synthetic recall@depth, gold recall/precision, NASA confirmed fraction, timing MAE).

---

## 9. Report, ethics, AI usage
- Max **4 pages** LaTeX (template in `report/`), + references, ethics section and appendix on extra pages. Descriptive title.
- Must contain: specific problem, why it matters, baseline vs our method with numbers, all
  hyper-parameters and preprocessing for reproducibility.
- **Ethical risks (200–400 words):** probably Situation 1 or 2 — think of: space-weather forecasters and
  mission operators (indirect stakeholders: wrong validation of a forecast model could lead to
  misplaced trust in operational predictions); the scientific community (a catalogue with false
  FDs propagates in later studies → we publish confidence/flags); environment (compute: small).
  Use the Digital Ethics Canvas.
- **AI usage appendix (mandatory):** note in the LOGBOOK when and how we use LLMs, so writing it at the end is easy.
- Code submission: link to the **final commit** on GitHub; README with instructions; data not included → explain where to get them.

---

## 10. Working conventions
- **Git:** `main` always working; one branch per task (`gaia/preprocessing`, …); pull before starting; small commits with clear messages.
- **Never commit data** (`.gitignore` already does it). Paths only via `config/local.yaml`.
- **Notebooks** for exploration (`NN_topic_initials.ipynb`), **reusable code in `src/`**; `nbstripout` to avoid committing outputs.
- Figures for the report → `report/figures/` (committed); everything else in `results/` (regenerable).
- At the end of each work session: **one entry in LOGBOOK.md** (what, results, where to restart).
