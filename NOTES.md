# NOTES — method, decisions and practical tips

The reference document for **how** and **what** we did: method, decisions with their date and source (e.g. "call
23/11"), and the checks behind them. The report gives the short version; this file the details.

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
| Channels | Use more channels: proton ch8 for the GCR decrease; ch1–ch2 for SEP context; **the 2 heavy-ion channels, especially the larger one** (in the PSA raw files, see §1.3, §2.3). → Checked on the 2025 data (18/11, §2.4): HEAVY_IONS bin 1 is dead and bin 2 is not usable as a GCR channel (SEP response ×27 that of ch8, FD only 0.6× as deep and ~3 days late) → hi2 kept only as SEP feature; GCR channel = ch8 + ELECTRONS 2–7. |
| Configuration changes | Tutors shifted the dataset by a mean/minimum value; anything else is fine, we only care about relative variations. Not an issue if we study only 2025. → **Scope: 2025 (decision 17/11), see §1.4.** |
| Data source | Official: **ESA PSA** (browse plots, then download what is needed). **AMDA** for quick plots (they like external feedback on it). The tutors already sent us the data. |
| Ground truth | No confirmed list. Past work = a qualitative catalogue of possible FDs, cross-checked with NASA (see §3). |
| NASA lists | Mainly **2025**; 2024 has few predictions; 2023 not available; they will ask for 2026. Some events are replicated. |
| Time tolerance | **±24 h (main)**, then **±12 h** as a sensitivity check. Set by the tutor's email sent after the call, which replaces the ±6 h mentioned during the call: models predict CME-shock arrival times to within ~±10 h on average, with std often > 20 h; best performers: bias −1 h, MAE 13 h, std 15 h (summary article linked in the email). |
| Impact type | Arrival time matters more than the type. **Minor Impact and Glancing Blow = CME hitting on the side → weaker effect expected.** Useful to separate *Impact* from *Minor + Glancing*. |
| Strategy | Start from the **most obvious CMEs** that certainly have an impact. First **reproduce Adel's plots** to check the data. This is a data check, not a target: the tutors are open to better methods (§5 sanity checks, §7 B0). |
| Next calls | Mon 23 Nov, then weekly on Mondays. Optional quick call Fri 13 Nov 17:00. |

### 1.2b Outcome of the call of 23 Nov 2026
| Topic | Decision |
|---|---|
| Questions asked | Only the quiz questions: the tutors accepted to do quiz v1. The other questions were judged not needed and are dropped. |
| Channels | Combined channel ch8 + ELECTRONS 3–7 with e2 dropped: shown in the slides, no objection. |
| B0 | Our reconstruction of the tutors' method, similar but not identical to Adel's (rule not confirmed by him); the report says so. |
| Configurations 3 and 4 | No more questions: the analysis stays on Config 2 up to 06/07/2026. |
| Slow, possibly recurrent decreases (CIR-like) | Not studied: they are not caused by CMEs, so they are out of scope (decision 23/11). |
| Other open questions | Not asked, not blocking. Working rules: tutors' table and catalogue = test set only; masks as in §2.3. |

**Schedule change (24/11):** no call on Mon 30 Nov; **next call Fri 4 Dec 2026**. The models (B2, M1, M2)
start now: they are trained and tuned on synthetic data only, so they do not wait for the quiz answers; the gold
set is only their test set. Model choices re-evaluated the same day (§7).

### 1.3 Open questions (ask by email or at the next call)
*Status 23/11: only the quiz was asked on the call (§1.2b). The items below are not blocking: reopen one only if it becomes blocking.*
- [x] **Heavy-ion and other GCR channels.** The PSA raw science files (`sc`) contain all
      channels (PROTONS 8, ELECTRONS 8, HEAVY_IONS 2, DD 31, CUSTOM 12) and the configuration id per
      minute (§2.3, §3). HEAVY_IONS bin 1 is unresponsive since launch → the usable heavy-ion channel is
      bin 2. Still to ask: which channels the tutors recommend to combine.
- [ ] **Count anomaly at the end of 2025** (found 18/11, §2.3): from **02/11/2025 01:32** ELECTRONS bin 8
      and CUSTOM 5 (CUSTOM 4 from 02/12) count ~10⁷ per minute (median ~10) until the end of the data
      (22/12), while all other channels look normal. Is it a known instrument issue (noisy/hot sensor,
      change of threshold or mode after the gap of 28/10 → 01/11)? Does it continue in 2026, and should
      these channels be discarded from 02/11 on? (We exclude e8, cu4, cu5 for now, §2.4.) Related:
      ELECTRONS bin 2 steps up by ~+30% from 10/11/2025 ~15 UTC (§2.3). Was a setting of the electron
      head changed then? 21/11, with the 2026 data: e8 and cu5 stop being stuck on
      25/02/2026; new electron-head bursts on 18–19/03 and 24–26/04/2026, with e1–e7 down to −90% on
      19–21/03 while ch8 stays flat (masked, §1.4). Known instrument events?
- [x] **Configuration in 2025:** `CONFIGURATION_ID` = 2 in all PSA files from 01/12/2024 to
      22/12/2025 → a single configuration in the main scope. The third configuration of the PSA readme
      (04/08/2024, small change of proton bin 3 only) keeps id 2. Still to ask, only for the extensions: a
      PSA file of 12/10/2026 has `CONFIGURATION_ID = 4`; which id is which configuration?
      21/11: id 3 from 07/07/2026 17:40, id 4 from 05/08/2026 08:50 (§1.4). Which settings change?
- [x] **CSV timestamps:** UTC. The PSA PROTONS match ch1–ch8 of the CSV with zero time shift,
      and the CSV and the PSA files have exactly the same minutes in 01/12/2024 → 22/12/2025 → missing
      minutes are real gaps (§3, §5 sanity checks).
- [ ] Can we use the tutors' table (Yes/Maybe/No) and the backward catalogue as test labels? What does "Unevaluated" mean?
- [ ] NASA predictions for 2026 (we have a 2026 csv: is it complete?) and 2023–2024 → only needed for the extensions (§1.4).
- [ ] Can they confirm a few "sure" FDs to use as anchor events (e.g. 24/03/2024, the big dip of 2024)?
- [ ] What output format is most useful for them (table like Adel's? per-event plots?).
- [ ] **SEP response of HEAVY_IONS bin 2** (§2.5): relative to the combined GCR channel it changes a lot
      from event to event (peak x_rel ratio hi2 / `gcr` ≈ 77 on 04–05/01/2025, ≈ 16 on 22/10/2025, 12 h
      means). Our hypothesis: it reflects the composition of the SEP (a flare contribution makes an event
      richer in heavy ions than a proton-rich, shock-accelerated one) or its energy spectrum. Is this
      right? Can hi2, or the hi2 / `gcr` ratio, be used to characterise the SEP type?

### 1.4 Analysis scope (decision 21/11, replaces the 2025-only scope of 17/11)
- **Main scope: all of Config 2 covered by the PSA data, 01/12/2024 → 06/07/2026** (config `period`).
  Detection, evaluation and NASA comparison are done on this period; gaps flagged.
  - Data from **15/11/2024** (first PSA file downloaded) are loaded only as warm-up of the causal 14-day
    baseline (§5 step 8): no results on them. The first baseline value is on 24/11/2024 09:00.
  - **End = last day with `CONFIGURATION_ID` 2 only.** `scripts/00_psa_to_interim.py` scans all the
    downloaded `sc` files (`results/tables/psa_configuration_ids.csv`): id 2 from 15/11/2024 to
    **07/07/2026 17:39**, id 3 from 07/07/2026 17:40 to 05/08/2026 08:40, id 4 from 05/08/2026 08:50 to the
    last file (12/10/2026); no fill values. Configs 3 and 4 are not in the EAICD v1.0 we have → outside the
    scope (ask the tutors which settings they are, §1.3).
  - Data source: the **PSA files** downloaded on 21/11/2026 (672 `sc`, 673 `hk` days, 15/11/2024 →
    12/10/2026), via `scripts/00_psa_to_interim.py` and `scripts/01_preprocess_psa.py`. In the scope
    period (with warm-up): 823,859 minutes, 574 of 599 days. Check on 21/11: on 01/12/2024 → 31/12/2025
    script 00 gives exactly the minute table used for the 2025 results (551,249 rows, all columns
    identical). PSA PROTONS = ch1–ch8 of `RADEM_data.csv` with zero shift (99.83% of the common minutes).
  - **Gaps:** 29/10 → 31/10/2025 (data until 28/10, partial 01/11) and **22/12/2025 14:00 → 14/01/2026
    13:00** (22 days).
  - **Baseline restarts (accepted, no code change):** the baseline needs 168 valid, non-SEP hours in the
    previous 14 days (`preprocessing.baseline_min_frac`). After the long gap it is missing from
    14/01/2026 13:00 to **26/01/2026 13:00** (289 h; 12 days instead of 7 because 121 h of this window
    have `sep_flag`); after the October gap from 01/11/2025 14:00 to 07/11/2025 15:00 (146 h, already in
    the 2025 scope). In total 435 hours of the scope have data but no baseline: no x_rel, not judged
    (NASA comparison: undeterminable).
  - **Electron head in 2026** (found 21/11): bursts on 18/03, 19/03, 24/04 and 26/04/2026 (e2 up to
    ~1.5e6 counts/min, a few hours each, all at 00–07 UTC), followed by hours far above or far below the
    baseline (e1–e7 down to −90% from 19/03 to 21/03; e1 alone down to −85% on 25–26/04); ch8 x_rel stays
    flat and hi2 / DD have no bursts → most likely an electron-head problem, not physics (to confirm with the tutors). Masked per channel in config `psa.channel_masks` (e1–e7
    17/03 23:10 → 21/03 09:00 and 23/04 23:06 → 24/04 18:00; e1 25/04 → 26/04 12:00). Without the March
    mask, B1 found a −75% "FD" on 19/03/2026. The coherent decrease of all channels including ch8 on
    27–29/04/2026 is kept (FD-like). The anomaly check of script 00 now uses monthly medians (a month
    whose median is itself anomalous falls back to the 25th percentile of the monthly medians) and only
    flags counts that are too HIGH: drops like the one of 19–21/03 must be looked for in x_rel per channel.
    Stuck counters (> 10⁵ counts/min): e8 and cu5 from 02/11/2025 01:32 to **25/02/2026 01:01**, cu4 from
    02/12/2025 19:03 to 22/12/2025 15:33 (start of the long gap); afterwards normal monthly medians (e8 ~10,
    cu5 ~3), except e8 in the bursts of 19/03 and 24/04 and cu4 in the burst of 26/04/2026. Their masks still
    run until the end of the data (not in `gcr`, no effect on B1, NASA comparison or quiz). Proposed at the
    next regeneration of the hourly table (the question to the tutors was dropped on 23/11, no answer needed): e8 and cu5 until
    2026-02-25 02:00, cu4 until 2025-12-22 23:59, e8 added to the masks of 17–21/03 and 23–24/04, cu4 to the
    one of 25–26/04/2026.
  - **NASA:** 328 predictions in the scope (21 from the 2024 list, from 10/12/2024; 245 from 2025; 62 from
    2026), 263 distinct times. The 2024 list (`;`, `dd/mm/yyyy HH:MM`) is **1 h late** with respect to
    the raw NASA list (checked on all 25 rows): corrected by −1 h at loading (`io.NASA_TIME_OFFSETS`,
    keyed by the file name). *10/12:* another version of the same file circulates in the team, with the NASA
    times in ISO with "Z" (`2024-11-27T11:34Z`, equal to the raw list `Juice_impacts_20200101_20260108.xlsx`):
    shifting it gave times 1 h early. The offset now applies only to times without a time zone
    (`io._has_time_zone`), so both versions give the raw NASA times. CME
    `2026-01-22T01:26:00-CME-001` has impact `2026-12-28T05:00Z` (340 days after the CME; all the other
    predictions of the 2026 list come 2–7 days after it) → read as **28/01/2026 05:00** (month typo; the
    loader now tries the launch month when no year works, with a warning). Not confirmed on DONKI (the
    simulation is not visible on the public page) → ask the tutors.
  - `sep_gcr` is calibrated on the quiet hours of the whole scope (gcr sigma 1.72): a few masked hours
    of 2025 change with respect to the 2025-only runs.
- Previous scopes, for the record: 13/11 (all data), 17/11 (2025 only, 01/12/2024 warm-up). The 2025-only
  B1 tables are kept locally in `results/tables/scope2025/`.
- **Possible later extensions:** Config 2 before 15/11/2024 (Jul–Nov 2024, not downloaded; extra quiet
  data for the synthetic injection); Config 1 (30/08/2023 → 04/07/2024; one NASA prediction, 24/03/2024,
  counts modified by the tutors → no Poisson statistics, no binomial injection; the steps for configuration
  changes, §5 steps 3, 4, 6, stay documented for it); Configs 3 and 4 (07/07/2026 →).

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
test 30/04/2024, calibration 20–27/05/2024); **Config 2** from 09/07/2024. The PSA readme adds a third
configuration on **04/08/2024** (small reconfiguration of proton bin 3 only; ch8 not affected; `CONFIGURATION_ID`
stays 2). EAICD v1.0
(July 2025) does not cover 2026; the PSA files have `CONFIGURATION_ID` 3 from 07/07/2026 17:40 and 4 from
05/08/2026 08:50 → further changes in 2026 (outside the main scope, which ends on 06/07/2026, §1.4). In `RADEM_data.csv` the C1→C2 change shows
up in two steps: at **2024-07-04 12:00** (end of the tutors' offset correction, ch8 jumps to
~1,400 counts/h) and on **09/07/2024** (ch8 drops to ~410 counts/h, Config 2).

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
- **Other channels that in Config 2 see high-energy protons, i.e. GCR** (EAICD + PSA readme). They are all
  in the PSA `sc` files (§3), not in `RADEM_data.csv`:
  - ELECTRONS 1–8: all bins contaminated by protons >~45–70 MeV (bin 1 also by ~7.8 MeV protons).
  - DD 1–31: electrons >0.3–0.5 MeV, all bins contaminated by protons >~40–50 MeV. Bins 8, 9, 16–19,
    25–28 are masked/shadowed by the spacecraft → exclude.
  - HEAVY_IONS: bin 1 unresponsive since launch; **bin 2** = ions 30.9–90 MeV/n and >100 MeV/n. Bin 2
    is the most SEP-sensitive channel of RADEM (§2.5).
  - CUSTOM 4–5 (>70 MeV). CUSTOM bins are combinations of other bins → never add them to the channels
    they already contain (double counting). "CUSTOM 7 = sum of all PROTONS" does not hold in 2025: cu7 is
    zero in 98% of the minutes.
  - RADEM article §6: the planned cruise settings put the last two electron sensors in single-detection
    mode with thresholds optimised for GCR, to be sensitive to FDs (to check against the 2025 configuration).
  - ⚠️ **Instrument anomaly at the end of 2025** (found 18/11): from **02/11/2025 01:32** ELECTRONS bin 8 and
    CUSTOM 5 (CUSTOM 4 from 02/12) count ~10⁷ per minute (median ~10) until the end of the data (22/12)
    → 12% of the 2025 minutes of e8/cu5 unusable; these channels are excluded (§2.4). To ask the tutors.
    In the hourly table these channels are NaN from those hours on (config `psa.channel_masks`, §5 step 3);
    `scripts/00_psa_to_interim.py` reports any candidate channel with absurd counts not covered by a mask.
  - ⚠️ **Step in ELECTRONS bin 2:** from **10/11/2025 ~15 UTC** to the end of the data, e2 counts about
    +30% more relative to e3–e7 (median 8 → 11 counts/min), while e3–e7 and ch8 do not change. It is a
    step, not an SEP, and too small for the automatic check of `scripts/00_psa_to_interim.py`. e2 is
    ~14% of `gcr`, so `gcr` jumps by ~+4%: for about a week, until the baseline absorbs the step, `gcr`
    is +6…+10% above its baseline (12–16/11); afterwards an FD looks shallower on `gcr` than on ch8
    (18/11: ch8 −7.4%, `gcr` −1.4% daily). **Decision 21/11: e2 dropped from `gcr`** (§2.4); e2 is not
    masked as a single channel, it is just no longer summed.
  - Shared counts (minute residual correlations, §2.4): cu5 contains e8 (corr 0.70), cu4–cu5 0.65;
    neighbouring ELECTRONS bins 0.05–0.12, DD sensors ≤ 0.07, ch8 ≈ 0 with all.
- Count uncertainty: √N (EAICD §6.1.1.1).
- **Measured in our data (Config 2):** ch2–ch7 are zero in ~75–97% of the minutes, ch1 in ~50–65%;
  ch8 is never zero (~9,200 counts/day). → In `RADEM_data.csv`, **ch8 is in practice the only GCR
  channel**; ch1 is the SEP channel. The other GCR channels come from the PSA files (above).
- **Count levels in the PSA files (2025, median counts per complete day;
  `results/tables/psa_channel_levels.csv`):** ch8 9,170; **e2–e8 10,700–14,400 each** (e1 2,960);
  hi2 1,040; usable DD sensors 600–1,660 each (~18,000 in total); cu5 4,550, cu6 6,700, cu8 1,040.
  If these channels were all GCR-dominated and independent, their sum (~118,000 counts/day) would cut
  the Poisson noise from 1.0% to ~0.3% per day: **to verify** (§2.4). Hourly x_rel noise is close to
  Poisson in every channel (robust std of z 1.07–1.22).

### 2.4 Rigidity dependence — how to use it
A real FD lowers **all** GCR-dominated channels **together**, deeper at lower rigidity.
1. **Cross-channel coherence features:** relative drop `A_i` per GCR channel, ratios, slope of `log A_i` vs `log P_i` (≈ −γ), correlation between channels in the window. FD: all drop; SEP: channels **increase**, much more at low energy; noise: uncorrelated.
2. **Combine channels to reduce noise** (probably the most useful): weighted sum / multichannel matched filter of the GCR channels (ch8 + ELECTRONS / DD from the PSA files; HEAVY_IONS bin 2 only outside SEPs, §2.5). Different detector heads → largely independent counts → less Poisson noise. Check: variance/mean of the summed counts ≈ 1 (≫ 1 means the same particles are counted twice). Exclude SEP periods.
3. **Synthetic data:** scale the drop in each channel as P_i^−γ, γ random in [0.4, 1.2].
4. *(Optional, later)* physics penalty in the loss if the detected energy dependence is unphysical.

**Caveats:** little rigidity leverage inside RADEM (GCR channels have thresholds ~40–70 MeV, effective rigidity dominated by the GCR spectrum peaking at hundreds of MeV → small differences between channels). Bins 3–7 in C2 (< 78 MeV) count few GCR: SEP channels, noisy for FDs. Config 1: all channels contaminated by electrons. Cross-channel features must be computed **per configuration**. **First check:** on 2–3 clear FDs in Config 2, measure the drop in each GCR channel.

**Status:** the PSA files provide all channels for 01/12/2024 → 22/12/2025 (§3, §5);
`scripts/01_preprocess_psa.py` gives baseline, x_rel and z for all candidate channels → points 1–3 can
start. On the two strongest FDs of 2025 (06–07/01, 24–28/10), ch8, ELECTRONS 2–8 and CUSTOM 5 drop
together, the DD sensors less and later (§2.5) → candidates for the combined channel. No channel is free of SEPs: HEAVY_IONS bin 2, expected
to be little affected, is in fact the most contaminated (§2.5).

**Result of the channel selection (18/11, `scripts/03_channel_selection.py`, parameters in config
`channel_selection`, tables `results/tables/chsel_*.csv`, figures `results/figures/chsel_*.{pdf,png}`,
explained below):**
- **Combined GCR channel = ch8 + ELECTRONS 2–7 (sum of counts)**, saved in config `psa.gcr_combined`.
  ~85,000 counts/day (ch8 alone 9,200). Hourly counting noise **5.1% → 1.9%**, 6 h noise **2.3% → 0.9%**.
  FD depth on the reference FDs unchanged (−8…−16% daily).
- **Two kinds of noise.** On 286 quiet days of 2025 the *daily* scatter of ch8 x_rel (relative to the
  causal 14-day baseline) is **2.6%**, not the 1.0% of Poisson: the rest is real GCR variability (CIRs,
  small decreases, modulation over days to weeks), common to all channels → relative to that baseline,
  combining channels reduces only the counting part (2.6% → 2.2% per day). Relative to the local level
  (neighbouring days) the daily scatter is close to Poisson and the combined channel halves it
  (1.3% → 0.7%; definitions and table in §3). So the gain of the combined channel is large at
  **hourly / 6 h resolution** (onset timing, short FDs) and, at daily scale, for methods that compare
  with the level just before the drop; a plain threshold on x_rel is limited by the real GCR variability
  → the detector must use the **shape** (fast drop + slow recovery, B2/M1/M2) with a local background,
  not only the depth. 3σ limits per method: §3 (~8% per day for a threshold on x_rel with ch8, ~4% for a
  local comparison).
- Criteria and outcome per channel (details in the script docstring):
  - data quality: e8, cu5 (from 02/11) and cu4 (from 02/12) spiky → excluded (§2.3);
  - counting noise (high-frequency hourly part) ≈ Poisson for **all** channels (ratio 0.96–1.02);
  - tracking of ch8 on quiet days (std of daily x_i − x_ch8 vs Poisson): ratio 0.9–1.35 → all channels
    follow the same slow GCR variations;
  - SEP response (95th pct of x_rel in SEP hours) relative to ch8: e2–e7 0.4–1.1, DD 1.5–2.6, e1 8.2
    (also sees ~8 MeV protons), **hi2 27** → e1, hi2 and DD 1–15 excluded (limit 2);
  - FD depth/timing per group on the 4 reference FDs (Jan, Feb, Jun, Oct 2025): ELECTRONS 0.97× ch8,
    median lag +4.5 h; DD 0.93×, +8.5 h (the "later" of §2.5 is the SEP tail); **hi2 0.62×, +72 h**;
  - greedy selection on the counting noise, stop when a channel improves it by < 2%: the remaining DD
    sensors (dd20–24, 29–31, ~600–1,700 counts/day each) pass all criteria but add < 2% each → left out
    (could add ~10,000 counts/day together; possible later refinement).
- **Final check:** var/mean of the summed minute counts = **1.28** (each channel alone 1.01–1.03) → the
  neighbouring electron bins share ~10% of their counts. Effective noise ×1.13 the Poisson value
  (1.87% vs 1.68% per hour); accepted.
- **Leakage:** the 4 reference FDs will be in the gold set; they were used only as a loose coherence check
  (group-level depth ≥ 0.5× and lag ≤ 12 h), never to rank channels. To state in the report.

**Update 21/11 (team decision, Claudia/Paolo/Gaia): e2 dropped → `gcr` = ch8 + ELECTRONS 3–7.**
ELECTRONS bin 2 steps up by ~+30% relative to e3–e7 from 10/11/2025 ~15 UTC to the end of the data,
with no change in the other channels (§2.3): an instrumental step, not GCR. Kept in `gcr` it made the
channel +6…+10% above its baseline on 12–16/11 and hid the FD of 18/11. Restarting the baseline at the
step was rejected (no baseline for ~7 days, right before that FD). Effect: `gcr` ≈ 3,060 counts/h
(was 3,570), hourly Poisson noise 1.8% (was 1.7%), robust std of `gcr_z` on quiet hours 1.77 (was
1.89), `sep_gcr` 2.5% of the hours (was 2.6%), B1 still 17 candidates. Daily x_rel (counts / expected
counts − 1): 12/11 `gcr` +1.7% vs ch8 +0.4%; 18/11 `gcr` −3.8% (was −1.4%) vs ch8 −6.8%. **Update 22/11 (rerun of `scripts/03_channel_selection.py` on all of Config 2, 486 quiet days):** the
greedy selection now gives **ch8 + e3–e7** by itself (e1 and e2 are excluded by the electron bursts of
Mar–Apr 2026, e8/cu4/cu5 by the stuck counters). Hourly counting noise 5.05% → 1.99% (Poisson 1.80%),
6 h 2.23% → 0.91%, daily total scatter 2.54% → 2.05%; var/mean of the summed minute counts 1.249. SEP
response relative to ch8: e3–e7 0.49–1.06, DD 1.5–2.8, e1 8.5, hi2 26. FD depth per group: ELECTRONS 0.99×,
DD 0.93× (+8.5 h), hi2 0.62× (+72 h). Daily depth on the reference FDs, combined vs ch8: Jan −7.6% vs −9.0%,
Feb −16.2% vs −16.1%, Jun −13.3% vs −13.2%, Oct −12.9% vs −12.2%. Figures `results/figures/chsel_*` and
tables `results/tables/chsel_*` regenerated (titles now give the period instead of "2025"); the noise
table of §3 is updated. The per-figure paragraphs below and the 2025 numbers above them are the run of 18/11
(with e2): the conclusions do not change.


**Figures of the channel selection** (`results/figures/`, regenerated by `scripts/03_channel_selection.py`;
"quiet" = days of 2025 without SEP-flagged hours and outside the 4 reference FDs, 286 days):
- `chsel_noise_tracking` — (a) observed hourly noise of the high-frequency part of x_rel (x_rel minus its
  centred 24 h mean) vs the Poisson value 1/√N, one dot per channel; (b) scatter of the daily difference
  x_rel − x_rel(ch8) vs its Poisson value √(1/N + 1/N_ch8). **Shows:** all channels lie on the Poisson line
  in (a) and close to it in (b). **Conclusion:** at short time scales every channel is pure counting noise
  (no extra instrumental noise), and on slow time scales all channels follow the same GCR variations as
  ch8 → summing channels is legitimate, and noise criteria alone exclude nothing; the choice is made by
  SEP contamination, FD response and data quality.
- `chsel_corr_minute` — correlation matrix of the per-minute count residuals (counts minus their hourly
  mean) on quiet minutes, channels grouped by PSA variable (black lines separate the groups). **Shows:**
  ch8 uncorrelated with everything; cu5–e8 0.70 and cu4–cu5 0.65; neighbouring ELECTRONS bins 0.05–0.12;
  DD sensors ≤ 0.07. **Conclusion:** CUSTOM bins re-count particles of other bins → never sum them with
  their components; neighbouring electron bins share a few % of their counts → their sum has var/mean
  1.28 instead of 1 (acceptable, but the noise is ×1.13 the Poisson value).
- `chsel_fd_vs_sep` — for each channel: FD depth of its group relative to ch8 (median over the reference
  FDs, x) vs SEP response relative to ch8 (95th percentile of x_rel in SEP hours, y, log scale); dotted
  lines = exclusion limits. **Shows:** ELECTRONS 2–7 at the same FD depth as ch8 and SEP response
  0.4–1.1× ch8; DD slightly shallower and more SEP-sensitive (1.5–2.6×); e1 ×8 and hi2 ×27 in SEP response,
  hi2 only 0.6× in FD depth. **Conclusion:** the summary figure of the choice: ch8 + e2–e7 is the only set
  with full FD signal and no more SEP contamination than ch8; hi2 (tutors' suggestion) is an SEP channel.
- `chsel_reference_events` — the 4 reference FDs (Jan, Feb, Jun, Oct 2025), 6 h means of x_rel for ch8,
  the ELECTRONS group, the DD group, hi2 and the combined channel; pink = SEP-flagged hours; y axis linear
  up to +20% and logarithmic above, so both the FD (−10…−18%) and the SEP peaks (up to +5000%) are visible.
  **Shows:** in every event an SEP peak first, then the FD; ch8, ELECTRONS and combined drop together and
  by the same amount; DD stays high longer (SEP tail, electrons > 0.3 MeV); hi2 rises ×10–50 and shows the
  FD late or not at all (Oct). The SEP flag covers most of the FD (Jan, Jun, Oct). **Conclusion:** the
  combined channel keeps the FD shape and depth of ch8 with much less noise; the current ch1-based SEP
  flag is too broad (§2.5); the SEP peak a few hours before the drop is a useful CME signature.
- `chsel_greedy` — hourly counting noise of the combined channel as channels are added in the greedy
  order, observed vs Poisson 1/√ΣN. **Shows:** 5.1% (ch8) → 1.9% (7 channels), close to Poisson; the gap
  grows slightly with the electron bins (shared counts, see `chsel_corr_minute`); the next candidate (a DD
  sensor) would improve it by < 2%. **Conclusion:** most of the gain comes from the first 3–4 electron
  bins; the stopping rule is a parsimony choice, not a hard limit.
- `chsel_2025_ch8_vs_combined` — the whole 2025 at 6 h resolution, ch8 alone (top) vs combined channel
  (bottom), same y scale (linear up to +20%, log above); grey = reference FDs. **Shows:** 6 h noise
  2.2% → 0.9%; with the combined channel, structures that were lost in the ch8 noise become clear (e.g. the
  decrease of mid/late November, the dips of early July and early August, slow ±5% modulation over weeks).
  **Conclusion:** the combined channel is the input for the detectors (B1/B2/M1/M2); it also shows that
  the residual "noise" at daily scale is mostly real GCR variability (§ above), so the detectors must use
  the FD shape (fast drop, slow recovery), not only a depth threshold.

### 2.5 Solar energetic particles (SEP) — what they are and how they affect FD detection
**What they are.** Protons (mostly), electrons and ions from the Sun, accelerated to MeV – hundreds of MeV
by flares and by the **shock in front of fast CMEs**. They reach JUICE within minutes to hours (higher
energies first) and last hours to days. Not to be confused with the GCR: those come from outside the Solar
System, have much higher energies and an almost constant flux. An FD is a *decrease* of the GCR; an SEP is
an *increase* of solar particles.

**Why they come with FDs.** Often the cause is the same CME: its shock accelerates the SEPs, which arrive
first (all channels rise); then the CME passes JUICE and shields the GCR (the GCR channels drop). An SEP
a few hours before the drop is therefore a **CME signature** (Cane 2000, §2.2): useful as a feature, not
only a nuisance.

**How they look in the data.** The SEP spectrum is steep: the low-energy channels rise enormously, the
high-energy ones less, but still a lot. In the two strongest events of 2025 (PSA hourly table):

| | ch1 (protons ~4–10 MeV: PSD bin 1, cruise coincidence matrix, Hajdas et al. 2025 Tables 3 and 11), peak | hi2, peak | main SEP day, daily mean x_rel | FD days, daily mean x_rel |
|---|---|---|---|---|
| January (SEP 04–05/01, FD 06–07/01) | ×1525 | ×31 | ch8 +58%, e2–e8 +17…+44%, DD +74…+132% (mean of the 20 sensors +97%), hi2 +248% (+2099% on 05/01) | ch8 −8…−9%, e2–e8 −5…−10%, cu5 −8…−9%; DD mean −3…−7% |
| October (SEP 22–23/10, FD 24–28/10) | ×561 | ×12 | ch8 +49%, e2–e8 +23…+50%, DD +78…+126% (mean +96%), hi2 +410% | ch8 −8…−12%, e2–e8 −6…−15%, cu5 −8…−15%; DD mean −2…−11% |

Peaks = 3 h means relative to the median of the quiet hours of 2025; ranges = over the channels of the
group and the days of the event. Main points:
- **No channel is free of SEPs.** ch8, the electron and the DD channels all rise strongly during the SEP
  (they also count protons above ~40–70 MeV, §2.3). **HEAVY_IONS bin 2 is the most contaminated channel**
  (×12–31) and stays above its baseline during the FD (SEP tail): it is a good SEP indicator, not a GCR
  channel during SEPs.
- **During the FD, ch8, ELECTRONS 2–8 and CUSTOM 5 drop together**, by similar amounts (−5…−15%) → they
  see the GCR and can be combined (§2.4). The DD sensors (mean of the 20) drop less and later (−2…−11%):
  their SEP tail lasts longer, since they also count electrons above 0.3 MeV; single DD sensors are noisy
  (2.5–4% per day).
- ch1 stays high for days after the SEP peak (in October still ×3–15 on 24–27/10), while the GCR channels
  are already in the FD and no longer contaminated.
- In 2025 the ch1-based SEP flag (§5 step 7, now "SEP context") is on in 9.9% of the hours.

**Effects on FD detection.**
1. The SEP hides the FD onset, which is what the lag with NASA needs (§6.4).
2. SEP hours in the baseline would raise it and create fake drops afterwards → they are excluded from the
   causal baseline (§5 step 8).
3. The decay of an SEP can look like a decrease.
4. **The ch1-based flag is too broad.** It covers whole FD days: 24 h/day on 05–07/01 and
   22–26/10, i.e. most of the two strongest FDs of 2025, while ch8 and the electron channels are already
   in the FD. It is fine to exclude hours from the baseline (removing the FD hours from the baseline
   is even desirable), but **it must not be used to declare predictions undeterminable**: we would lose the
   best FDs of 2025.
5. **Three SEP levels in the hourly table** (`scripts/01_preprocess_psa.py`, config `psa.sep`):

   | Column | Definition | Use | % of the 2025 hours |
   |---|---|---|---|
   | `sep_flag` (context) | ch1 or ch2 > 5 robust σ above its 14-day median (§5 step 7) | excluded from the baseline; feature (SEP before the drop = CME signature) | 9.9% |
   | `sep_gcr` (contamination) | `gcr_z` > 3 × its robust std on quiet hours (1.89), only within ±6 h of `sep_flag` or `sep_tail`, then ±3 h | hours removed by the detectors; "undeterminable" if they fill the window of a prediction (§6.4) | 2.6% |
   | `sep_tail` | 6 h centred mean of hi2 x_rel > +50% | hours kept; an FD onset found there is uncertain | 4.3% |

   - `sep_gcr` flags only the hours in which the GCR channel is clearly *above* its baseline (226 hours
     in 2025, `gcr` x_rel median +16%). The 647 hours flagged only by the context flag have `gcr` x_rel
     median −2.2%: no visible contamination, they are mostly FD hours.
   - Why the SEP context is required: without it, 145 more hours had `gcr` above the threshold with no
     SEP anywhere near (the closest `sep_flag` or `sep_tail` hour ≥ 79 h away).
     - 67 h (13–16/01, 02/05, 22–23/06, 14–19/07): all GCR channels +4…+7% together, ch1 and hi2 flat. The
       causal baseline (median of the previous 14 days) follows slow GCR changes about a week late, e.g. after
       the January FD the rate recovers above its December level while the baseline still holds the low days.
     - 78 h (12–16/11): ELECTRONS bin 2 steps up by about +30% relative to e3–e7 from 10/11/2025 ~15 UTC
       to the end of the data, with no change in the other channels: an instrumental step, about +4% on `gcr`
       until the baseline absorbs it (§2.3).
     The ±6 h margin keeps the start of real SEPs: `gcr` rises up to 4 h before ch1 crosses its threshold
     (faster, high-energy particles arrive first), e.g. 20–21/11 (23 hours in 2025). The B1 candidates do
     not change, because these hours are all above the baseline.
   - Limit: when the SEP tail overlaps the start of the FD the two effects compensate (23/10 12–24 h:
     `gcr` −7.7% on average while hi2 is still +173%), so these hours are not in `sep_gcr`; `sep_tail`
     marks them (all 12).
     hi2 cannot correct the contamination: its response relative to `gcr` changes from event to event
     (peak ratio ~77 in January, ~16 in October).
   - Alternatives tried: hi2 > 5σ as contamination flag (masks the FD for up to 1–2 days, late onsets);
     ch6 + ch7 (58–78 MeV, at the ch8 threshold) are too few counts to be used.
   - B1 on `gcr`: with `sep_gcr` it finds the January, February, June and October FDs (onsets 06/01 04 h,
     26/02 06 h, 03/06 14 h, 23/10 17 h, depths −10…−17%), all with the onset in an SEP tail; with the
     context flag it misses January and October (§7).
   - The thresholds were set on quiet hours and on physical arguments, not tuned on the reference FDs
     (gold set, §6.3).
   - **Changes of 29/11** (config `psa.sep`, `preprocessing.derive_hourly`; compared with
     `scripts/extra/13_b2_variants.py` at the same false-alarm rate, §7.4):
     - `fallback_reference` (**on**): where the causal baseline is missing (first days after a long gap:
       01–07/11/2025 and 14–26/01/2026, 435 in-scope hours), `sep_gcr` and `sep_tail` use a centred 14-day
       median of the same channel (≥ 72 h without `sep_flag`); x_rel and z are unchanged. Before, no SEP
       flag could be set there: the SEP spike of 19/01/2026 (+35 % on `gcr`) was not masked and became a
       B2 candidate; now it is flagged (20 h). No change on the injections (the baseline exists near the
       injected onsets).
     - `decay_x` (**off**): `sep_gcr` extended forward while the 6 h mean of ch1 stays above 2× (or 3×) its
       reference. Reason: the decay of an SEP keeps contaminating `gcr` below the hourly threshold of
       `sep_gcr` (3σ ≈ +9 % on `gcr` in one hour; e.g. 02/03/2025 06 h, `gcr` +8.6 % with ch1 still ×14,
       `sep_gcr` already off). `sep_gcr` would grow from 2.0 % to 5.9 % (×2) / 4.9 % (×3) of the in-scope
       hours. Rejected: at 0.5 false alarms per month B2 `gcr` loses 16–18 injected FDs above 3 % depth and
       gains 3 (recall with an SEP before the onset 0.77 → 0.69–0.70), for SEP-only false detections
       11 % → 7–8 %; B1 `gcr` loses 12–18 and gains none; on the real series it removes the FDs of
       05/01/2025 and 23/10/2025. Every strong FD follows an SEP, so a longer mask hides their onsets:
       the decay of ch1 is more useful as a feature (M1) or as an "onset uncertain" tag than as a mask.

---

## 3. Data inventory
(Gaia's copy is in `../Materiale/`; layout for the repo in `data/README.md`.)

| File | Content | Notes |
|---|---|---|
| `RADEM_data.csv` (92 MB) | Minute raw counts, proton ch1–ch8, **16/04/2023 → 31/03/2026** | 1.32 M rows; missing minutes = missing rows; header with theoretical energies. **No heavy-ion / electron channels** (they are in the PSA files, below). Before 2024-07-04 12:00 many values are **non-integer** (tutors' correction, brief "Data-quality warning"); from then on all integer. Too many rows for Excel (limit 1,048,576). ⚠️ **14/10/2025 00:00 → 19:15: all channels doubled (×2.00)** with respect to the PSA files (probably two versions of the day summed) → fake +100% jump, then a fake drop at 19:15. Otherwise identical to the PSA PROTONS (1 more minute differs on 12/07/2025) → for 2025 use the PSA files. |
| PSA raw science `radem_raw_sc_YYYYMMDD` (CDF + `.lblx` label), in `data/raw/psa/` | One file per day, 1440 records (60 s): PROTONS (8), ELECTRONS (8), HEAVY_IONS (2), DD (31), CUSTOM (12), `CONFIGURATION_ID`, `INTEGRATION_TIME`. Period used: **01/12/2024 → 22/12/2025** (the data stop there, gap until 13/01/2026; ~0.48 MB/day) | 384 days; missing 29–31/10 and from 23/12/2025 = the known gaps; partial days 28/10, 01/11, 22/12; `CONFIGURATION_ID` = 2 and `INTEGRATION_TIME` = 60 s on all days; no fill values in PROTONS. Folders by mission phase: `cruise`, `payload_checkout` (31/03 → 06/04/2025, instrument tests: configuration 2 and normal mode on all those days), `planetary_flybys/venus_flyby` (24/08 → 06/09/2025) → in the PSA search do not filter by target ("SOLAR WIND"). Times a few seconds after the minute → round. Fill value 4294967295. |
| PSA raw housekeeping `radem_raw_hk_YYYYMMDD` | Instrument status per minute: `RADEM_MODE` (15 normal, 10 calibration, 5 safe), detector heads ON/OFF, system errors, voltages, temperatures. 385 days, 01/12/2024 → 22/12/2025 (~0.3 MB/day) | Only for the quality mask (§5 step 3). `RADEM_MODE` = 15 (normal) everywhere except **safe mode (5) with detector heads off for 4–10 min on 01/11, 27/11, 02/12 and 03/12/2025**. There are no science records in those minutes (they are already gaps in `sc`), so in 2025 the quality mask removes nothing: it stays as a safety net. 38 science minutes have no housekeeping record. |
| `Juice_impacts_2024…csv` | 25 NASA predictions (Nov–Dec 2024) | Two versions with the same name: `;` separator, `dd/mm/yyyy HH:MM`, times 1 h later than in Adel's table and in the raw tutor lists (e.g. 12:34 vs 11:34Z), corrected at loading; or `,` and ISO times with "Z" (UTC, as the raw list), not shifted (10/12) |
| `Juice_impacts_2025…xlsx` | NASA predictions 2025 (main list): 245 CMEs, 201 distinct predicted times (distinct times: 129 Glancing Blow, 40 Impact, 32 Minor Impact) | needs `openpyxl`. ⚠️ The row of activity `2025-08-14T19:15:00-CME-001` has the date `0205-08-17T10:00Z` → must be `2025-08-17T10:00Z` (today it is silently dropped). |
| `Juice_impacts_2026…csv` | 115 NASA predictions 2026, **only 21 before the end of the RADEM data** (31/03/2026) | `,` separator, ISO + `Z` |
| `raw_lists_tutors/` | older/raw versions of the NASA lists (2020–2026) | for reference |
| `matching_date_collection_html_links_correctedv3.xlsx` | Adel's table, 273 predictions → **5 Yes, 26 Maybe, 190 No, 52 Unevaluated**; html plot name. ⚠️ `FB date`, `Timelag`, `comment` are filled **only for the example row** (24/03/2024): no observed FD dates or lags for the other events. "Yes" also requires the simulated CME density to "look good" (brief) → partly based on the NASA simulation. | impact types: 178 Glancing Blow, 61 Impact, 34 Minor Impact |
| `html_matching_adel/*.html` (1.2 GB) | Adel's interactive plots per predicted date (157 referenced in the table): ch1–ch2 per minute around the prediction; ch8 daily and hourly sums over ±14 days with the baseline = mean of the daily sums **below their mean**, over positions 1–13 of the list of days of the window [t_pred − 14 d, t_pred + 14 d] (position 0 = partial first day; without gaps = days D−13…D−1, D = day of t_pred; after a gap the positions can reach days after t_pred). Daily sums cut to the window; missing minutes and gap days inside the window = 0. Rule reconstructed from the data in the plots (154/154 of 2025, 21/11, `src/radem_fd/baseline_b0.py`); daily % deviation for the 14 days after. The data are embedded in the files. | for visual comparison. ⚠️ Daily sums are not corrected for missing minutes: the partial last day and data gaps show up as fake dips (gap = 0 → −100%). Before 2024-07-04 12:00 they use the offset-corrected data (negative counts), **not** our CSV → numbers differ; in Config 2 they match our CSV. |
| `possible forbush_noJuno.xlsx` | Backward catalogue: ~25 candidate FDs (Nov 2024 → 2025) with **certainty** (2 high, ~9 medium, 14 low), strength (20 "<10%", 3 ">10%"), comments ("with SEP", "1 day delay", "repeat"), CME parameters | our best "expert labels". ⚠️ Every row is tied to a NASA prediction (`activity_id`) → not independent of NASA (selection bias): test use only. |
| `MLproject-JUICE-RADEM-9-Nov-2026.pptx`, `RADEM_CME_Student_Project_Brief 1.docx` | slides of the call, project brief | |
| `Articoli/` | Cane 2000, FD classification, CME arrival forecasting, RADEM EAICD, RADEM article | |

**First numbers measured (11/11, `scripts/01_preprocess.py`)**
- Minute coverage of the grid: **83.7%** (gaps!). Largest gaps: 73 d and 50 d in 2023, 22 d from
  23/12/2025 to 13/01/2026, 4 d from 28/10 to 01/11/2025.
- **ch8 ≈ 480 counts/h in C1, ≈ 380 counts/h in C2** (median; ≈ 9,200 counts/day in C2).
  Poisson noise (1/√N): **~5% per hour, ~2% per 6 h, ~1% per day.**
  Checked on 447 quiet days of C2 (13/11, `RADEM_data.csv`): per minute variance/mean ≈ 1.02 (Poisson);
  scatter between neighbouring blocks 5.2% (1 h), 2.3% (6 h), 1.3% (1 day).
- **Noise: the value depends on the reference.** Robust scatter (%) on the 486 quiet days of Config 2
  (12/2024–07/2026) of §2.4 (in scope, no SEP-flagged hour, outside the reference FDs), PSA hourly table
  (recomputed 22/11; the run of 18/11 on 286 days of 2025 with e2 gave the same values within 0.1–0.2 points):

  | Series, bin | Poisson 1/√N | (A) vs causal 14-day baseline (= `x_rel`) | (B) bin to bin (consecutive bins, ÷√2) | (C) vs centred 7-day median |
  |---|---|---|---|---|
  | ch8, 1 h | 5.1 | 5.7 | 5.2 | 5.3 |
  | ch8, 6 h | 2.1 | 3.1 | 2.2 | 2.2 |
  | ch8, 1 day | 1.0 | **2.5** | **1.3** | 1.1 |
  | `gcr` = ch8 + e3–e7, 1 h | 1.8 | 3.0 | 2.0 | 2.2 |
  | `gcr`, 6 h | 0.7 | 2.3 | 0.9 | 1.0 |
  | `gcr`, 1 day | 0.4 | 2.0 | 0.7 | 0.5 |

  - The values of 13/11 above (5.2% / 2.3% / 1.3%) agree with (B): they are the scatter **between
    neighbouring bins**, close to Poisson.
  - (A) is the scatter of `x_rel`, used by the threshold detectors (B0, B1). On top of the counting noise
    it contains the slow GCR variations (days to weeks, a few %) that a trailing 14-day median cannot
    follow. They are common to all channels, so the combined channel reduces (A) only from 2.5% to 2.0%
    per day (§2.4).
  - Relative to the local level (B, C) the scatter is close to Poisson, and the combined channel halves it
    at daily scale too (1.3% → 0.7% bin to bin).
  - **3σ detection limit, depending on the method:**
    - threshold on `x_rel` (A), ch8: ~17% (1 h), ~10% (6 h), **~8% (1 day)**; combined channel ~7% per day;
    - comparison with the level just before the drop (B: template fit with a local background, §6.4, §7
      B2), ch8: ~16% (1 h), ~7% (6 h), **~4% (1 day)**; combined channel ~6% (1 h), ~3% (6 h), **~2% (1 day)**.
      These are counting-noise limits: on the real series the depth fitted by B2 scatters by ~2 % (§7 B2,
      27/11), because the slow variations and the neighbouring events have the same time scales as an FD.
  - This is why the tutors used daily sums, and why template fitting with a local background and the
    combined channel matter (§7).
- ch1: ~285 counts/h in C1 → ~33 counts/h in C2 (channel becomes differential).
- At the C1→C2 change x_rel shows an artificial −70%. It comes from the window 2024-07-04 12:00 →
  09/07/2024, where ch8 is at ~1,400 counts/h (not corrected), between ~470/h before and ~410/h after.
  Mask ±1 day around both dates (only needed for the C1 extension, §1.4).
- 24/03/2024 event: x_rel ≈ +10% on 23–24/03 (precursor / SEP contamination of ch8), then ≈ −7% on 25–26/03 → consistent with the tutors' comment "increase before but clear decrease afterwards". (Config 1 → outside the main scope, §1.4.)

**2025 numbers (`RADEM_data.csv`, crude methods)**
- Hourly coverage **96.4%**; gaps 28/10 → 01/11 and 23/12/2025 → 13/01/2026. ch8 median 381 counts/h;
  monthly mean 364–414 counts/h (no level jumps).
- **SEP** (hourly ch1 > 5× its 14-day median, ±12 h): **10% of the hours**. The std of the 24 h-smoothed
  ch8 x_rel is 16%, its robust (MAD) value 2.9% → SEP tails dominate: use medians and mask SEPs.
- SEPs of 06/01 and 23/10/2025, hourly peak / quiet level: ch1 ×729 and ×597, ch3 ×603 and ×102,
  ch5 ×67 and ×23, ch7 ×4 and ×3, **ch8 ×6.2 and ×1.8**. ch8 in 6 h means: +239%, then an FD of about −15%
  (January); +18…+69% for ~1.5 days, then about −15% (October).
- **Crude test around the NASA predictions** (median x_rel in the 48 h after minus the 48 h before `t_pred`,
  SEP masked, against 3,000 random times): Impact −0.7% (n = 23, p ≈ 0.10), Minor Impact −0.2%, Glancing
  Blow −0.1% → **no significant mean drop with ch8 alone**. 17 of the 40 distinct Impact predictions are
  unusable (SEP or gap in the window).
- Tutors' 5 "Yes" events: minimum of the 24 h-smoothed x_rel **19–63 h after `t_pred`** (searched in
  [t_pred − 1 d, t_pred + 3 d]), depth 3.5–14%.
- ±24 h windows around all 2025 predictions cover **58% of the year** → the null rate (§6.4) is essential.
- B1 with −3% on the 24 h-smoothed x_rel: 15% of the 2025 hours are below the threshold → too many false alarms.

### JUICE EDAC counters (extra data, check of 08/12: no-go)
**Data.** `EDAC_forward_diff.xls` (Adel, 07/12; a CSV despite the extension): hourly counts of CST10720, CST10721,
CST01577 = forward differences of the cumulative EDAC counters, 19/05/2023 00 h → 21/10/2026 14 h, 27,726 rows, all
non-negative integers. 12 gaps (3 before the scope, 163–899 h; 9 in scope, 4–257 h, 657 hours missing). The first
hour after a gap holds the counts of the whole gap (23/01/2026 03 h: 308 / 4,369 / 633 after 257 h; 09/11/2025 06 h:
66 / 117 / 165 after 229 h): left out everywhere.
**SWEET** (Viet et al. 2024, §3–5, checked in the paper): daily rate of one MEX EDAC (mean 1.375 / day),
Savitzky–Golay trend (1095 d, order 3) subtracted, SEP = detrended rate > 2.5 / day, FD = ≥ 3 consecutive days at 0;
FDs to be used "with caution", thresholds specific to that EDAC.
**Power** (`notebooks/03_edac_quicklook.ipynb` §1). Background without the hours > 10 counts in any counter and the
first hour after a gap: CST10721 62 counts in 555.0 days = 0.112 / day (CST10720 0.186, CST01577 0.081, sum 0.378);
daily var / mean 1.7–3.7 (over-dispersed: Poisson is optimistic). N = n·b·T expected counts; minimum relative drop
whose median outcome is below the one-sided 2σ Poisson quantile (background known): one FD, T = 4 d → N = 0.45, not even
0 counts would be significant (needs N ≥ 3.8); the 11 certain / probable gold FDs (gold set of 10/12; 08/12: 12 FDs,
N = 5.36, 87 %, 47 %) × 4 d → N = 4.92, drop ≥ 86 % (3 counters summed: N = 16.6, ≥ 48 %); same when also ±24 h
around `sep_flag` / `sep_tail` are left out (83 %, 48 %). Gold depths 1.3–18.4 % → no FD signature is possible.
Observed in [onset, onset + 4 d) of the 11 FDs: CST10721 10 counts vs 4.91 expected, 3 counters 31 vs 16.6 (no
deficit). SWEET FD rule: 93.6 % of the 548 full days at 0; runs
≥ 3 d cover 92.5 % of them.
**SEP** (§2). EDAC events (hours with counts, merged when < 6 h apart) vs RADEM flags; null = event list shifted by
±7–60 d (`evaluation.nasa`: 1000 shifts, seed 0, as script 25). 16 tests (3 counters + any; `sep_flag` or any SEP
flag; k = 0 or ±24 h), none below the Bonferroni level 0.0031; smallest p 0.014 (CST10721 within ±24 h of `sep_flag`:
11 of 35 events vs null median 0.18), but 5 of the 11 are in December 2024 and p = 0.38 for the events from 2025.
The 6 in-data hours > 10 counts hit one counter at a time and none is in a SEP hour (CST01577, 67 counts on 04/03/2025
01 h, is 20 h after the Feb–Mar SEP). Reverse: 14 of 21 `sep_flag` episodes have an EDAC count within ±24 h (null
median 0.62, p 0.33); the three strongest SEPs (Jan, Feb–Mar, Oct 2025; ch1 up to ×500–1500, §2.5) give 1, 0, 0
counts of CST10721.
Hypothesis (not checked): the memories of these EDACs are more shielded or less sensitive than the MEX one.
**Event by event** (10/12, `notebooks/03b_edac_events.ipynb`, what Adel asked: a signature easy to see during a RADEM
event). Windows ±5 d around the 11 certain / probable gold onsets (gold set of 10/12; they contain the 4 strongest
SEPs: 05/01, 25/02, 03/06, 23/10/2025) and 01–31/12/2024; figures: RADEM gcr vs the 72 h before t0 (`fd_profile`), ch1 / hi2, EDAC hourly
and cumulative counts. The counts come in bursts (one hour with 1–6 counts), so the unit of the test is the hour with
counts (quiet rate: CST10721 0.067 / day, 3 counters 0.218 / day). FDs: 0–2 such hours of CST10721 per half window
(0.33 expected), no flattening can be seen; strongest SEPs: 0–1 during the whole episode. Only 16–31/12/2024 stands
out (5 hours vs 1.0, p 0.004; quarterly rate 0.3–1.5 per 10 d) during weak SEPs (ch1 ×3–×14): chosen a posteriori, not
significant after 72 tests (12 windows × 2 counters × 3 p-values), and absent for the much stronger SEPs of 2025 →
not read as an SEP response. Same numbers as 08/12 when rerun on our local data with the gold set of 08/12; rerun on
10/12 with the gold set of 10/12 (numbers above).
**Decision:** no-go (no loader, no `paths.edac` in `default.yaml`, no test); one sentence in the Discussion.

---

## 4. Data difficulties
1. **Poisson noise** (see numbers above): relative noise 1/√N. Time resolution is a trade-off between noise and precision on the onset.
2. **Configuration changes** (C1→C2 in two steps, 2024-07-04 12:00 and 09/07/2024; third configuration 04/08/2024, proton bin 3 only; further changes in 2026, §2.3): sharp level jumps without physical origin.
3. **Gaps and calibration periods** to exclude (CAVEATS in the readme, Annex A).
4. **SEP:** strong peaks, often right before the FD (particles accelerated by the shock of the same CME): they hide the onset and bias the baseline. They also contaminate ch8 (it is integral). In 2025: 10% of the hours, ch8 up to +239% (6 h mean), 17 of the 40 Impact predictions unusable with ch8 alone (§3). All PSA channels are contaminated, HEAVY_IONS bin 2 the most; the current flag also covers the FDs that follow the SEP (details §2.5).
5. **Slow variations:** solar cycle, JUICE's distance from the Sun (flybys!), recurrent 27-day decreases (CIR) with a shape similar to an FD.
6. **Scarce and imprecise labels:** NASA list = predictions, not observations (error of many hours; a predicted impact does not guarantee an FD). Rare events → strong class imbalance.
7. **Overlapping events:** several CMEs predicted within a few days (same predicted time for several activity_id) → one FD may correspond to several predictions, and recoveries overlap.
8. **Two versions of the pre-July-2024 data:** our CSV and the data in Adel's plots were corrected differently before 2024-07-04 12:00 (Adel's have negative counts, ours non-integer ones) → results before that date cannot be compared one-to-one. Not an issue in the main scope (§1.4).
9. **Quirks of the input files:** a date typo in the NASA 2025 list (`0205-…`, corrected by the NASA loader from the CME launch time in the activity_id), `:Zone.Identifier` side files from Windows copies (ignored by the NASA loader), PSA times not on the minute (see `data/README.md`).

---

## 5. Preprocessing pipeline
Implemented in `src/radem_fd/preprocessing.py`, run by `scripts/01_preprocess_psa.py`. Parameters in `config/default.yaml`.

1. **Load & clean:** parse UTC times, sort, drop duplicate timestamps, rename `ch1..ch8`. PSA files: round `TIME_UTC` to the minute, fill value 4294967295 → NaN; check that every CDF is readable (a failed download can leave an error page saved as `.cdf`).
2. **Regular minute grid:** missing minutes → **NaN, never 0** (a 0 would look like a huge decrease). Adel's daily sums do not do this (gaps and partial days give fake dips, §3): one of our improvements over B0 (§7).
3. **Exclusions:** calibration/test/switch-off periods → NaN. With the PSA housekeeping: `RADEM_MODE` ≠ 15 (normal), a detector head OFF or system errors → NaN for the affected channels (a head switched off looks like a −100% FD); in 2025 the few minutes of safe mode have no science records anyway (§3). Implemented in `preprocessing.psa_bad_minutes`, applied per detector head. **Per-channel masks** for anomalous counters (config `psa.channel_masks`: e8, cu5 from 02/11/2025, cu4 from 02/12/2025, §2.3; e1–e7 on 17–21/03 and 23–24/04/2026 and e1 on 25–26/04/2026, electron-head anomalies, §1.4): the channel is NaN in every hour touched by the mask, without invalidating the other channels of its group (`preprocessing.mask_channels`). Also mask ±1 day around each configuration change (to do). Configuration masks are only needed for the extensions (§1.4); in the main scope only the gaps and the quality mask matter.
4. **Configuration id** per timestamp: from `CONFIGURATION_ID` in the PSA files (the table in `config/default.yaml` only as fallback); in the main scope it is 2 everywhere (§3). Never compute anything (baseline, normalisation, features) across a configuration change.
5. **Resampling by SUMMING counts** (not averaging rates) over 1 h (storage), 6 h and 1 day (detection). Keep `n_valid` minutes per bin; bins with coverage < 80% → NaN; rate = counts / n_valid; error = √counts / n_valid. Only the hourly table is stored; 6 h / 12 h / 1 day are derived exactly from it with `preprocessing.aggregate` (sums of counts, valid minutes and expected counts, so x_rel and z keep the same definitions).
6. **Configuration normalisation:** divide each configuration by its median over a quiet period (multiplicative, since an FD is a relative effect). Tutors used an additive shift: compare both quickly, keep the simplest that removes the jump. The detrending of step 8 removes the jump anyway if the baseline is computed per configuration. → Not needed in the main scope (one configuration); kept for the C1 extension.
7. **SEP flag:** robust z-score (rolling median + MAD) on ch1/ch2 > 5σ (cf. Fig. 36 of the RADEM article). Use it (a) to exclude points from the baseline, (b) as a feature, (c) to mark "undeterminable" predictions. TODO: also use the ch1/ch8 ratio (an SEP raises low energies much more). ⚠️ In Config 2, ch2 is zero in most minutes and ch1 in about half → per-minute median and MAD are 0 and the z-score is undefined: compute the flag on **hourly sums of ch1** (or ch1+ch2). ⚠️ As defined, the flag covers whole FD days, because ch1 stays high for days after the SEP peak (§2.5): use it (column `sep_flag`, "SEP context") for (a) and (b) only. For (c) and for the detectors use `sep_gcr` (contamination of the combined GCR channel); `sep_tail` marks uncertain onsets (§2.5 point 5).
8. **Baseline & detrending (key step):** `B(t)` = rolling **median** of the **previous** 14 days (try 7–27), excluding SEP-flagged points, computed within each configuration. `x_rel = C/B − 1`.
   - Median: robust to SEP peaks. **Causal** (past only): a centred window would include the FD itself and its 1–2-week recovery → baseline pulled down → depth underestimated.
   - Removes the slow trend (solar cycle, distance) and configuration jumps.
   - Watch out: if a previous FD is still recovering, the baseline is too low (overlapping events) → flag events closer than ~10 days.
   - `min_periods` of the rolling median = a fixed fraction of the window (e.g. 50% of 336 h), not dependent on the length of the loaded series (the current code uses `len(s)//1000` → results change with the loaded period: to fix).
9. **Poisson z-score:** `z = (C − B·n)/√(B·n)` → significance independent of the resolution and of the count level (C1 vs C2).
10. **Optional:** Anscombe `2√(C + 3/8)` (Poisson → ~Gaussian, constant variance), useful as input to the CNN (not used: M2 takes log(rate / crop median), §7). Smoothing (moving average / Savitzky-Golay) **only for visualisation and threshold baselines**: it smears the sharp onset.
11. **Combined GCR channel** from the PSA channels: **ch8 + ELECTRONS 3–7** (choice of 18/11, e2 dropped 21/11, §2.4; config `psa.gcr_combined`), sum of counts; variance/mean of the sum 1.28 (measured with e2). In the hourly table as channel **`gcr`** (minute sum, valid only when all 6 channels are present and unmasked; own `n_valid_gcr`, baseline, x_rel, z; ~3,060 counts/h). Its z is not N(0, 1): robust std ~1.8 on quiet hours (shared counts + slow GCR variations relative to the causal baseline, §3) → calibrate thresholds on quiet data.

**Sanity checks to do:**
- PSA files: every CDF readable; `CONFIGURATION_ID` constant (= 2 over 01/12/2024 → 22/12/2025, also on the
  `payload_checkout` days); the missing days match the gaps of the CSV. PSA PROTONS vs ch1–ch8 of the CSV (`scripts/00_psa_to_interim.py`): identical on all 8
  channels in 99.79% of the 551,249 common minutes with zero time shift (~2% with any other shift tested,
  ±1 to ±120 min) → the CSV is UTC; all differences are on 14/10/2025 (CSV doubled, §3) plus 1 minute on 12/07/2025.
- Reproduce Adel's 3-panel plots (ch1–2 / ch8 / % deviation) for 2–3 events **of 2025** (e.g. 02/06/2025 and the "Yes" events): there the daily sums must match Adel's numbers. This checks that we read the data correctly; it is not a target, and we do not try to reproduce Adel's numbers before July 2024 (different data version, §4). Compare with AMDA quick-looks; distribution of x_rel in quiet periods should be ≈ Gaussian with σ ≈ 1/√N (slightly larger on daily sums, §3).

---

## 6. The label problem (core of the project)

### 6.1 What we have
| Source | What it really is | Use |
|---|---|---|
| NASA predictions | **Hypotheses**, not labels: time error ~13 h MAE / 15–20 h std, many false alarms (most Glancing Blows produce nothing visible), possible missed CMEs | **Only in the final validation step.** Never to train the detector. |
| Tutors' matches (5 Yes, 26 Maybe, 190 No) + backward catalogue (2 high, ~9 medium) | Few, noisy expert labels, only around predicted dates. "Yes" is partly based on the NASA simulated density (brief) → **not ground truth**; "No" is a visual judgement on noisy data → **not a sure negative**. The backward catalogue only lists candidates tied to a NASA prediction → selection bias | **Test set** (never training), compared with our own labels *after* we label (§6.3) |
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
     precursor increase, optional SEP spike in ch1–2 before the onset, per-channel depth ∝ P^−γ. For the combined channel (ch8 + e3–e7) the measured depths are equal within ~3% (§2.4) → same f(t) on all 6 channels, P^−γ scaling not needed; thinning each channel independently keeps the small shared-count correlation of the real host data.
   - **Hard negatives:** CIR-like decreases (slower fall, no SEP above few MeV, 27-day recurrence),
     SEP alone, configuration jumps, gaps, pure noise. Otherwise the model learns "any dip = FD".
   - **Blocks before injecting:** cut the host periods into **contiguous time blocks** (whole months);
     leave a margin of a few days at the block edges; inject synthetic FDs *inside* each block, never
     across two. A random split of adjacent windows would put the same background on both sides.
     **Decision 24/11: no train / val / test split of the synthetic data** — the months go to
     cross-validation folds (group k-fold, §7.1, §8); the real test is the gold set of the quiz (layer 3).
   - **Buffer around real test events:** exclude ±14 days around every gold-set event (layer 3) from the
     blocks used for training, so the model never sees the background of a real test event.
   - Binomial thinning needs **integer counts** → only possible in Config 2 (consistent with §1.4).
   - Uses: train the ML models; measure the **detection limit** (recall vs depth curve) and the
     onset timing error; tune thresholds at a fixed false-alarm rate.
   - Risk: **synthetic-to-real gap** → always check on the real expert-labelled events (layer 3) and look at the false positives on real data.
   - **Injector v2 (22/11, `synthetic.py` v2 functions, config `synthetic.fd` / `.sep` / `.hosts`, study
     `scripts/09_injector_study.py`).** The v1 injector (linear fall 2–24 h, exponential recovery 2–10 d,
     depth 1–20 %, two steps 50/50 8 h apart, same depth in every channel, no SEP, applied to one channel,
     baseline and flags not recomputed) produced mostly "ideal" isolated FDs on quiet data. v2:
     - **Where it acts:** on the hourly integer counts of **ch8**, of the **electron part of `gcr`**
       (gcr minus its ch8 part, thinned separately) and of **hi2, ch1, ch2**, each with its own depth ratio
       (electrons 0.8–1.05× ch8, hi2 0.4–0.8×, ch1 0.3–0.8×, ch2 0–0.6×). Then **baselines, x_rel, z and the
       three SEP flags are recomputed** on the injected window with the same code as the real pipeline
       (`preprocessing.derive_hourly`, now shared with `scripts/01_preprocess_psa.py`; output checked
       identical). So the flags are *not* assigned by hand: they react to the injected FD/SEP exactly as on
       real data (an injected SEP sets `sep_flag`, contaminates `gcr` → `sep_gcr`, `sep_tail` from hi2; a long
       FD pulls the causal baseline down afterwards). The labels stored per event are the true onset, bottom
       time, depth (ch8 and gcr), shape parameters and whether an SEP / a second FD was injected.
     - **Shapes:** depth 1–30 % (log-uniform), main phase 2–72 h, plus a slow class (p 0.3, 36–120 h: long
       ejecta passage, CIR-like declines; the June 2025 FD takes ~4 days to its minimum), two steps (p 0.4)
       with random share 0.2–0.8 and delay 3–36 h, plateau (p 0.4, 2–48 h), recovery τ 1–12 d, small
       pre-decrease (p 0.15, 0.3–1.5 %, loss cone), a second FD during the recovery (p 0.15).
     - **SEP before the FD (p 0.5):** amplitudes and time scales of a **real SEP episode** of the data
       (24 episodes, `results/tables/injector_sep_episodes.csv`: ch1 peak ×1.3–1200, hi2 +17 %…+4300 %, gcr
       +1 %…+770 %, ch1 rise 3–113 h, gcr e-folding ~4 h vs ch1 ~11 h), jittered (log-normal 0.35); SEP start
       6–96 h before the onset. The 6 episodes within ±14 d of the reference FDs (gold set) are left out
       (`sep.exclude_gold`); to still reach large SEPs, 25 % of the SEPs are boosted ×1–100 on ch1/ch2/hi2
       (×√ of it on the GCR channels).
     - **Hosts:** any background, not only quiet periods (272 vs 123 days available after leaving out ±14 d
       around the reference FDs and the B1 candidates deeper than 5 %): disturbed backgrounds and natural
       SEPs are part of the range the model must see.
   - **Study (22/11, 600 events per variant, `results/tables/injector_study_*.csv`, figures
     `results/figures/injector_study_recall`, `injector_study_coverage`, `injector_examples`).** Each event goes
     through the real pipeline and B1; the observed depth, onset→minimum time, recovery half-time and SEP
     before the onset are measured with the same function on the 23 real B1 candidates. Main results:
     - adding **SEPs is the decisive change**: without them the strong real FDs (all preceded by SEPs with
       ch1 ×400–1400) are far outside the synthetic range (worst nearest-neighbour distance of the real
       candidates deeper than 4 %: 4.5 robust units for V0/V1, 1.1–1.4 with SEPs); the flag rates of the
       detected events approach the real ones only with SEPs (onset in SEP tail 0.13 vs real 0.17, SEP flag
       in the 3 days before 0.50 vs 0.57, masked hours 0.13 vs 0.22; V0/V1: all 0);
     - the slow class brings onset→minimum > 60 h from 4 % to 13 % of the detected events (real: 30 %, partly
       B1 artefacts);
     - without the gold-set episodes the coverage of the strong events gets worse (worst distance 2.5);
       the boost brings it back (1.3) without leakage → **chosen injector = V5** (config defaults);
     - difficulty spectrum (V5): B1 recall ~5 % below 2 % depth, ~20 % at 3–5 %, 73 % above 5 % (0.70 with
       an SEP before, 0.58 for slow main phases, 0.76 without SEP), 92 % above 14 %; V0 gave 91 % above
       5 %: v1 events were easier than real ones;
     - hard negatives: SEP alone (no FD) gives a B1 candidate within −2…+4 days in 9 % of the cases, a random
       time on any background in 12 % → negatives must include SEP-only and plain windows.
     - Open choices for the dataset builder: ~25 % of the events are below 2 % depth (invisible): keep them
       for the detection-limit curve, but label them "ignore" or down-weight them in training; negatives
       from "any" hosts must stay away (±7 d) from every B1 candidate, not only the deep ones (unlabelled
       real FDs); split the hosts in month blocks *before* injecting (the 272 host days are reused many
       times); CIR-like slow dips: decided on 23/11 not to study them (not caused by CMEs, out of scope).
     - Caveats: one run per variant (sampling noise of a few points on each number); the real comparison
       set is the B1 candidates (detector output, includes artefacts and the reference FDs, used only as
       a loose coverage check, never to fit single events); depth ratios per channel and SEP time profiles
       are simple parametrisations.
   - **Validation plan of the injector (decided 22/11, to stay on schedule):** no more tuning now. Two checks
     later, at low cost: (1) with the M1 features (phase 3), a classifier trained to separate real windows
     from synthetic ones — AUC ≈ 0.5 means no visible difference (only 23 real candidates: coarse test);
     (2) once the gold set exists, B1 recall vs depth on the real FDs compared with the V5 curve (bootstrap
     CIs, ±15 points with ~25 events): a check only, the injector is never tuned on the gold set.
   - **Dataset builder (implemented 24/11, branch `gaia/dataset-builder`: `src/radem_fd/dataset.py`,
     `scripts/10_build_dataset.py`, config `dataset`, tests `tests/test_dataset.py`).** Training data for B2
     thresholds, M1 and M2, generated with the V5 injector (config `synthetic`). The study of 22/11 only
     compared injectors (one summary row per event, no series); this builds the actual dataset.
     - **Month blocks and cross-validation folds (decision 24/11, replaces the 50 / 25 / 25 split of v1):**
       the 20 calendar months of the scope are the blocks; each goes to one of **5 folds**, balancing the
       hours that can actually host windows after the real-event exclusions (greedy, largest first; then SEP
       fraction). No synthetic test set: models are tuned by group k-fold, retrained on all folds and tested
       on the real gold set. Each window has a **visible span of 14 days** (what the models see = the M2
       crop), entirely inside one month and ≥ 2 days from its edges; only the warm-up before it (invisible
       to the models) may come from the previous month. Onset at 3–8 days into the visible span (≥ 72 h
       before, ≥ 144 h after: the M1 window fits; M1 training anchors therefore lie in
       [visible start + 72 h, visible end − 144 h]). Months whose hosts are all excluded go to the folds
       with the fewest months (they only give null data).
     - **Warm-up of 43 days (fixed in the review of 24/11).** The baselines and flags recomputed on a window
       must equal those of the real table, or the models are trained on x_rel slightly different from what
       they will see on the real series. `sep_flag` uses a 14-day rolling median and a 14-day rolling median
       of the deviations (MAD) → 28 days of history; the causal 14-day baseline leaves out the `sep_flag`
       hours → 14 days more. Check on the real data (plain windows vs real table): with 15 days the `gcr`
       x_rel differed in 14 % of the hours by up to 1.8 % (the size of a small FD); with 29 days in 2.6 %,
       by up to 0.16 %; with 43 days identical (float32 rounding only). Test
       `test_plain_windows_have_the_derived_columns_of_the_real_table`. The window is cut at the start of the
       table when needed, as in the real pipeline. The V5 injector study (21 days before the onset) had the
       same limitation: its numbers may move slightly; the B1 check on this dataset (0.70 vs 0.73 above 5 %)
       suggests the effect is small.
     - **Real events to keep out of the hosts: read from catalogue files listed in the config**
       (`dataset.exclude_catalogues`, columns onset + optional depth, any detector) plus the reference FDs.
       v1 (24/11): B1 on `gcr` at −3 %. **30/11 (current config):** hosts kept away from B1 `gcr` at its
       calibrated threshold, −3.5 % (17 candidates, config `detection`, §7.4); ignore labels also from two
       low-threshold catalogues **with `labels_only: true`** (anchors within ±48 h *ignore*, no host excluded,
       not in `near_real`), both at ~1.5 false alarms per month in the mirror test: B1 `gcr` −2 %
       (`scripts/02_baseline_detection.py --channel gcr --threshold -0.02 --out
       results/tables/candidates_B1_gcr_low.csv`, 28 candidates) and B2 `gcr` T > 6
       (`scripts/12_b2_catalogue.py --threshold 6 --out results/tables/candidates_B2_gcr_low.csv`, 31
       candidates, 14 of them more than 3 d from every B1 candidate at −3 %). Why labels only: about half of
       their events are probably false alarms (at T > 6 the mirror test counts as many false alarms as real
       candidates, 27 vs 26 in 16.3 months), and as host exclusions they would halve the negative windows
       (with B2 T > 6: 767 possible starts of the negative windows instead of 2,808, 5 months instead of 13;
       with B1 −2 %: 1,369, 7 months). The risk to avoid (a real FD among the negatives teaches the model
       that an FD is negative) only needs the *ignore* label. Measured with `dataset.prepare` and a
       1,200-window build: possible starts 2,952 (FD) / 2,808 (negative), 13 of 20 months with negative
       windows (v1, B1 at −3 %: 2,963 / 1,989, 10 months); usable host hours per fold 549–596 (v1 473–525);
       ignore share of the hours 24–27 % in the SEP-only / plain windows (0 without the low-threshold
       catalogues, 19–21 % with B2 alone) and 34 % in the FD windows (15 % without them); `near_real` 21 % of
       the null hours (v1 26 %; with the low-threshold catalogues ~40 %, hiding the false alarms of every
       detector compared with them, §7.4). → regenerate (~5 min), note in the LOGBOOK which version trained
       which model. Same for the gold-set events
       once the quiz is done: `dataset.gold_overlap` (or `scripts/10_build_dataset.py --gold FILE`) lists the
       windows within 14 d of a gold event → add the events to the catalogues and regenerate. Rules: FD onsets ≥ 14 d
       from strong real events (deeper than 5 % or without depth, as V5), and on an hour with `gcr` data (an
       onset inside a gap would be a positive no detector can see); SEP-only / plain windows: no real event
       within 3 d of the visible span. 3 d covers the onset error of a catalogue (≤ ~1 d): what must be
       avoided is a real *onset* inside a negative window; a real FD that started before the window only
       leaves its recovery, and "no onset here" is then the correct label (with ±7 d: 1,339 instead of
       1,989 possible starts, 8 instead of 10 months). In every window, anchors within ±48 h of a real event
       are labelled *ignore*. Null data are never filtered by the catalogues; they carry a column
       `near_real` (within 3 d of a real event) for the false-alarm count (§7.4).
     - **Mirror windows = hard negatives (01/12, `synthetic_v3`): 50 % FD, 20 % SEP-only, 15 % plain, 15 % mirror.**
       Why: M1 v1 (trained on `synthetic_v2`) relied on the drop features (permutation importance: AP drop 0.55
       for the drop family, ≤ 0.11 for every other family) and flagged most real decreases: its false alarms on
       the real series (peaks far from B1 / reference events) fall near B2 T > 6 dips (6 of 8 at 0.5 per month),
       none of them probable / certain in the gold set. The anchors near those dips are *ignore* in the builder,
       so M1 never saw a real decrease labelled "no FD". Mirror window = real host with the counts of `gcr` and
       ch8 reflected around their 27-day centred median (`calibration.mirror_table`, as in the mirror test of
       §7.4): real rises become decreases with the real shapes and noise of the slow GCR variations, certainly
       not FDs; every anchor negative (no ignore labels: a reflected real event is a rise). Hosts with no SEP
       flag from 72 h before the span to its end (a reflected SEP would be a deep fake decrease, and "SEP before +
       decrease = negative" is the opposite of the real FDs); ch1 / hi2 are not reflected. Same assumption as the
       mirror test (slow variations symmetric in sign). Small build: a decrease below −2 % (48 h mean vs the 72 h
       before) in 50 % of the mirror windows, 59 % of the plain ones. `synthetic_v2` / `m1_v1` kept for the
       comparison (results/tables/m1_v1/, results/figures/m1_v1/).
     - **Mix of window types (decided 24/11, replaced 01/12 above): 50 % FD, 25 % SEP-only, 25 % plain** (no injection). FD windows:
       SEP before with p 0.5, second FD with p 0.15; SEP-only: SEP injected, no FD. Hosts are sampled
       uniformly among the allowed visible spans of all months (hosts reused many times with new onsets,
       shapes and noise realisations). The real SEP episodes used as templates (amplitudes, time scales:
       a few numbers per episode) come from all months, the gold-set ones left out; this is not a background
       leak between folds. Each window has its own seed (`SeedSequence`), so any change of size
       or order keeps the other windows reproducible.
     - **Content (saved):** for every visible hour: counts and rates of ch1, ch2, ch8, hi2, `gcr`, coverage
       (`n_valid_*`), recomputed baselines / x_rel / z of ch8, hi2, `gcr`, the three SEP flags; NaN hours kept
       (never dropped, §7.1). Electron part = `gcr` − ch8 (`dataset.electron_counts`, added by `load`).
     - **Labels:** stored per event (`events`: true onset, bottom, nominal depth ch8 / `gcr`, observed `gcr`
       depth, shape parameters, ratios per channel, `in_visible`) and per window (`windows`: fold, block,
       type, visible span, SEP parameters, real events in the window). Hourly labels are derived at loading
       time (`dataset.anchor_labels`, config `dataset.labels`): positive ±6 h, ignore 6–24 h, ignore if the
       nominal `gcr` depth < 2 %, ignore ±48 h from a real event, negative otherwise; a positive always wins.
     - **Output:** `data/processed/synthetic_v2/`: `blocks` (months, usable hours, fold), `windows`, `events`,
       `null` (real hours of every month with its fold, unchanged) as Parquet, `hours/fold-<k>-part-*.parquet`
       (2,000 windows per part, ~18 MB), `config_used.yaml`; summary
       `results/tables/dataset_synthetic_v2_summary.csv`. Read with `dataset.load(dir, folds=[...])` (e.g.
       folds 0–3 to train, fold 4 to validate). Not committed; regenerable from the seed.
     - **v1 (24/11, train / val / test 50 / 25 / 25), replaced:** after the exclusions only 3 of the 5 val months
       hosted windows and February 2026 held 65 % of them (62 distinct days); the months with a reference FD,
       the most active ones, are the most excluded, so stratifying by SEP fraction did not balance the usable
       hours. → v2 with folds balanced by usable hours. (Config 2 data of Jul–Nov 2024 as extra hosts: not now,
       decision 24/11.)
     - **v2 (24/11, after the review: warm-up 43 d, FD onsets on data, excluded months spread;
       `python scripts/10_build_dataset.py --check`, ~5 min):** 12,000 windows (6,000 FD, 3,000 SEP-only,
       3,000 plain); usable host hours per fold 473–525; 4 months per fold, 3 of them with windows (the
       months fully excluded — January, June, November 2025, January 2026, the 6 days of July 2026 — only
       give null data); 2,200–2,700 windows and 64–73 distinct visible days per fold; largest month share in
       a fold 0.40–0.68. FD events 6,919 (second FD ~13 %), SEP before 50 %, slow class ~30 %, median nominal
       `gcr` depth ~5 %, ~22 % of the events below 2 % (ignore); `near_real` covers 26 % of the null hours.
       **Check vs V5:** B1 recall on the FD windows 0.70 above 5 % ch8 depth (per fold 0.65–0.81; V5 study
       0.73), 0.87 above 14 %, 0.20 at 2–5 %, 0.09 below 2 % (chance hits on disturbed hosts, as in the study).
     - **Known limits (stated in the report):** hosts are real data, so small unlabelled real FDs can sit
       among the negatives (an FD missed by B1 and by B2 at T > 6 stays negative); slow GCR variations are correlated over
       weeks, and the visible spans of neighbouring months in different folds are only ≥ 4 days apart → the
       out-of-fold numbers are slightly optimistic; the background variety is limited (64–73 visible days
       per fold, hosts reused many times).
3. **Real expert labels = test set only.** Build a small "gold set":
   - tutors' **Yes** + **Maybe** we confirm + catalogue **high/medium**;
   - plus ~10–20 obvious events we label ourselves with a **protocol**: each of us labels the same
     candidate plots independently (FD yes/no/unsure, onset hour, depth), then compare
     (inter-annotator agreement) and keep the consensus. Write the protocol in `data/README` or here.
   - Also "sure negatives": quiet periods with no prediction and no visible dip.
   - Never tune hyper-parameters on it repeatedly (otherwise it is no longer a test set): tune on synthetic/val.
   - **Blind labelling:** we label the gold set **on the RADEM data only**, before running our models and
     without looking at Adel's labels or the NASA simulation; Adel's Yes/Maybe/No are compared afterwards.
   - **Labelling tool (v1, 21/11/2026):** the protocol is implemented as a local HTML quiz
     (`scripts/06_label_quiz.py`). Each panel is 28 days long: the 21 central days are labelled, 4 grey days on
     the left are context and 3 grey days on the right are only there to see the minimum of a late FD. Annotators
     see the combined GCR channel (6 h points; the daily average is drawn only as a guide for the eye, no
     baseline is shown; % relative to the panel median), ch8, and the SEP
     channels (ch1 and hi2, hourly). NASA predictions, detector outputs and SEP flags are not shown. Annotators
     mark onset and minimum, a confidence (sure / probable / unsure), optional tags (two-step, SEP before) and a
     note; slow decreases (CIR-like) are not marked (decision 23/11, §1.2b); "No FD here" records a checked panel. The depth is computed from
     the GCR channel only. Answers are exported as CSV and merged later. The first panel is a practice panel with
     simulated data, not saved. At the call of 23 Nov the tutors accepted to do the quiz.
   - **v1.1 (22/11): blind to dates.** In v1 the x axis showed the dates and the panels were in chronological order,
     so an annotator who knows the events (e.g. a tutor who had judged the same dates in their own analysis) could recognise them from the
     date. v1.1 puts the panels in random order with random codes (`Q-XXXX`), the x axis counts the days of the
     panel (day 1 = first day shown) and the page contains no date at all. The codes are mapped back to the dates
     by `results/label_quiz/label_quiz_v1.1_key.csv` (never sent with the quiz); the CSV of the answers gives
     onset and minimum in hours from the panel start (config `label_quiz.version`, `blind_seed`). Residual bias:
     an expert may still recognise a famous event from its shape or the SEP before it.
   - **Online collection of the answers (prepared 23/11, to be activated with the next quiz version):** so that annotators
     do not have to download and e-mail the CSV, the page gets a *Send answers* button that POSTs the same rows as the
     CSV to a Google Apps Script web app bound to a Google Sheet of the team
     (`scripts/apps_script/label_quiz_collector.gs`): one sheet per quiz version, a log of the submissions, optional
     e-mail with the CSV attached. The CSV download stays as fallback (networks that block Google, offline use).
     An annotator can send several times: only the last send counts (`src/radem_fd/quiz_answers.py`,
     same rule for CSV files e-mailed later). A send is one `received_utc`, not one `submission_id`: the page
     re-sends under the same id (browser storage), so until 10/12 the old and new marks of three annotators
     were counted together. A second name for the same person goes in `label_quiz.annotator_aliases` (10/12:
     "Olivier test 2" = Olivier, same `submission_id`, his revised answers of 08/12); `scripts/07_fetch_quiz_answers.py` downloads the answers with a read
     token kept only in `config/local.yaml`. The page holds only panel codes, so blinding is unchanged; it does
     hold the collector URL and a submit token (stops random POSTs only, not a secret). The intro tells annotators
     that name, background and labels are stored in a Google Sheet of the team. Without `collector_url` in the
     config the page is exactly the offline v1.1 page.
   - **v1.3 (23/11): 7-day tail.** With a 3-day tail the minimum of an FD starting near the end of the white part
     could fall outside the panel (seen while testing). The grey part on the right is now 7 days long; the panels,
     their codes and the labelled parts are unchanged, so the v1.2 answers stay valid. The browser storage key is
     kept at v1.2 (`storage_version`), so annotators who started v1.2 continue in v1.3 with their answers. The
     collector keeps one sheet per version: fetch both (`scripts/07_fetch_quiz_answers.py --version v1.2` and
     `--version v1.3`) and merge them with the key file (same codes in both versions).
   - **Aggregation (proposal 22/11):** each annotator labels alone first (no discussion, to avoid anchoring);
     then events are matched across annotators (onsets within ±24 h), the agreement is measured, and only the
     disagreements are discussed together (adjudication). Final label in levels: *certain* (all annotators,
     at least "probable"), *probable* (majority), *uncertain* (one annotator or still unclear); onset = median of
     the marked onsets, their spread = onset uncertainty. The fraction of annotators is kept as a soft label;
     recall is reported separately on certain and uncertain events.
     **Implemented 01/12** (`src/radem_fd/gold_set.py`, `scripts/18_gold_set.py`, `scripts/19_gold_comparison.py`,
     config `gold`, `tests/test_gold_set.py`): only the v1.3 answers count (decision 01/12; last submission of each annotator);
     marks chained into events when their onsets are within 24 h; one vote per annotator and event (the mark
     closest to the median onset; extra marks counted, e.g. two steps); votes counted among the annotators who
     checked the panel of the event (`n_eligible`); levels as above, with *certain* also requiring no "unsure" and
     at least 2 eligible annotators; `frac` = soft label; onset / minimum / depth = medians, `onset_spread_h` =
     max − min. Pairwise agreement: event F1 (onsets within 24 h) and Cohen's kappa of "FD in this panel" on the
     panels both annotators checked. Comparison with a catalogue, inside the labelled parts of the checked panels:
     recall on certain / certain + probable / all events (one-to-one within ±48 h), onset lag, and precision:
     candidates near a certain / probable event (*agreed*), near an uncertain one (*minority*) or with no mark
     near them (*none*); bootstrap 95 % intervals. Events to discuss together (adjudication): spread > 24 h or an
     annotator with two marks, listed by script 18. After the gold set: `scripts/10_build_dataset.py --gold
     results/label_quiz/gold/gold_events.csv` (gold events out of the training windows), then retrain.
   - **Who is in the gold set (decision 02/12, updated 03/12; to confirm at the call of 4 Dec):** reference = the
     experts' answers only (three at that date; config `gold.exclude_annotators`: the team members, `team-1`–`team-3`
     in the anonymised answers of `data/gold/`). The quiz hides the dates, but the team members answered (02–03/12) after days on the
     candidate figures of B1 / B2 / M1, so they are not blind to the detectors; two of them also agree almost
     perfectly (Claudia–Gaia panel kappa 0.89, tutors among themselves 0.04–0.30). Tutors only: 26 events (4
     certain / 8 probable / 14 uncertain). **Sensitivity check with everyone** (`exclude_annotators: []`,
     outputs kept in `results/label_quiz/gold_everyone/` and `results/tables/summary_comparison_everyone.csv`):
     31 events (2 / 10 / 19), i.e. more events but fewer certain ones; at 18 candidates the recall on certain +
     probable and the strict precision are unchanged for B1 (0.92, 0.65), B2 (0.75, 0.50), `m1_v4` (0.67, 0.44)
     and the logistic baseline (0.75, 0.50); M2 0.58 → 0.67. The comparison does not depend on the team's answers.
     **Update 10/12** (answers of two more experts, 07–08/12, and two revised answers of 08/12, last send only):
     5 experts (`expert-A`–`expert-E` in `data/gold/`, names removed), 25 events (2 certain / 9 probable / 14 uncertain). The quiz gold set is used only for evaluation: the training
     set leaves out the SEP episodes near the reference FDs of the config (`channel_selection.reference_fds`), not
     near the quiz events, so the models were not retrained for it.
     **Other vote counts (12/12, `src/radem_fd/gold_schemes.py`, `scripts/34_gold_schemes.py`, config
     `gold.schemes`, results in §8):** same events and onsets, only the rule that makes an event an FD changes: at
     least 1 or 2 votes, every eligible expert, votes weighted by their confidence, one expert counted twice (strict
     majority, or half of the weight enough), the majority without one expert, weights from the pairwise event F1,
     and Dawid–Skene (1979; per-expert sensitivity and specificity fitted to the votes by EM). Evaluation only: the
     gold set of the report is unchanged.


*Optional extensions (only if time):* self-training (add high-confidence real detections as pseudo-labels and retrain); PU-learning using NASA *Impact* as unlabeled-positive mix — **only as an ablation**, clearly declaring the circularity.

### 6.4 Matching with NASA (final stage)
- For each prediction `t_pred`: look for detected FD onsets in `[t_pred − Δ, t_pred + Δ]`, **Δ = 24 h (main), 12 h (sensitivity)** (tutor's email, §1.2); also report the lag distribution with a wide window (e.g. ±3 days) to see a systematic bias of NASA. The tutors' "Yes" events have their minimum 19–63 h after `t_pred` (§3) → match on the **onset**, not on the minimum.
- **List all candidates in the window** (onset, lag, score), not only the closest one: the brief asks that multiple detections around a CME time are at least identified. Mark the prediction **ambiguous** if there is more than one.
- Status: **confirmed** (FD found), **not observed** (good data, no FD above the detection limit), **undeterminable** (gap, SEP contamination of the GCR channels, i.e. `sep_gcr` — not the ch1 SEP flag, §2.5 —, ongoing recovery of a previous FD). "Not observed" means "no FD deeper than our detection limit" (~4% on daily sums, §3), not "no CME".
- **Groups of predictions:** several CMEs predicted within a few hours → match the group to one FD; do not count it as several hits. In 2025: 247 predictions, 203 distinct predicted times. The matching is **many-to-one** (one FD can confirm all predictions of a group). Groups: a new group starts more than 48 h after the *first* prediction of the current group → 83 groups. Single linkage (48 h after the *previous* one) gives 56 groups, but in active periods a chain lasts days (01–06/01/2025: one chain, 10 predictions, 3 candidates), so it is only an option (config `evaluation.nasa.group_rule`).
- **Null rate:** ±24 h windows around all 2025 predictions cover ~60% of the usable hours → the confirmed fraction means nothing without the rate obtained at random times. Two null models: (1) random times, uniform over 2025; (2) the whole prediction list shifted by ±7–60 days, wrapped inside 2025, which keeps the bursts and the mix of impact types (predictions and FDs both cluster in active periods). p-value = share of the shifts with a fraction ≥ the observed one.
- **Implementation:** `scripts/05_nasa_comparison.py` reads any FD catalogue (column `onset`; it never feeds back into the detector) and writes one table per prediction (status, all candidates in the window, nearest onset and lag, `bad_frac`), one per group, a summary with both null models, and all candidate–prediction pairs within ±72 h for the lag distribution. Undeterminable = no candidate in the window and more than 50% of it without data, without baseline (e.g. 02–06/11/2025: the baseline restarts only 7 days after the gap of 29–31/10) or with `sep_gcr`. The recovery of a previous FD is not used yet. Confirmed fraction = confirmed / (confirmed + not observed).
- **Final catalogue and NASA cases for the tutors (13/12, tutors' request: "a table with the list of NASA detected cases, with the time difference of the predicted impact" for the report, and a RADEM plot of each case, not for the report):** `scripts/35_final_catalogue.py` (`src/radem_fd/final_catalogue.py`, config `final`) for every detector of `final.detectors` (B1, M1): `results/tables/final_<det>_catalogue.csv` (every FD: depth below the pre-event level, minimum, main phase, recovery, SEP context, NASA predictions within ±24 h, nearest gold event), `final_<det>_nasa_cases.csv` and `.tex` (one row per confirmed prediction of the types of `final.impact_types`, as counted in Table I: CME start, predicted arrival, FD onset, Δt = onset − predicted arrival, depth; predictions confirmed by the same FD share its number) and `results/figures/nasa_cases_<det>/` (one figure per case, `plotting.plot_fd_detail`). It only reads the catalogues and the script-05 tables. Impact cases: B1 22 predictions confirmed by 10 FDs, median Δt +7.5 h; M1 16 by 7 FDs, median +1.2 h (B1 onsets are about 10 h late on the gold set, §8, so its Δt are late by about as much).
- **First result (B1 on `gcr`, threshold not calibrated yet, §7), ±24 h:**
  - per prediction: Impact 21 / 56 confirmed (37.5%) against ~10% by chance (both null models; ratio ~4, p < 0.001); Minor Impact 10% and Glancing Blow 13%, i.e. at chance level;
  - per group: groups whose strongest prediction is an Impact 12 / 32 (37.5%) against 13% (p ≈ 0.001); Glancing-only groups 2 / 31 (6.5%, below chance);
  - per FD: 15 of the 17 candidates have a prediction within ±24 h, against 58% expected (p ≈ 0.003);
  - at ±12 h: Impact 19% against 5%;
  - 14 predictions undeterminable: SEPs of 28/02–02/03, 22/08, 22/10 and 21/11, and 02–06/11;
  - caveats: the two candidates of 01/01 and 03/01 are probably baseline-lag artefacts (§2.5) and confirm 7 predictions of early January; the onset of B1 is the first hour in which the 24 h centred mean is below −3%: the centring moves it earlier (up to ~12 h), the threshold later (the drop must reach −3% first). A first two-segment fit on the hourly data puts the start of the drop 3–25 h before the B1 onset for the four large FDs, all in SEP tails. So the lags (median −1.6 h for the confirmed Impact) are not reliable yet.
- **Rerun 22/11 (B1 on `gcr` = ch8 + e3–e7, all of Config 2, 329 predictions), ±24 h:** Impact 25 / 78 confirmed
  (0.32) against 0.08 by chance (both null models, p 0.001); groups with an Impact 14 / 43 (0.33) against 0.12;
  Minor Impact 0.07 and Glancing Blow 0.15 (p 0.008, only per prediction; Glancing-only groups 0.07, below
  chance); per FD 18 of 23 candidates have a prediction within ±24 h (0.78 against 0.52, p 0.006); 19
  predictions undeterminable. ±12 h: Impact 10 / 74 (0.14) against 0.04. Median lag of the confirmed Impact
  predictions +11.5 h (onset after t_pred), still affected by the onset caveats below. Same numbers as the run of
  21/11 (Claudia).
- **Calibrated thresholds (30/11, config `detection`, 0.5 false alarms per month, §7.4), ±24 h:** B1 `gcr` at
  −3.5 % (17 candidates): Impact 22 / 79 (0.29 against 0.06 by chance, p 0.001), groups with an Impact 13 / 44
  (0.30), per FD 16 of 17 (0.94 against 0.53, p 0.001); B1 ch8 at −4.75 % (14 candidates): Impact 23 / 79
  (0.30); B2 `gcr` at T 9.5 (18 candidates): Impact 17 / 79 (0.22 against 0.07), per FD 15 of 18 (0.83). Fewer
  candidates confirm fewer predictions by construction (§8): compare the fractions with their null rates.
- **Tolerance sensitivity (03/12, config `evaluation.nasa.tolerances_h: [24, 12, 36, 48]`):** ±24 h stays the main
  tolerance (chosen before looking at the data, tutors' email); 12 / 36 / 48 h are sensitivity, each with its own
  null rate. Impact groups confirmed at 12 / 24 / 36 / 48 h: B1 `gcr` 9 / 13 / 13 / 15 of 43, `m1_v4` at 18
  candidates 8 / 12 / 16 / 17 of 44 (chance 0.06–0.18); ratio to chance 2.2–3.6 at every tolerance for both (B2
  1.8–2.3, p 0.03–0.14). 24 → 36 h gains more than chance (FDs 25–30 h before the predicted arrival, see the
  superposed epoch result below), 36 → 48 h mostly chance. Report: ±24 h in the text, ±36 h in one sentence, the
  full table in the appendix.
- **Good matches and lag histograms (04/12, `scripts/27_nasa_lag_distribution.py`):** one lag per
  **group** of predictions (48 h groups of script 05; bursts of forecasts of one event, often several CMEs with the very
  same predicted arrival, count once): lag = nearest FD onset − the prediction of the group closest to it
  (`evaluation.group_lags`; matched = group status `confirmed` of script 05, checked equal); group type = strongest
  type; undeterminable groups left out. Chance level = same rules on the prediction list shifted by ±7–60 d. Because the
  lag is taken to the closest prediction of a group, the chance curve is peaked at 0 too (groups span up to 48 h):
  compare with the dashed line, not with a flat level. Catalogues: B1 `gcr` (−3.5 %, 17 candidates), B2 `gcr` (T 9.5,
  18), M1 `m1_v4_far1` (26) and, as reference, the **gold set** (26 events, all levels): its onsets are marked by the
  annotators, so they carry no detector onset bias (onset vs gold, median: B1 +13 h, B2 −8.5 h, M1 −3.5 h, script 21).
  Figures in `results/figures/nasa_lags/` (per catalogue: all / Impact / Minor Impact + Glancing Blow with the same y
  scale; misses of the Impact groups; `median_lag_Impact.png` = median per catalogue with its 95 % interval); tables
  `results/tables/nasa_good_matches_Impact_tol24h.csv` (Impact groups × detectors: NASA arrival, onset, lag, or nearest
  onset if missed), `nasa_lags_tol24h_stats.csv`; median lag also in `summary_comparison.csv` (script 21). ±24 h:
  - Impact groups matched (chance) — median lag [95 % bootstrap] — FD after the prediction — MAE: B1 13 / 43 (3.6),
    +2.0 h [−4, +12], 8 / 13, 8.3 h; B2 9 / 44 (4.2), +4.0 h [−15, +13], 7 / 9, 8.7 h; M1 14 / 44 (6.2), +1.9 h
    [−8, +8], 8 / 14, 9.5 h; gold 13 / 43 (5.8), +3.2 h [−11, +10], 8 / 13, 10.3 h (MAE of chance-only lags 12 h).
    19 of the 44 Impact groups are matched by at least one detector.
  - **Does NASA predict too early or too late?** No detectable systematic error: all medians are +2…+4 h (FD slightly
    after the predicted arrival), every interval contains 0, sign tests p 0.18–0.79; with the gold onsets (no detector
    bias) +3 h [−11, +10]. A bias, if any, is below ~10 h, smaller than the scatter of the single forecasts (MAE
    8–10 h). The median is the statistic to quote (robust to the chance matches spread over the window and to single
    ±20 h lags, with 9–14 lags per detector); mean and median agree within 2–4 h here. Caveat: the ±24 h window
    truncates the lags, and the tolerance sensitivity (FDs 24–36 h *before* the predicted arrival, above) hints at a
    few late forecasts outside it.
  - Minor Impact + Glancing Blow groups: at chance level (B1 5 / 69 vs 5.7, B2 8 / 69 vs 5.9, M1 7 / 69 vs 8.4,
    gold 13 / 71 vs 8.7).
  - Impact misses with an FD within ±48 h: B1 2 / 30 (1.6 by chance), B2 5 / 35 (2.5), M1 6 / 30 (3.2): a few FDs just
    outside the tolerance, most misses have no FD within days.
- **Relevant FDs in detail (04/12, `scripts/extra/28_fd_details.py`, config `evaluation.fd_details`):**
  gold-set events (annotator onsets) with a NASA Impact forecast within ±24 h; shape from `evaluation.fd_profile`
  (depth below the median x_rel of the 72 h before the onset, 24 h running mean without `sep_gcr` hours; main phase =
  onset → minimum; half recovery = minimum → half of the depth recovered, with the share of SEP-masked hours in
  between); figures `results/figures/fd_details/` with captions in `captions.md` (physics only from Cane 2000 and
  Hajdas et al. 2025, checked 04/12), table `results/tables/fd_details.csv`. Four events (the first three certain for 3 / 3 annotators, the fourth probable):
  - **05/01/2025** — SEP before (ch1 ×1600), onset in the SEP decay, −8.0 % in 24 h (Cane 2000: maximum depression
    within about a day); SEP + decrease → CME-driven shock, not a corotating stream (Cane 2000, §3.1). Back at the
    pre-event level in ~2 d (faster than the 3–10 d of isolated FDs), then the rate keeps rising: superposed on the
    recovery of the late-December decrease (Cane 2000, Fig. 7), own recovery not separable. NASA Impact +8 h; B1 +5 h,
    B2 −3.5 h, M1 −4 h.
  - **23/10/2025** — SEP before (ch1 ×580); the decrease starts with an abrupt drop of the SEP channels (Cane 2000,
    Fig. 5: low-energy particle drop on entry into the ejecta; not confirmable without solar-wind data); −13.9 % in
    28 h, incomplete recovery (plateau at −9…−10 % until the gap of 28/10; the rise of 25/10 coincides with a small ch1
    bump, possible residual SEP). Not a clear two-step profile. NASA Impact +10 h; B1 +2 h, M1 −14 h, B2 none.
  - **27/04/2026** — no SEP (ch1 ×2); −9.1 % in 27 h, half recovery 75 h (e-folding ~4.5 d, within 3–10 d); FDs
    without accelerated particles ↔ less energetic CMEs, or observer geometry (Cane 2000, §3.1, §2.2). 8 forecasts,
    NASA Impact +3 h; B1 +14 h, B2 +2.5 h, M1 −2 h.
  - **25/02/2025** — the deepest (−17.4 %, main phase 42 h; spacecraft see larger FDs than neutron
    monitors, ~×2, Cane 2000 §3.2), onset at the SEP peak (ch1 ×1400; gold onset spread 63 h, probable), recovery
    hidden by the SEP of 28/02 (59 % of the hours to half recovery masked: half recovery not usable). NASA Impact +16 h.
  - Figure fixes after the check on the articles: ch1 = protons ~4–10 MeV (PSD bin 1 with the cruise matrix, Hajdas et
    al. 2025, Tables 3 and 11; the label said ~6–9 MeV, also in `plot_psa_event`); the GCR panel is x_rel vs the 14-day
    baseline with the pre-event level drawn (it was shifted to the pre-event level with a "baseline" label).
- **All M1 FDs with a NASA forecast (06/12, `scripts/extra/28_fd_details.py --catalogue M1`):** the 18 onsets of
  `m1_v4_far1` (26 candidates) with at least one NASA prediction of any type within ±24 h (they confirm 21 groups:
  some FDs fall between two groups), same figure as the chosen events with the M1 onset as reference and the gold-set
  onset as an extra line; `results/figures/fd_details_M1/` split in `in_gold_set/` (13) and `not_in_gold_set/` (5, to check), `results/tables/fd_details_M1.csv`. 13 of the 18 are in
  the gold set (4 certain, 5 probable, 4 uncertain); the 5 others are mostly shallow (−0.5 to −8.5 %). Depth from
  `fd_profile`, now with `measurable` = False when the 72 h before or the 48 h after the onset are mostly missing
  (02/11/2025: onset just before the gap of 02–07/11, depth not measured). The NASA reference prediction is now the
  strongest type among the predictions within ±24 h (before: within the whole 48 h group, e.g. an Impact 42 h away);
  the four chosen events are unchanged.
- **Aligned spacecraft (06/12 Solar-MACH check, 10/12 data; `results/solar_mach/README.md`):**
  RADEM alone cannot tell, for a NASA Impact prediction without an FD at JUICE, a CME that missed JUICE from a wrong
  arrival time or a CME without a measurable FD. A spacecraft near the same radial line from the Sun can. 06/12
  (Claudia): positions from JPL Horizons, spacecraft within 10° of JUICE for 4 of the 25 Impact groups without an FD
  within ±24 h. 08/12 (tutors): Mars Express summary plot (Dec 2024), link to the STEREO beacon plots, BepiColombo
  data later. 10/12 (Gaia, `scripts/31_other_instruments.py`, `src/radem_fd/insitu.py`, config `other_instruments`):
  - Expected arrival at the other spacecraft: each CME keeps its mean speed from the Sun to JUICE (launch time from
    the DONKI id, its own predicted arrival at JUICE), transit time ∝ distance, window ± 24 h (NASA arrival errors
    SD 15–20 h, CMEs change speed on the way). FD rows (no launch time): radial transit from JUICE at 300–800 km/s.
  - STEREO-A (field + proton moments, hourly; level 2 1-min merged in 2024–2025, PLASTIC level 2 + beacon field in
    2026): CME signature = shock (jump of speed, field, density) and/or ejecta (strong smooth field, proton temperature
    low for the speed). By eye, written in the config with a one-line note.
  - Result: 04/01/2025 (−17°) **yes** (shock 03/01 21 h, then 1.5 d of cold, slowing plasma; at JUICE the FD comes
    40–49 h after the prediction, after a large SEP); 24/05/2026 (+10°) and 06/06/2026 (+18°) **no** (fast-stream
    tail / hot wind); 10/12/2024 (+8°) **unclear** (small compression, then hot fast wind). The 04/01/2025 CME reaches
    STEREO-A (0.97 AU) ~2 d before the FD at JUICE (0.64 AU): not necessarily the same CME (3 CMEs in the row). The
    FD of 29/12/2024 without prediction is gone with the catalogues of 10/12 (the nearest B1 onset, 31/12 06 h, is 2 h
    from a Glancing Blow prediction), so the opposite-case table has 3 rows (05/02/2025 Psyche +1.2°, 16/03/2025,
    03/07/2026 Parker Solar Probe +4.9°), none with STEREO-A data. Mars Express
    (10/12/2024, +0.1°): counts only, nothing distinctive in the window; its background ×10 on 18–20/12 comes with an
    SEP at JUICE (16–19/12), so both see the same energetic particles, not that CME.
  - Reading: too few dates for a conclusion. Of the 4 Impact groups covered by STEREO-A, one CME is seen (and JUICE
    has an FD 40–49 h late), two are not seen, one is unclear. STEREO-A is 8–18° from JUICE and can see another part
    of the CME (or miss it while JUICE is hit), so one spacecraft per date does not settle a case alone.
  - **Next for Mars (decision 10/12): MAVEN, not more MEX.** The MEX plot of the tutors stays a visual comparison
    only (counts, no field, no plasma moments). MAVEN orbits Mars like MEX, so its Stonyhurst longitude is the same
    (orbit of a few thousand km at 1.59 AU: difference < 0.001°); Solar-MACH lists it under "Mars". It has a
    magnetometer (MAG), solar-wind ions (SWIA) and energetic particles (SEP), i.e. the same CME criteria as STEREO-A
    can be applied. Data: daily "in-situ key parameters" files on NASA SPDF (public, no account),
    https://spdf.gsfc.nasa.gov/pub/data/maven/insitu/kp-4sec/cdfs/2024/12/ (e.g. `mvn_insitu_kp-4sec_20241201_v26_r01.cdf`;
    also `mag/`, `swia/`, `sep/` folders next to `insitu/`). Care: MAVEN spends part of each orbit inside the Martian
    bow shock / magnetosheath, where field and plasma are not the upstream solar wind: keep only the upstream
    intervals (e.g. from the spacecraft position / region flag of the key-parameter files) before hourly means.
    Plot the whole of December 2024 (same dates as the MEX plot) with the expected window at Mars (11–14/12) and the
    RADEM SEP of 16–19/12 marked, reusing `insitu.py` (a reader for MAVEN) and `plotting.plot_insitu_check`; one row
    "Mars (MAVEN)" in `aligned_spacecraft_check.csv` via config `other_instruments`. Real MEX data (ASPERA-3, ESA PSA,
    COSMOS account) only optional: particles and plasma, no field. Tell the tutors that MAVEN was used for Mars.
  - **Update 10/12 (Paolo): Solar Orbiter, Parker Solar Probe, MAVEN.** Solar Orbiter (MAG + SWA/PAS) and Parker
    Solar Probe (FIELDS + SWEAP) as hourly field + proton moments from NASA SPDF COHOWeb (public, one CDF of ~170 kB
    per month; `insitu.read_coho_hourly` / `coho_hourly` / `spacecraft_hourly`, config `other_instruments.coho`);
    script 31 now handles every spacecraft with a reader, and the weak alignments (10–30°) of Solar Orbiter and
    Parker Solar Probe are kept too (`weak_spacecraft`): 15 rows instead of 10. First by-eye reading (config
    `assessment`, to be checked by the team): Solar Orbiter 31/03/2025 (−8°) **no** (fast hot stream 650–770 km/s,
    field missing 29/03 17 h – 31/03 23 h), 10/12/2024 (−27°) **no** (trailing edge of a fast stream); Parker Solar
    Probe 17/05/2025 (+8°) **unclear** (compression on 16/05 11–14 h: V 375 → 455 km/s, Np ×3.5, |B| ×2, Tp ×4,
    then a data gap), 24/04/2025 (+15°) **unclear** (shock-like jump 24/04 06–08 h, short), 31/03/2025 (+14°) and
    13/06/2025 (+17°) **unclear** (data gaps; near perihelion), 19/04/2025 (+17°) **no**; 03/07/2026 (+5°, FD row): the
    COHOWeb files of June–July 2026 have no values yet (FIELDS level 2 is public up to 30/04/2026). None of the
    aligned (≤ 10°) Impact groups without an FD shows a clear CME at the other spacecraft.
    **MAVEN cannot give the upstream solar wind in the window at Mars (11–14/12/2024).** In-situ key parameters
    (SPDF `kp-4sec`): apoapsis 2.3 R_M near the terminator (X 0.23 R_M on 10/12), inside the nominal bow shock
    (Vignes et al. 2000 conic, `insitu.outside_mars_bow_shock`): 0 % of the samples upstream on 10–11/12, 1 % on
    12/12, 9 % on 13/12, 16 % on 14/12 (4 h with ≥ 50 % upstream samples); with a 10 % distance margin none before
    18/12 (6 %). The apoapsis moves to the dayside during December (27 % upstream on 20/12, 34 % on 31/12). Inside
    the magnetosheath a CME would still raise field and density, but that cannot be compared with STEREO-A or JUICE in
    the same way; Mars stays at the MEX plot (unclear). The MSL/RAD surface dose rate (PDS) would show an FD at Mars
    directly; its December 2024 data were not checked.
- **Graded validation (better than yes/no):** for each prediction take the max detector score in the window → probability-like confidence, with a null distribution from random windows without predictions.
- **Superposed epoch analysis (cheap and robust, good for the report):** **median** x_rel with SEPs masked (the mean is dominated by SEP peaks, §3), aligned on `t_pred`, separately for *Impact* and *Minor+Glancing*, with a null from random times. Shows the mean FD profile and the mean lag even if single events are buried in noise.
  **Done 03/12** (`src/radem_fd/epoch.py`, `scripts/25_superposed_epoch.py`, config `evaluation.epoch`, `tests/test_epoch.py`;
  figure `results/figures/superposed_epoch.{png,pdf}`). Events = groups of predictions (48 h, as script 05), reference
  time = earliest prediction of the strongest type; x(τ) = rate(t + τ) / level − 1 from −3 d to +7 d, level = median of
  the 72 h before t without SEP-flag hours (≥ 36 valid hours, otherwise the event is dropped: 5 of 44 Impact events,
  all with a long SEP before the arrival, 4 of them with a B1 FD); gaps and `sep_gcr` hours left out after t
  (`--strict-sep`: every SEP flag). W = mean of the median curve over +12…+48 h (wider than the arrival-time errors,
  which smear the average profile but keep its area); 95 % interval by bootstrap over the events; chance level = the
  same construction on the event list shifted by ±7–60 d (1000 draws, keeps the clustering) and on uniform times.
  The chance band is not centred on 0 (median W +0.3 %, rising to ~+1 % at +7 d: after a random time the rate tends
  to rise, recoveries of earlier decreases) → compare with the band, not with 0. Results (W, 95 % interval; chance
  5–95 %; one-sided p, shifted lists):
  - Impact (39 events): W −0.88 % [−1.64, −0.18], chance [−0.21, +0.76], p 0.001; median curve minimum ~−1.2 % at
    +1.6 d, back inside the band at +3 d. Minor Impact (22): +0.52 %, p 0.75; Glancing Blow (37): +0.20 %, p 0.41 →
    on average only the Impact predictions are followed by a GCR decrease (as the per-type NASA comparison).
  - Impact split by a catalogue (onset within ±72 h): with a B1 `gcr` FD (12) −3.58 %, without (27) −0.04 %
    [−0.71, +0.51], chance [−0.45, +0.89], p 0.20; with an M1 (`m1_v4_n18_as_B2_gcr`) FD (16) −2.75 %, without (23)
    +0.03 % [−0.54, +0.61], p 0.22. The whole average decrease comes from the events with a detected FD; relative to
    the chance median the events without one are at −0.3…−0.4 % (not significant), with a 95 % bound of about −1 %.
    → mostly (B): most Impact predictions without a detected FD give no FD above ~1–2 % at JUICE; hidden FDs, if any,
    are rare or shallow (their average contribution in the window is below ~1 %; e.g. below ~2 % if half of these
    events had one). With a ±24 h split the events "without" dip slightly (−0.2 %, p 0.05–0.09): FDs detected 24–72 h
    from the predicted time stay in that group (expected selection effect), hence the ±72 h split as reference.
  - Same conclusions with every SEP-flag hour left out after t (Impact −0.68 %, p 0.001; without B1 −0.08 %, without M1
    −0.04 %, p 0.16–0.18). Pointwise band: single excursions (Minor Impact +2 % at +5…+7 d, Glancing Blow −1.3 % at
    +6…+7 d) are expected over 240 lags and not interpreted. Power computed beforehand: per-event scatter of W 2.0 %
    (3,281 random times), i.e. 0.30 % for 44 events, 0.37 % for 30.
  - Independent check (Claudia, 03/12, not merged): reference time = mean of the predictions of the strongest
    type, level without `sep_gcr` hours only, chance from uniform times → same conclusions (Impact −0.48 %, p 0.01;
    Impact without a candidate within ±24 h +0.20 %, p 0.33). Of the 7 / 32 events "without" that dip below −1.5 %
    (6.2 expected by chance), 5 have a detected FD 25–63 h from the predicted arrival: the selection effect of the
    ±24 h split noted above.
- **Onset refinement (secondary goal):** around each candidate, fit the parametric profile (onset, depth, fall time, τ) to the **hourly counts** with a Poisson likelihood → onset ± uncertainty (profile likelihood or bootstrap). Lag = onset − t_pred.
  *Optional (later):* fit the local background (level + linear slope) together with the profile, instead of taking it from the rolling median of §5 step 8. Useful when the GCR level drifts (e.g. Jul → Nov 2024) or a previous FD is still recovering.
- Detections without any prediction: CIR (27-day recurrence, no SEP) or CMEs not modelled by NASA → interesting for the report.

---

## 7. Detectors and models
Ladder from simple to complex; each step must be compared to the previous one with the same metrics (§8).

| ID | Method | Training | Notes |
|---|---|---|---|
| **B0** | The tutors' method applied to our data: daily sums of ch8, baseline (Adel's "previous 14 days, no peak" = mean of the days below their mean over D−13…D−1; reconstructed, not confirmed by him), % deviation, threshold. Two versions: **B0-literal** (as Adel: missing minutes count as 0) and **B0-gaps** (missing minutes = NaN, rate = counts / valid minutes) → shows how much of the gain comes only from handling gaps | none | the "standard baseline" to beat; it does not need to match Adel's numbers before July 2024 (§4). Implemented 21/11 (`src/radem_fd/baseline_b0.py`, config `b0`; check in `notebooks/02_reproduce_tutor_plots.ipynb`). The "no peak" baseline keeps only the low half → ~1.7% below the 13-day mean, depths underestimated; after a gap the literal baseline collapses to the partial day. Detector: baseline frozen at the onset day, threshold −2 % for ≥ 2 days (B0-gaps at 0.5 false alarms per month, config `b0.threshold` since 30/11, §7.4; was −5 %, ~0.1 per month). Whole scope: B0-gaps 4 candidates (the 4 reference FDs), B0-literal 5 (gap of 22/12/2025 as a −100% FD; Oct FD −100% instead of −12%). Catalogues saved 22/11 in `results/tables/candidates_B0_{literal,gaps}_ch8.csv`; NASA comparison (22/11, ±24 h): B0-gaps Impact 7/77 confirmed (0.09 vs 0.02 by chance, p 0.001), all 4 candidates near a prediction; B0-literal (5 candidates) also 7/77 — B1 on `gcr` 25/78 (0.32). Daily x_rel on all of Config 2 (583 days): days distorted by gaps 42 (literal) vs 0; |x_rel| > 30% on 43 vs 6 days; 1st–99th percentile −100…+822% (plus 7 infinite days after the gap of 23/12/2025 → 13/01/2026, where the literal baseline is 0) vs −7…+29% |
| **B1** | Threshold on smoothed x_rel / z-score with min duration, multi-channel coherence, SEP mask | none | implemented (`detection.threshold_detector`); first run 11/11: ~50 candidates at −3%, 24 h smoothing. On 2025 the −3% threshold is crossed in 15% of the hours → calibrate it at a fixed false-alarm rate; the centred 24 h smoothing moves the onset up to ~12 h earlier → refine on hourly data. Multi-channel coherence with the PSA channels (§2.4). Runs on the PSA hourly table, 2025 only (`scripts/02_baseline_detection.py --channel … --sep-mask gcr|context|none`). With the old context flag it missed the two strongest FDs (56 of 72 and 90 of 96 hours removed). With `sep_gcr` (default): 17 candidates on `gcr`, including the January, February, June and October FDs (onsets marked `onset_in_sep_tail`, §2.5); 19 on ch8. NASA comparison (`scripts/05_nasa_comparison.py`, §6.4), Impact predictions at ±24 h: 37.5% confirmed on `gcr` and 31% on ch8, against ~10% by chance. **Rerun 22/11 on all of Config 2 (`gcr` = ch8 + e3–e7):** 23 candidates on `gcr` (onsets of the reference FDs 06/01 03 h, 26/02 07 h, 03/06 10 h, 23/10 17 h; the FD of 18/11/2025 is now found), 27 on ch8; SEP hours in scope: `sep_flag` 8.8%, `sep_gcr` 1.8%, `sep_tail` 3.0%. NASA comparison rerun 22/11: Impact 25/78 confirmed (0.32 vs 0.08), 18 of 23 candidates near a prediction (§6.4). **Calibrated 30/11 (§7.4):** −3.5 % on `gcr`, −4.75 % on ch8 at 0.5 false alarms per month (config `detection.b1`, default of `scripts/02`): 17 candidates on `gcr` (the 11 deeper than 5 % kept, onsets 0–7 h later), 14 on ch8; Impact 22/79 confirmed on `gcr` (0.29 vs 0.06, §6.4) |
| **B2** | **Matched-filter bank / likelihood-ratio test with a local background** (spec 24/11; **phase 1 implemented 27/11**: `detection.matched_filter_scan`, `matched_filter_bank`, `b2_candidates`; tests `tests/test_b2.py`). For every candidate onset hour t0, weighted least squares on the hourly rate y = N / n (counts per valid minute) of one channel, in the window [t0 − 72 h, t0 + 168 h): y_i = b0 + b1 (t_i − t0) − c s_i, Var(y_i) = φ r_i / n_i (φ = 1.25 on `gcr`, 1 on ch8; r = 7-day centred median, used only in the weights; Gaussian approximation of Poisson); s = unit-depth template (linear fall, then exponential recovery, averaged over each hour). Score T = ĉ / sd(ĉ) = likelihood-ratio statistic of "FD with this shape at t0" vs "background only", one-sided; depth = ĉ / b̂0. Level and slope are fitted together with the amplitude (nuisance parameters: T ~ N(0, 1) under Poisson noise whatever the background); the spec's level from [t0 − 72 h, t0) only is a possible variant, not tested. The window is the same for all the templates, so the scores of different shapes at one t0 compare the same data (per-template windows made the onset early by ~60 h in simulations). Bank: fall 3 / 10 / 30 h × τ 1 / 2.5 / 6 d (9 templates; the 100 h main phase was dropped on 29/11, see below); score = max over the bank. Over the injector ranges (fall 2–120 h, τ 1–12 d) the best template keeps ≥ 94 % of the score of the exact shape, as with the 100 h templates (a slow ramp scores even higher with a shorter template at a later onset, because the start of the ramp is absorbed by the background); the spec's bank (fall 6 / 24 / 72 h × τ 2 / 5 / 10 d) gives ≥ 95 %. Masked hours (gap, `sep_gcr`) get weight 0, never 0 counts; no score with < 24 valid hours before t0 or < 50 % of the template energy on valid hours. Candidates = one peak per run above the threshold of §7.4, peaks < 48 h apart merged; onset = t0 of the peak. **Phase 2 (27–29/11)**, `detection.poisson_fd_fit`: around each candidate, Poisson likelihood of the hourly counts, μ_i = n_i exp(b0 + b1 u) (1 − A s_i) (log-linear background, s averaged over each hour), in a fixed window [onset − 168 h, onset + 264 h); profile likelihood of the onset t0 on a 3 h grid from −96 h to +24 h around the phase-1 onset, refined to 0.5 h near the best point; overdispersion φ = Pearson χ² / dof (≥ 1); intervals {Λ ≤ 1} (68 %) and {Λ ≤ 3.84} (95 %) with Λ = 2 Δℓ / φ; depth error from the Fisher information × φ. `reliable` = main phase not at its bounds (1 / 120 h), 95 % interval not at the edge of the search, φ ≤ 2.5. On 155 V5 injections into the real `gcr` counts: median onset error +1 h (phase 1 +7 h), mean absolute error 11 h when phase 2 is used only if reliable (phase 1 16 h); a tail of early onsets (fitted ramp too long, 17 % beyond 24 h); intervals far too narrow (coverage 25 % for 68 %, 46 % for 95 %: t0 is not a regular parameter and the real shapes are not in the model) → the onset uncertainty comes from the error quantiles of the injections. **Catalogue** `scripts/12_b2_catalogue.py` (onset = phase 2 if reliable, else phase 1; threshold from §7.4) → `results/tables/candidates_B2_<channel>.csv`; figures `scripts/extra/04_plot_candidates.py --detector B2` (fitted model and background, phase-1 score, both onsets). Config 2, `gcr`, T > 9.5: 18 candidates, 14 with the onset from phase 2; NASA Impact confirmed 17/79 at ±24 h (B1 `gcr`: 25/79 with 23 candidates). **Variants (29/11, `scripts/extra/13_b2_variants.py`, same V5 injections for all, each at its own threshold, §7.4):** bank without the 100 h main phase = as many or more FDs at every rate (0.25 / month: 39 more FDs above 3 % depth, none lost; 0.5: 3 / 3; 1: 11 / 2) → adopted; rejected because they lose more FDs than they gain (at 0.5 / month, FDs above 3 %): shape filter (best template falls longer than it recovers, 31 lost / 0 gained: 17 % of the V5 shapes have a main phase longer than the recovery e-folding time; on the real series it would also drop the FDs of 05/01/2025, 26/02/2025 and 23/10/2025, whose best template is 30 h / 1 d), `sep_flag` masked too (50 / 1, recall with an SEP before 0.78 → 0.53), quadratic local background (37 / 17: the robust std of T on quiet hours falls from 3.8 to 2.3, but the parabola also absorbs the slow part of the FDs), longer `sep_gcr` on the ch1 decay (§2.5). Errors seen in the figures: slow background waves without SEP (07/11/2025: fitted fall 90 h with a 6 h recovery), SEP decay below the hourly threshold of `sep_gcr` (02–03/03/2025), SEP not flagged after the long gap (19/01/2026, fixed by the fallback reference of §2.5). **Two detector heads (30/11)**, `detection.matched_filter_parts`, `coherence_z`, `calibration.b2_parts`: ch8 (proton head, ~387 counts/h, φ 1.03) and the electron part of `gcr` (e3–e7, `dataset.electron_counts`, ~2,700 counts/h, φ 1.29) have independent counting noise (correlation of the hourly differences 0.004). At every hour both are fitted with the template chosen on `gcr`; coherence z = (d_e − r d_8) / √(σ_e² + r² σ_8² + (s_r d_8)²), r = 0.925 ± 0.072 (electron / ch8 depth ratio of the injector, 0.8–1.05). On quiet hours z has robust std 0.97 and |z| > 3 in 0.3 % of the hours (Gaussian: 0.27 %): the slow GCR variations are common to both heads and cancel, unlike in T (robust std 3.4). All 18 real candidates are coherent (|z| ≤ 2.1), so they are real GCR variations seen by both heads (this does not separate FDs from slow waves). As a veto (|z| > 3 or > 4) it changes neither the mirror false alarms nor the real candidates nor the SEP-only false detections (9 %), and loses 5 (or 1) injected FDs above 3 % at 0.5 per month: ch8 is too noisy (depth error ~1.2 %) to see that an SEP decay is ~1.35× stronger in ch8 (z ≈ −0.6 for a 3 % drop). Kept as columns of the catalogue (`p1_depth_ch8`, `p1_depth_electrons`, `coherence_z`), in the figures and as M1 features (§7.2); a guard against single-head artefacts not covered by `psa.channel_masks` (none in the present data). **Whitened B2 (03/12, tested, not adopted):** noise model of the slow GCR variations in the fit (`noise.py`, `scripts/extra/26_b2_noise_model.py`, config `detection.b2_noise`, option `whiten` of `matched_filter_scan` / `calibration.Detector`): autocovariance of the relative deviations of `gcr` on quiet hours = white part (1.40 × Poisson) + Matérn 3/2 kernel (amp 4.0e-4 = slow variations of 2.0 %, ℓ 54 h, fit on lags 1–96 h, rms error 3.6 %); its 20 principal modes over the 240 h window enter the background with a Gaussian prior (generalised least squares with the full covariance, mixed-model equations). The score is then calibrated: robust std of T on quiet hours 0.92 instead of 3.79, |T| > 3 in 1 % of the hours instead of 44 %; in simulations with red noise the depth error is honest (scatter / reported 0.99 instead of 5.0) and the depth scatter halves. Expected SNR gain for a Gaussian stationary noise ×1.5–2.1. On the same 1,200 V5 injections at the same mirror false-alarm rate (`scripts/extra/13_b2_variants.py --only whitened`), 0.5 per month (T > 3.5): recall 0.12 / 0.35 / 0.63 at 2–3 / 3–5 / 5–8 % (B2 0.10 / 0.32 / 0.76), slow main phases 0.63 (0.70), SEP-only episodes with a detection 15 % (9 %), median onset error 3 h (7 h); FDs above 3 % gained / lost against B2: 27 / 43 (0.25 per month 23 / 55, 1 per month 27 / 30). Why: it relies on the sharp fall, where the noise is nearly white, and discounts the slow part, where the red noise is strong; real deep FDs with a gradual main phase are exactly slow excursions much larger than the noise (June 2025, −13.6 % over ~3 days: T 21 for B2, 2.9 whitened; also 16/03/2025, 28/01/2026 missed), and sharp SEP decays look like FD falls. B2 OR whitened (max of the two scores in units of their robust std): 0.5 per month 28 gained / 23 lost (recall 3–5 % 0.40, 5–8 % 0.77, onset 4 h) but SEP-only 15 %; not significant (sign test p ~0.6) and more SEP false detections → B2 kept. Possible uses: the whitened score and its onset as M1 features / onset estimate; calibrated depth errors. **Low-threshold catalogue (30/11):** T > 6, 31 candidates (`candidates_B2_gcr_low.csv`), in `dataset.exclude_catalogues` as ignore labels only (`labels_only: true`, §6.3). **Null data (30/11, §7.4):** thresholds T 10–11.5 at 0.5 per month depending on the estimate (*others* gives 0.50 per month at T 9.5) → the mirror one (T 9.5) is kept, in the config (`detection.b2`) since 30/11 | none (template from physics) | the strongest classical competitor and the main input feature of M1. **On the real series** (01/12/2024 → 22/12/2025, `gcr`, hours without SEP flags): robust std of T 3.4 instead of 1, depth scatter ~2 % vs 0.5–0.6 % of counting noise: the slow GCR variations and the neighbouring events are not in the model (upper bound: these hours also contain real FDs) → thresholds only from the data (§7.4), never in units of σ. Window 72 h / 168 h chosen on FDs injected into the real counts: better recall at the same number of candidates than 120 / 240 h and 168 / 336 h (longer windows contain more neighbouring events). Known limits: the onset is late by about half the main phase for slow FDs (simulations: +10 h for 40 h, +65 h for 100 h; the start of a slow ramp is absorbed by the slope); side lobes of the opposite sign a few days before and after strong events. At the same false-alarm rate it has the best recall of B0–B2 (mirror test, §7.4). Replaces the sketch `detection.template_matching` (cross-correlation of x_rel with NaN → 0), removed |
| **M1** | Gradient boosting (`HistGradientBoostingClassifier`) on window features (§7.2), scored at every hour → score series → peak picking (§7.1) | synthetic (dataset builder, §6.3) | NaN handled natively, so no window is dropped (§7.1); interpretable (permutation importance); cheap ablations: B2 score alone (logistic regression) and M1 without the SEP features |
| **M2** | Fully convolutional 1D CNN (dilated convolutions or a small U-Net, non-causal, receptive field ≥ 7 days) on multichannel hourly crops with mask channels; output = per-hour score "onset at this hour" (revised 24/11; replaces "P(onset in window) + onset regression") | synthetic | one pass gives the score series, and the peak is the onset (secondary goal). **Go / no-go Tue 8 Dec:** kept only if it beats M1 in cross-validation (2 folds) at the same false-alarm rate (§7.4); otherwise it is reported as a negative result |
| *opt.* | change-point (ruptures PELT) | none | only if time. Dropped 24/11: Isolation Forest, autoencoder, matrix profile (not aimed at the FD shape; nothing to gain over B2 at this noise level) |

**Recommended main approach (revised 24/11):** B2 + M1 (+ M2 if it passes the go / no-go), trained on
synthetic injections (injector V5, §6.3), all compared at the same false-alarm rate (§7.4), evaluated on
the synthetic data by group k-fold cross-validation (out-of-fold), tested on the real gold set and on
the NASA matching; B0 / B1 as baselines. B2 vs
M1/M2 is the key comparison of the report: for a known shape in Poisson noise a matched filter is close to
optimal, so the gain of the ML models must come from what B2 does not model: onsets in SEP tails (every
strong real FD follows an SEP; B1 recall on V5 0.70 with an SEP before vs 0.76 without), variable shapes
(two steps, slow main phase 0.58, plateau) and partly masked windows → report recall split by these
classes. **The models are trained before the gold set exists** (decision 24/11): training, tuning and
thresholds use synthetic data only; the gold set is only a test set (§6.3).

**Re-evaluation of the models (24/11) — what changed and why**
- **Input relative to the local level, not x_rel.** x_rel (causal 14-day baseline) carries the slow GCR
  variability: 2.0 % per day on `gcr` vs 0.7 % relative to the neighbouring days (§3). B2, the M1 features
  and the M2 input are taken relative to the level just before the anchor (or the crop median); x_rel is
  only an extra feature.
- **Never drop windows with missing hours.** In the scope 10.3 % of the hours are NaN or `sep_gcr`, and
  32 % of the 9-day windows (72 h + 144 h) contain at least one of them; `features.make_windows` (drops every
  window with a NaN) would lose 8 of the 23 B1 candidates on `gcr`, including three of the four deepest
  (−17 %, −14 %, −10 %), i.e. exactly the SEP-adjacent FDs (check 24/11 on the hourly table). → masks as input
  channels (M2), NaN features (M1), weight 0 (B2).
- **Window 72 h before + 144 h after the anchor** (was + 96 h): the slow class of the injector has main
  phases up to 120 h.
- **Labels with an ignore band:** positive if the true onset is within ±6 h of the anchor, *ignore* from 6
  to 24 h (windows almost identical to a positive: otherwise label noise), negative beyond; events with
  depth < 2 % = ignore (§6.3). M2: Gaussian target around the onset (σ 6 h), same ignore rule.
- **No CIR-like hard negatives** (out of scope, decision 23/11). The slow class stays positive (slow ejecta
  passage, e.g. June 2025); real detections without an SEP and with a slow main phase are tagged
  "possible CIR" in the error analysis and in the catalogue (limitation in the report).
- **Features dropped:** rigidity slope (little leverage between the GCR channels, §2.4), distance from the
  Sun (slow, useless for a local detection), configuration id (one configuration in the scope), CIR-specific
  features.
- **M2 as a per-hour (fully convolutional) network** instead of a window classifier + onset regression:
  same training data, one pass over the series, onset = peak, and the masks enter as channels.
- **Kept:** gradient boosting for M1 (tabular features, native NaN, fast, interpretable); the 1D CNN family
  for M2 (nothing else is needed: synthetic labels are unlimited, the limit is the variety of the host
  backgrounds, handled by the month-block cross-validation).

### 7.1 Sliding windows (revised 24/11)
- Hourly series; one anchor per hour at inference (score series); in training, anchors sampled around
  the injected onsets (positives and the ignore band) and on negative windows (plain hosts, SEP-only, §6.3).
- Window = 72 h before + 144 h after the anchor (~216 points). Labels: see the re-evaluation above.
  Hourly noise is ~2 % on `gcr` (~5 % on ch8), so the onset of small FDs cannot be resolved to ±6 h:
  report the onset error as a function of depth (§8).
- Inference on the whole series → score time series → peak picking with non-maximum suppression (min
  distance 48 h) → candidate list; onset = peak hour, then the Poisson fit (§6.4).
- Offline analysis: using the "future" (the recovery after the onset) is allowed and helpful.
- Channels: **ch8 and the electron part of `gcr` (gcr − ch8) separately** (two nearly independent GCR
  measurements, thinned separately by the injector → coherence) and their sum `gcr`; ch1 and hi2 (log, SEP
  features only); masks (valid hour, `sep_gcr`, `sep_tail`).
- M2 crops: 14 days; input log(rate / crop median) for the GCR channels, log(1 + rate / median) for ch1 and
  hi2, plus the mask channels; missing hours = 0 with mask 0; at inference overlapping crops (stride 7 d),
  scores averaged.
- **Cross-validation, no synthetic test set (decision 24/11).** Months = blocks, assigned to 5 folds
  balancing their usable host hours (§6.3 "Dataset builder"); group k-fold: train on 4 folds, validate on
  the 5th, rotate. Hyper-parameters, thresholds (§7.4) and the comparison of the models use the 5 folds
  (mean ± spread); synthetic metrics are reported out-of-fold. The final model is retrained on all folds
  and **tested on the real gold set** (+ NASA matching, §6.4). The same folds choose and evaluate, so the
  synthetic numbers are slightly optimistic (few choices: small; stated in the report). M2: 2 folds are
  enough for the go / no-go, all 5 only if it is kept. **Real catalogue (recommended):** score each month
  with the model of the fold that did not train on it (cross-fitting): plain windows are real hours used
  as negatives, so the final model has seen part of the real series labelled "no FD"; the gold-set events
  are kept out of all windows (`gold_overlap`), so the gold-set test stays clean either way.

### 7.2 Window features (M1, revised 24/11)
All levels are relative to the **pre-anchor level** (median of [−72 h, 0), masked hours left out).
- **Template (B2):** B2 score at the anchor and its max within ±12 h; fitted amplitude for ch8 and for the
  electron part and their ratio; best template of the bank (fall, τ).
- **Drop:** mean rate in the 6 / 12 / 24 / 48 / 96 h after the anchor relative to the pre-anchor level, in %
  and in units of its Poisson σ; time to the minimum (24 h smoothed); recovery slope after the minimum;
  scatter and slope of the pre-window (slow variations).
- **Fall / recovery asymmetry (added 24/11):** fall time = hours from the anchor to 80 % of the depth (more
  robust than the time to the minimum with two steps or a plateau); recovery half-time = hours from the
  minimum until half of the depth is recovered (same measure as `det_obs_rec_h` of the injector study);
  **ratio fall / recovery half-time** as an explicit feature (an FD has a fast fall and a slow recovery,
  ratio ≪ 1; the SEP decay has no recovery, a slow symmetric dip has a ratio ~1, an instrumental step has
  no recovery). Gradient boosting splits one feature at a time, so it cannot build a ratio well from the
  two durations. If the recovery does not reach half the depth inside the window (144 h after the anchor,
  τ up to 12 d), recovery half-time and ratio = NaN plus a flag "recovery not reached" (informative by
  itself; NaN handled natively). M2 sees the whole shape and does not need it.
- **Coherence:** the same drops for ch8 and the electron part separately, and their difference in σ
  (an instrumental step affects one head only, e.g. e2 in Nov 2025). Implemented for B2 (30/11,
  `calibration.b2_parts`): depths of ch8 and of the electron part with the template chosen on `gcr`, and
  `coherence_z` (§7, B2 row); M1 can take them at the anchor.
- **SEP context:** max of log(ch1 / its level) and of log(hi2 / its level) in [−96 h, +24 h]; hours from the
  first `sep_flag` hour to the anchor; fraction of `sep_gcr` and `sep_tail` hours before and after the
  anchor (an SEP before the drop is a CME signature, Cane 2000; SEP-only windows are negatives, §6.3).
- **Data quality:** fraction of valid hours before / after the anchor; x_rel of `gcr` at the anchor (causal
  baseline) as a secondary feature.
- `tsfresh` not used.
- **Implementation 25/11** (`src/radem_fd/features.py`, `scripts/15_m1_features.py`, config `features`): 38 features
  = drop 6/12/24/48/96/144 h (% and Poisson σ: post-window counts + median of the pre-window), late (24–72 h) minus
  early (0–24 h) drop (two-step FDs), minimum of the 24 h smoothed series, time to it, recovery slope over 48 h,
  fall time (80 %), recovery half-time, their ratio and the flag "recovery not reached", pre-window scatter (in
  units of the hourly Poisson σ) and slope; ch8 and electron drops at 24 / 48 h and their difference in σ
  (`coh_sig`); SEP context; valid fractions and x_rel. ch1 / hi2 relative to their quiet median over the scope
  (two scalars). **SEP context window [−72 h, +24 h] (not −96 h):** training anchors start 72 h into the 14-day
  visible span, so a longer look-back would be empty on synthetic windows and not on the real series.
  **`coh_sig24/48` excluded from the M1 inputs (config `m1.exclude_features`):** the dataset has no negatives
  with a drop in one head only, so their single-feature AUC is ~0.5 and the model cannot learn that a large
  value means "instrumental"; used instead as a flag on the real candidates (threshold from the null data,
  e.g. 99.5th percentile of |coh_sig48|), back as inputs only if the builder gets single-head-step negatives.
  **Known gap:** the synthetic anchors never have a missing hour in the 72 h before (real: 7.9 % of the hours),
  because long real gaps enter the 14-day spans only at their end → short-gap augmentation in the builder or
  a check of the real candidates next to gaps. Real scatter of `gcr_drop24_sig` ≈ 2.5 (Poisson = 1).

### 7.3 Practical tips
- Fix seeds; log every experiment (config + metrics) in `results/tables/` and in the LOGBOOK.
- Class imbalance: `class_weight="balanced"`, evaluate with PR-AUC not accuracy.
- Look at the errors: plot the top false positives and false negatives on real data each week.
- Host reuse (272 host days reused many times): month-block split first; for M2, optional augmentation by
  re-thinning a host with Binomial(C, p), p ∈ [0.7, 1] (new noise realisation of the same background, still
  exactly Poisson). Check over-fitting to the hosts with the gap between training and out-of-fold scores.

### 7.4 Operating point and fair comparison (24/11)
- B1, B2, M1, M2 (and B0 where possible) are compared **at the same false-alarm rate**: threshold set on
  the **out-of-fold scores of the null data** (real hours of every month, no injection: `null` of the
  dataset), at 0.5 and 1 false alarm per month (B1 at −3 % gave 23 candidates in ~19 months ≈ 1.2 per month,
  most of them real FDs; at the calibrated −3.5 %, 17). Then out-of-fold recall vs depth at that threshold, with bootstrap CIs and the
  spread between folds.
- **Counting false alarms (corrected in the review of 24/11):** the null data contain real FDs (~1 per
  month), and a more sensitive detector finds more of them, so counting every detection as a false alarm
  is *not* the same bias for every detector: it would push the thresholds up and penalise the best one.
  → count as false alarms only the detections outside `near_real` (within 3 d of an event of the
  catalogues), normalised by the hours outside `near_real`; use the union of the catalogues of all the
  detectors compared (B1 ∪ B2 ∪ M1 … and the gold set) so that no detector is favoured by its own catalogue;
  report the raw rate too. Remaining unlabelled real FDs still make it an upper bound. **Correction
  (30/11):** a detector run on the null data (= the real series) finds exactly the events of its own
  catalogue, so its own catalogue must never be among the known events (zero false alarms above the
  catalogue threshold by construction), and only catalogues at the operating point count (B1 `gcr`, B2
  `gcr` at 0.5 per month), not the low-threshold one of the dataset builder (§6.3). Even so the estimate is
  biased (null-data results below).
- Second view on the real series: the same number of candidates for every detector (e.g. the 23 of B1) →
  overlap of the catalogues, gold-set recall, NASA confirmed fraction against its null rate (§6.4).
- **Mirror test (27/11): label-free cross-check of the false-alarm rate on the real series**
  (`src/radem_fd/calibration.py`, `scripts/11_threshold_calibration.py`, `tests/test_calibration.py`). The
  operating point stays the one of the null data above (30/11: proposal to use the mirror test instead,
  null-data results below); the mirror test needs no catalogue (no `near_real`) and gives a second estimate
  of the same rate, to compare with it.
  - Method: the hourly counts are reflected around their 27-day centred median, N' = 2 c n − N. On shorter
    time scales drops become rises and rises become drops, and the counting noise keeps its variance. Each
    detector, unchanged, finds on the mirrored counts the rises of the real data: if the slow GCR variations
    are symmetric in sign, their number estimates its false alarms. SEP hours (`sep_flag`, `sep_gcr`,
    `sep_tail`) are removed in both runs (an SEP would become a deep fake decrease). Physical rises (SEPs not
    flagged, side lobes of strong events) make it conservative.
  - Recall: 600 V5 injections (hosts of `scripts/09_injector_study.py`), detectors in their normal
    configuration (B1, B2: `sep_gcr` masked; B0: gaps version, no mask), detected = onset in [t − 48 h,
    t + 72 h]; corrected for chance coincidences, (p − p0) / (1 − p0), with p0 from 300 hosts without
    injection; 300 SEP episodes without FD give the false detections caused by SEPs.
  - **All of Config 2** (01/12/2024 → 06/07/2026, 16.3–16.5 months without SEP hours; run of 30/11 with the
    9-template bank of B2, the fallback reference of the SEP flags (§2.5, §7) and the injection hosts away
    from the strong FDs of the B1 catalogue at −3.5 %). Thresholds at 0.5 false alarms per month and recall
    corrected for chance (depth of the detector's channel; B0 = gaps version, −x % for 2 days):

    | Detector | Threshold | 2–3 % | 3–5 % | 5–8 % | > 5 % | SEP-only episodes with a detection | Onset error 5–8 % (median) |
    |---|---|---|---|---|---|---|---|
    | B0 ch8 | −2 % | 0.08 | 0.29 | 0.57 | 0.79 | 4 % | +19.5 h |
    | B1 ch8 | −4.75 % | 0.10 | 0.13 | 0.43 | 0.77 | 3 % | +23 h |
    | B1 `gcr` | −3.5 % | 0.07 | 0.27 | 0.67 | 0.87 | 3 % | +17.5 h |
    | B2 ch8 | T 4.5 | 0.10 | 0.39 | 0.71 | 0.88 | 9 % | +13 h |
    | B2 `gcr` | T 9.5 | 0.10 | 0.32 | 0.76 | 0.89 | 9 % | +8 h |

  - **Sampling noise of the recall (30/11).** The injection hosts exclude ±14 d around the strong FDs of the B1
    catalogue; with B1 at −3.5 % their onsets move by a few hours, so the injections above are a new random
    sample of the same V5 distribution. The sample of 29/11 (B1 at −3 %) gave at 0.5 per month: B2 `gcr`
    0.25 / 0.48 / 0.75 at 2–3 / 3–5 / 5–8 %, B1 `gcr` 0.17 / 0.29 / 0.70, B0 ch8 0.14 / 0.20 / 0.53. Differences up
    to 0.16 = 1–2 standard errors (~0.05–0.06 per bin of 60–100 FDs, plus the chance correction: p0 of B2 `gcr`
    0.12 vs 0.14). → compare detectors **pairwise on the same injections**: FDs found only by B2 `gcr` / only
    by B1 `gcr` at 0.5 per month, 2–3 % 8 / 1 (29/11: 13 / 2), 3–5 % 15 / 5 (21 / 3), 5–8 % 13 / 2 (10 / 4): B2
    better in both samples. For the report: more injections (e.g. 2,400 FDs) and bootstrap CIs.
  - B2 `gcr` at 0.25 / 0.5 / 1 false alarm per month: T 10.5 / 9.5 / 7.5 (12-template bank: 13 / 9.5 / 8); recall
    at 3–5 % 0.35 / 0.32 / 0.44 (29/11 sample: 0.39 / 0.48 / 0.59; 12 templates at 0.25: 0.15). B1 `gcr` at the
    same rates: −4.75 / −3.5 / −2.5 %. **Since 30/11 the thresholds at 0.5 per month are in the config**
    (`detection`: B1 `gcr` −3.5 %, ch8 −4.75 %, B2 `gcr` T 9.5, ch8 4.5, read by scripts 02 and 12;
    `b0.threshold` −2 %); before, B1 used −3 % (between 0.5 and 1 per month) and B0 −5 %.
  - B2 `gcr` remains the most sensitive to SEPs (9 % of the SEP-only episodes vs 3 % for B1 `gcr`, 5 % in the
    29/11 sample); in its normal configuration it gives 0.94 real candidates per month vs 0.89 for B1 `gcr` at
    the same rate. `gcr` beats ch8 for B1; for B2 the two channels are close (differences within the sampling
    noise).
  - First run (01/12/2024 → 22/12/2025, 11.2 months, 12-template bank): same ranking, thresholds B1 `gcr`
    −4.75 %, B2 `gcr` T 9.5.
  - Uncertain: 2–16 mirror events per detector and rate (Poisson error of the rate ±25–70 %).
    Thresholds nearly unchanged with a 54-day reference in the first run, laxer with 14 days. Outputs:
    `results/tables/threshold_calibration_{far,thresholds,injections,recall}.csv`,
    `results/figures/threshold_calibration.{png,pdf}`.
  - **Variants compared with the same injections** (`scripts/extra/13_b2_variants.py`, 29/11): every variant of the
    SEP flags and of B2 is calibrated with its own mirror test and evaluated on the same 1,200 injected
    windows, so that the FDs gained and lost against the reference are counted pairwise. Results in §2.5
    (SEP flags) and §7 (B2 row). Outputs: `results/tables/b2_variants_{thresholds,recall,real,injections}.csv`.
- **Null data, B0 / B1 / B2 (30/11, `calibration.null_far_table`, `scripts/14_null_thresholds.py`):** real
  series unchanged, detectors in their normal configuration, candidates with onset in scope; false alarm =
  candidate farther than 3 d from every known real event, rate per month of the in-scope valid hours
  farther than 3 d from them. Three estimates: *raw* (no known event: upper bound, 17.8–18.3 months),
  *others* (catalogues of the other detector kinds at their operating point, B1 `gcr` −3.5 % and B2 `gcr`
  T 9.5, + the 4 reference FDs; 12.8–14.1 months), *reference* (reference FDs only, independent of every
  detector; 16.0–16.4 months). Thresholds at 0.25 / 0.5 / 1 false alarm per month:

  | Detector | Mirror | Null *others* | Null *reference* | Null *raw* |
  |---|---|---|---|---|
  | B1 `gcr` | −4.75 / −3.5 / −2.5 % | −4 / −3.5 / −1.75 % | −5.25 / −4.25 / −3.25 % | −9.5 / −5.25 / −3.5 % |
  | B2 `gcr` | T 10.5 / 9.5 / 7.5 | T 10.5 / 10 / 8 | T 11.5 / 10.5 / 8.5 | T 20.5 / 11.5 / 10 |

  - The mirror threshold lies between the *others* and the *reference* estimates for every detector and
    rate (B0 ch8, B1 ch8, B2 ch8 in `results/tables/null_thresholds.csv`), except B2 `gcr` at 0.5 and 1 per
    month, one step (0.5) below *others*: at the mirror thresholds *others* gives 0.50 and 1.07 per month (7
    and 15 candidates in 14 months). → **the mirror thresholds are consistent with the null data and are
    kept** (in the config since 30/11). The *others* estimate depends on the catalogues of the other
    detectors: with B1 at −3 % (more B1 events to excuse B2 candidates) it gave T 10 / 8 / 6 for B2 `gcr`.
  - Recall corrected for chance (same 1,200 V5 injections as `scripts/11`), 0.5 false alarms per month, B2
    `gcr` vs B1 `gcr`: at 3–5 % 0.32 vs 0.27 (mirror), 0.37 vs 0.27 (*others*), 0.35 vs 0.21 (*reference*),
    0.26 vs 0.12 (*raw*); at 5–8 % 0.76 / 0.67, 0.73 / 0.67, 0.72 / 0.52, 0.70 / 0.40 → B2 is better with every
    estimate, while the absolute recall changes by up to a factor ~2 between the estimates (first run of
    30/11, B1 at −3 %, other injection sample: 3–5 % 0.48 / 0.29, 0.56 / 0.29, 0.39 / 0.19, 0.24 / 0.12).
  - Biases. *others* favours a detector whose false alarms coincide with catalogue events of the other
    detectors (slow waves seen by both): B0 ch8, compared with both B1 and B2, gets −1 % (the most sensitive
    threshold tried) at 0.5 per month and recall 0.39 at 3–5 %, above B1 `gcr`. *reference* and *raw* count
    the real FDs as false alarms and penalise the sensitive detectors. M1 / M2 calibrated with `near_real`
    from B1 ∪ B2 would be in the position of B0. → **Proposal (to decide with the team):** mirror test as
    the operating point of every detector, M1 / M2 included (run unchanged on the mirrored counts, SEP
    hours removed as for B0–B2); null *reference* as the second estimate, *others* only as the lower end of
    the range.
  - **Counter-proposal (03/12, open, to decide with the team):** B1 / B2 keep the mirror thresholds; M1 / M2 keep
    the null hours outside `near_real`
    (`scripts/20`, 0.5 and 1 per month). The mirror test is not neutral for M1 / M2: since `synthetic_v3` their
    training set contains mirror windows (real counts reflected as in the mirror test) as hard negatives
    (§6.3), so they learned to reject exactly the shapes of the mirrored series, and the mirror test would
    underestimate their false alarms more than the null hours do. The null-hour estimate is probably optimistic
    as well (the hard dips near B1 ∪ B2 events are not in the null hours). → The main comparison between
    detectors is at the **same number of candidates** (17 as B1, 18 as B2), which needs no false-alarm
    estimate; the catalogues at 0.5 / 1 per month are operating points, with this caveat in the report.
  - Outputs: `results/tables/null_{far,thresholds,recall}.csv`.
- Hyper-parameters and thresholds are chosen only by cross-validation on the synthetic data; the gold set
  and the NASA predictions are never used for tuning.

---

## 8. Evaluation
- **Splits chronological / by event, never random:** adjacent windows are almost identical → random split = leakage. Synthetic data: group k-fold on month blocks (§7.1), no synthetic test set; real test = gold set (decision 24/11).
- **Event-level metrics**, not per time step. Two different tolerances, not to be mixed:
  - **detection vs true onset** (synthetic data, onset known to the hour): a detection is correct if within ±Δ_det of the true onset → precision, recall, F1; onset timing error (MAE in hours, as a function of depth). Only measurable on synthetic data.
  - **NASA prediction vs detected FD:** ±24 h (main), ±12 h (sensitivity), §6.4.
- **Synthetic test:** recall vs depth (detection-limit curve), false alarms per month on real quiet data, timing error. False alarms on "quiet" real data are an upper bound: quiet periods may contain small unrecognised FDs.
- **Real gold set:** recall on gold events; precision@k by manual check of the top-k detections.
- **NASA:** confirmed fraction by impact type and Δ; lag distribution (bias, MAE, std, compared with the literature 13 h / 15–20 h).
  The confirmed fraction is **a result, not a quality metric of our detector**: there is no ground truth, and a detector with more false alarms confirms more predictions by chance. Always compare it with the null rate from random windows without predictions (§6.4).
- Small numbers → **bootstrap confidence intervals** everywhere (e.g. recall 80% on ~30 gold events → 95% CI ≈ ±14 points: do not over-interpret small differences).
- Final table of the report: B0, B1, B2, M1, M2 × (synthetic out-of-fold recall@depth, gold recall/precision, NASA confirmed fraction, timing MAE), all at the same false-alarm rate (§7.4).
- **Same synthetic FDs for every detector (11/12, `scripts/33_heldout_rules.py`, `calibration.window_onsets`):** Table I took the synthetic recall of B0 / B1 / B2 from the 600 injections of script 11 and that of M1 / LR / M2 from the held-out windows of the dataset builder (two sets). Script 33 runs the rules on the same 14-day windows (6000 with an FD, 1800 plain), at the thresholds of their catalogues: B1 on the window's x_rel (causal baseline of the builder, with its 43-day warm-up), B2 on the window counts, B0 on 16 days of real data before the window + the window (B0 needs 13 days before each day); detected = an onset in [onset − 48 h, onset + 72 h]; chance = the same test around one random anchor hour of each plain window (M1 anchor hours, seed `gold.seed`); recall corrected for chance per depth bin, as for M1 in script 21, which now prefers this table for B0 / B1 / B2 (fallback: script 11; column `synthetic_source`). The rules are not trained, so all the folds are held-out for them.
  - Full run (5 folds, `heldout_rules_recall.csv`): chance 0 for B0 and B1, 0.12 for B2; recall corrected 2–3 / 3–5 / 5–8 / >5 %: B0 0.19 / 0.30 / 0.64 / 0.84, B1 0.22 / 0.31 / 0.66 / 0.86, B2 0.18 / 0.34 / 0.74 / 0.89 (M1 at 0.5 false alarms per month 0.19 / 0.38 / 0.71 / 0.85, LR 0.27 / 0.41 / 0.77 / 0.91). Onset error of the detected FDs deeper than 2 % (median): B0 +9 h, B1 +11 h, B2 +6 h. The 3–5 % recall varies a lot between folds (raw, B1 0.17–0.53, M1 0.35–0.59), so the first look on folds 0–1 (B1 0.41) was too optimistic.
  - Paired on the same FDs (M1 at 0.5 false alarms per month; FDs found by one detector only, exact McNemar test on the raw hits, which include the chance hits of the next point): M1 finds more than B1 at 3–5 % (222 vs 98, p < 10⁻¹¹; raw recall +0.14, 95 % bootstrap interval +0.10 to +0.17) and 5–8 % (158 vs 92), fewer above 8 % (41 vs 100: M1 misses slow falls, median fall time 55 h against 25 h for the FDs both find); at 2–3 % the raw gap (96 vs 58) is about M1's higher chance rate. B2 vs M1: no significant difference at 2–8 %, B2 better above 8 % (117 vs 26). On the FDs both find (> 2 %, n = 2765), median onset error B1 +10 h, M1 −2 h; mean absolute error after removing each detector's median (its constant delay) B1 11.4 h, M1 8.1 h, so on synthetic FDs M1 dates the onset better even without B1's delay (on the gold set B1 is better once its delay is removed, 3.6 vs 5.8 h, on 8 events). The deep FDs that no detector finds (99 above 8 %) almost all follow an injected SEP (95 %).
  - **The chance rate of the plain windows is a lower bound.** Plain windows are kept away from every real B1 event (3 days), FD windows only from those deeper than 5 % (14 days), so a real 3.5–5 % event can fall near an injected onset; and only FD windows have injected SEPs. On the FDs at most 1 % deep (n = 121, too shallow to be found) the hit rates are B0 0.03, B1 0.07, B2 0.14, M1 0.14, LR 0.27, instead of 0, 0, 0.12, 0.11, 0.13 on the plain windows. LR fires after the injected SEPs (FDs ≤ 1.5 % with a SEP and no real event near: LR 0.30, M1 0.08, B1 0). With the ≤ 1 % hit rates as chance (95 % bootstrap intervals over FDs): 3–5 % B1 0.27, B2 0.32, M1 0.36, LR 0.30 (M1 − B1 +0.09, +0.03 to +0.15); 5–8 % B1 0.64, B2 0.74, M1 0.70, LR 0.72; 2–3 % all 0.13–0.16. M1 > B1 at 3–8 % holds with both chance rates; the LR advantage of Table I does not.
- **B0 row of the final table (11/12):** `scripts/02b_b0_catalogue.py` writes the B0 catalogue (`baseline_b0.run_b0`, gaps version on ch8, config `b0`, threshold −2 % = 0.5 false alarms per month on the mirror test, no SEP mask), with the same functions and parameters as the detector "B0 ch8" of scripts 11 and 14 (test `test_run_b0_gaps_gives_the_onsets_of_the_calibrated_detector`): 17 candidates in scope, as many as B1 (17) and B2 (18). Scripts 05, 19 and 21 read it like the other catalogues; script 21 takes its synthetic recall from the script-11 table (name `B0_gaps_ch8` → "B0 ch8"). Onsets are days (00:00 UTC), so its onset error on the gold set includes up to 24 h of rounding.
- **Onset errors on the same events (10/12, `scripts/32_onset_paired.py`, config `evaluation.onset_paired`,
  `results/tables/gold_onset_{errors,paired,events}.csv`).** The onset MAE of Table I is computed for each detector on
  the gold events it finds (B1 10 of the 11 certain + probable, M1 8), so two MAEs are not on the same events and
  have no interval. Per detector: signed errors e = detector − gold onset, bias (mean) and SD (mean square error =
  bias² + SD²: a constant bias can be removed by shifting the onsets, the spread cannot). Per pair: on the events both
  find, mean of |e_a| − |e_b| with a bootstrap interval over the events (2000 resamples) and the exact sign test.
  Onset bias measured on synthetic FDs only (median error of the detected injections deeper than 2 %; B1 / B2: script
  11 at 0.5 false alarms per month; M1 / LR / M2: held-out windows at the threshold of the catalogue, peak of the
  score as in script 20), never on the gold set. M1 from the versioned models (`scripts/16_train_m1.py --eval-saved`:
  retraining on another machine gives slightly different onsets, MAE 7.06 instead of 7.31 h, because the
  multithreaded histogram sums of the boosting are not bit-reproducible).
  - Errors on the gold set (h; bias / SD / MAE): B1 +10.2 / 4.7 / 10.2 (n = 10), B2 −10.1 / 7.2 / 10.6 (8), LR
    −0.1 / 15.1 / 10.2 (8), M1 −6.1 / 6.2 / 7.3 (8), M2 −11.5 / 7.9 / 11.5 (7). B1 is late on every event (+3 to
    +18 h): its error is almost all a constant delay. On the 8 events found by both, B1 is 9–30 h later than M1
    (median 15.5 h; this difference does not depend on the gold onsets).
  - B1 vs M1 on the 8 common events: M1 closer by 3.0 h on average, 95 % interval [−1.5, +7.5] h, M1 closer on 5,
    B1 on 3, sign test p = 0.73 → **the onset advantage of M1 is not significant** (not shown, rather than shown to be
    equal): SD of |e_B1| − |e_M1| 7.0 h, so with 8 events only differences of ≈ 7 h are detected (5 %, power 80 %); a
    3 h difference would need ≈ 43 common events. The gold onset (median of the annotators' marks) is much more precise
    than the spread of the single marks (median 24 h): if the detector's own error and the gold error are independent,
    SD(gold error) ≤ smallest detector SD = 4.7 h (B1).
  - Synthetic bias: B1 +11.0 h (gold +10.2), M1 −2.0 h (gold −6.1), LR 0.0 (gold −0.1), B2 +7.5 h (gold −10.1),
    M2 −1.0 h (gold −11.5). Subtracting it: B1 MAE 3.6 h (bias −0.8, smallest of all), M1 5.8 h, LR 10.2 h, M2 10.6 h,
    B2 17.6 h (worse). B1 vs M1 after the correction: B1 closer by 1.5 h [−1.1, +4.4], p = 0.73. The synthetic bias
    carries over to the real FDs for B1, roughly for M1 and LR, not for B2 and M2, which are ~10 h earlier on the real
    FDs than on the injected ones (real FDs differ from the injected ones, as the realism AUC says).
  - Reading: on the real gold set the detectors date the onset equally well within the uncertainty; B1's delay is
    predicted by the injections and can be removed without the gold set. M1 vs M2: M1 closer by 4.9 h [0.6, 8.9],
    sign test p = 0.45.
- **Other vote counts of the gold set (12/12, `scripts/34_gold_schemes.py`, `results/tables/gold_schemes_*.csv`,
  `results/figures/gold_schemes.png`).** The gold set counts every expert who checked the panel once, all votes equal,
  and keeps an event as an FD if more than half marked it (11 of 25). 22 other counts (§6.3) on the same events and
  onsets, with the catalogues of `report.detectors` (matching of scripts 19 / 21; paired recall difference with B1:
  events found by one of the two only, exact sign test).
  - **The experts' marks are nested** (names as in the anonymised answers of `data/gold/`). Every event marked by
    anyone was also marked by expert-D (25 / 25); expert-A's 6 ⊂ expert-E's 9 ⊂ expert-B's 11, and expert-A's 6 ⊂ expert-C's 13. The experts differ in how small an FD they still mark, hardly
    in which FDs they see, so every count only moves a cut along one ladder: 6 events marked by all five (05/01, 25/02,
    16/03, 02/06, 23/10/2025, 27/04/2026; depths 4–18 %) → + 2 with 4 of 5 (04/07, 03/10/2025) → + 3 with 3 of 5
    (05/02/2025, 1.3 % deep; 28/01 and 02/07/2026, both expert-D, expert-C, expert-B) = the 11 of the gold set → + 3 with 2 of
    5 (18/04, 12/08, 05/09/2025: expert-D and expert-C) → + 11 marked by expert-D only.
  - Positive events: all five 6; confidence-weighted 7 (expert-C gave no confidences, counted as 1); expert-A × 2, or
    without expert-D or without expert-B, 8; expert-E × 2 or without expert-C 9; expert-C × 2 or without expert-E 10; majority, expert-D
    × 2, expert-B × 2, agreement weights and Dawid–Skene 11; at least 2 votes, or expert-D / expert-C × 2 with half of the
    weight enough, 14; any vote 25. Doubling expert-D or expert-B changes nothing with the strict majority: they are in all
    three 3-of-5 events, and their vote plus one other is half of the weight (a tie).
  - Dawid–Skene gives back exactly the 11 events of the majority. Since expert-D marked every event, that mark carries no
    information in the model (log-likelihood ratio of a mark −0.03; expert-E 2.5, expert-A 2.3, expert-B 1.9, expert-C 1.1).
    Caveat: the model sees only the events with at least one mark. Agreement weights (mean event F1, scaled to mean
    1): expert-D 0.76, the others 1.00–1.13 → also the same 11 events.
  - Recall on the positive events (same catalogues, 17–18 candidates): majority B1 0.91, B2 / LR / M1 0.73, M2 0.64;
    without the three 3-of-5 events (8 events) B1 = M1 = 1.00, B2 / LR / M2 0.88; all five B1 = M1 = 1.00, the others
    0.83; at least 2 votes B1 = M1 = 0.79, B2 / LR / M2 0.71; any vote 0.44–0.48 for all (8 of the 11 single-vote
    events are found by no detector). B1's lead on the gold set comes from the two events only B1 finds, 28/01 and
    02/07/2026 (3 of 5); M1 finds the three 2-of-5 events, B1 one. No paired difference with B1 is significant
    under any count (at most 4 discordant events each way, p ≥ 0.25).
  - Strict precision follows the number of positive events (B1 0.35 with all five → 0.59 majority → 0.71 any vote);
    B1 has the highest point value under every count, M1 next (0.33–0.67), with overlapping intervals.
  - Onset MAE on the positive events: M1 7.0–8.0 h under every count; B1 9.7–13.4 h, B2 7.9–16.7 h, LR 9.5–12.5 h,
    M2 9.4–14.2 h.
  - B2 and LR have the same recall and precision under every count by coincidence: they differ only on 16/03/2025
    (B2) and 23/10/2025 (LR), both marked by all five.
  - Reading: "no detector significantly better than B1 on the gold set" holds for every count; which detector has
    the highest point recall depends on the three 3-of-5 events, so the report should not rank B1 above M1 on recall.
    Weighting the experts does not fix the main limit, the small number of events.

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
- **Never commit data** (`.gitignore` already does it). Data in `data/raw/` with the layout of `data/README.md` (default paths), or your own paths via `config/local.yaml`.
- **Same environment for everyone:** create it from `environment.yml` (conda env `radem-fd`, README Setup), so that everybody runs the same library versions.
- **Intermediate files in Parquet**, which any pandas version can read. Do not use pickle (`.pkl`) for files passed between scripts: a pickle written by one pandas version may not load with another (it happened with `radem_hourly.pkl`).
- **Notebooks** for exploration (`NN_topic_initials.ipynb`), **reusable code in `src/`**; `nbstripout` to avoid committing outputs.
- Figures of the report → `report/figures/` (committed; only the figures `report/main.tex` uses, drawn by
  `scripts/30_report_figures.py`); everything else in `results/` (regenerable).
- At the end of each work session: **one entry in LOGBOOK.md** (what, results, where to restart).
