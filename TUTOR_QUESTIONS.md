# Questions for the tutors

Running list for the weekly calls. One block per call; after the call, write the answer under each
question and move the decision to `NOTES.md` (with date and source, e.g. "call 23/11").
Status: **open** · **answered** · **dropped**. Source = where the question came from.

**Outcome of the call of 23 Nov:** we only asked the quiz questions (13, 21, 22): the tutors accepted to do quiz v1. The other questions were judged not needed and are marked dropped below; we also decided not to study slow, possibly recurrent decreases (23), because they are not caused by CMEs. Questions 2, 3, 9, 10, 12, 16, 17 and 20 were not asked and stay open, not urgent.

---

## Call Mon 23 Nov 2026

### A. Channels and instrument (priority: our method depends on these)

1. **Combined GCR channel ch8 + ELECTRONS 3–7.** We sum ch8 with electron bins 3–7 (they also count
   protons > ~45–70 MeV, i.e. GCR; e2 dropped, question 15): hourly noise 5.1% → 2.0%, same FD depth as ch8
   on the clear FDs of 2025. Do you agree that these bins are GCR-dominated in Config 2, and is there a reason not to sum
   them? (Show `report/figures/chsel_fd_vs_sep`, `chsel_reference_events`, `chsel_2025_ch8_vs_combined`.)
   — Source: Gaia, LOGBOOK 18/11; NOTES §2.4. — Status: dropped (23/11: not asked; slides shown without objections; we keep ch8 + e3–e7)
2. **HEAVY_IONS bin 2 (your suggestion).** In 2025 it reacts to SEPs ~27× more than ch8, and shows the
   FD only 0.6× as deep and ~3 days late → we use it only as an SEP indicator, not as a GCR channel.
   EAICD Tab. 15 (Config 2) gives bin 2 protons "10.0 & >49.0" MeV and alpha "30.9-90 & >100" MeV
   (NOTES §2.3 wrongly says MeV/n heavy ions only): is bin 2 dominated by ~10 MeV protons during SEPs?
   Is the alpha interval in MeV total? Did you mean bin 2 ("the larger one") as a GCR channel?
   — Source: NOTES §1.2, §2.3, §2.4; EAICD p. 37. — Status: open
3. **SEP response of hi2 varies a lot between events** (peak ratio hi2 / `gcr` ≈ 77 on 04–05/01/2025,
   ≈ 16 on 22/10/2025). Since hi2 also counts ~10 MeV protons and `gcr` only > ~45–56 MeV, our new
   hypothesis is that the ratio mostly reflects the steepness of the SEP proton spectrum (not only its
   heavy-ion content). Is this right? Can hi2 / `gcr` be used as an SEP spectral index?
   — Source: Paolo, LOGBOOK 21/11; NOTES §1.3, §2.5; EAICD p. 37. — Status: open
4. **Stuck counters at the end of 2025.** From 02/11/2025 01:32 ELECTRONS bin 8 and CUSTOM 5 (CUSTOM 4
   from 02/12) count ~10⁷ per minute until the end of the data (22/12), other channels normal. Known
   instrument issue (hot sensor, change of threshold or mode after the gap 28/10 → 01/11)? Does it
   continue in 2026? Should these channels be discarded from 02/11 on? (We mask them for now.)
   Update 21/11, with the 2026 data: e8 and cu5 stay stuck (~10⁷ counts/min) until **25/02/2026 01:01** and
   are normal afterwards; cu4 is stuck only until the start of the long gap (22/12/2025 15:33) and normal
   from 14/01/2026 (apart from the electron-head bursts of 2026, question 18). Do you know what happened on
   25/02/2026 (reset, new setting)? Can we shorten the masks to these dates?
   — Source: Gaia, LOGBOOK 18/11; Claudia 21/11; NOTES §1.3, §2.3. — Status: dropped (23/11: not asked; masks as in NOTES §2.3 and `psa.channel_masks`)
5. **Step in ELECTRONS bin 2.** From 10/11/2025 ~15 UTC to the end of the data, e2 counts ~+30% more
   relative to e3–e7 (8 → 11 counts/min), with no change in the other channels. Was a setting of the
   electron head changed then? Should we drop e2 from the combined channel, or treat it as a level
   change (restart the baseline)?
   — Source: Paolo, LOGBOOK 21/11; NOTES §2.3. — Status: dropped (23/11: not asked; e2 stays out of the combined channel)
6. **Configuration ids.** `CONFIGURATION_ID` = 2 in all PSA files 01/12/2024 → 22/12/2025, also after the
   04/08/2024 change of proton bin 3. Scan of all our PSA files (21/11): id 2 from 15/11/2024 to
   **07/07/2026 17:39**, id 3 from 07/07/2026 17:40 to 05/08/2026 08:40, id 4 from 05/08/2026 08:50 to the
   last file (12/10/2026). Which settings define configurations 3 and 4, and is there an EAICD annex for
   them? (We stop the analysis on 06/07/2026.)
   — Source: NOTES §1.3, §1.4, §2.3. — Status: dropped (23/11: no more questions on configurations 3 and 4; Config 2 only)
7. **Tutors' table and backward catalogue as test labels.** Can we use Adel's Yes / Maybe / No and
   `possible forbush_noJuno.xlsx` (certainty high / medium / low) as a test set? Is "Yes" partly based on
   the simulated CME density (as the brief suggests), not only on RADEM? What does "Unevaluated" mean?
   — Source: NOTES §1.3, §3, §6.1. — Status: dropped (23/11: not asked; working rule: tutors' table and catalogue = test set only, "Yes" is not ground truth)
8. **Anchor events.** Can you confirm a few FDs that you consider certain (e.g. 06–07/01/2025,
   24–28/10/2025)? We would use them as anchor events of the test set.
   — Source: NOTES §1.3. — Status: dropped (23/11: not asked; the gold set comes from our own blind quiz)
9. **2026 list.** Is the 2026 list complete? One entry has an impact time 340 days after its CME
   (`2026-01-22T01:26:00-CME-001`, `2026-12-28T05:00Z`, Glancing Blow), while all the other predictions of
   the list come 2–7 days after their CME. We read it as **28/01/2026 05:00** (month typo; 6 days of
   transit): correct? It matters because our detector B1 has an FD onset on 28/01/2026 04:00. The public
   DONKI page of the CME (44131) does not show the simulation, so we could not check it ourselves.
   — Source: Paolo, LOGBOOK 21/11; Claudia 21/11 (loader fix); NOTES §1.4. — Status: open
10. **Time stamps of the 2024 list.** All 25 rows of `Juice_impacts_2024…csv` are exactly 1 h later than the
    raw list `Juice_impacts_20200101_20260108.xlsx` and Adel's table (e.g. 12:34 vs 11:34Z). We will use the
    raw-list times (UTC): correct? Two of these rows are Impact predictions of 01/01/2025. (Applied on 21/11:
    the loader shifts the 2024 list by −1 h, NOTES §1.4.)
    — Source: NOTES §3. — Status: open

### D. Scope and output

11. **Scope = 2025.** We restrict the main analysis to 2025 (single configuration, main NASA list, PSA
    files with all channels), with the rest of Config 2 and Config 1 as possible extensions. OK for you?
    — Source: NOTES §1.4 (decision 17/11). — Status: dropped (replaced by 14: all of Config 2)
12. **Output format.** What is most useful for you and for NASA: a table like Adel's (one row per
    prediction: confirmed / not observed / undeterminable + lag), per-event plots, the FD catalogue?
    — Source: NOTES §1.3. — Status: open

### E. Added during the session of 21/11

13. **Expert labelling quiz.** We would like to build a ground-truth set of FDs independent of NASA and of
    our detectors: a short offline HTML quiz (~20–40 min) with 4-week panels of RADEM data (combined GCR
    channel, ch8, ch1/hi2 for SEPs; no NASA times, no detector output), where you click the onset and
    minimum of each FD you see and give a confidence. Would you (and colleagues used to FD identification)
    be willing to do it? By when? Is the format fine? (Show the prototype.)
    In particular we would like **Adel** to do it, even though he already judged the predictions: his table
    looks only at windows around the NASA predictions, partly uses the NASA simulation for "Yes" and gives no
    onset times, while the quiz is blind to NASA, covers the whole period and asks for onset and minimum.
    Comparing his blind answers with his table would also show how much NASA guided the earlier judgement.
    If the whole quiz is too long, could he do a subset of panels chosen by us (clear events and quiet periods)?
    — Source: Gaia/Claudia, 21/11; Claudia 21/11 (request to Adel). — Status: answered (23/11: the tutors accepted to do quiz v1)
14. **Extension to all of Config 2.** Done on 21/11: we analyse **01/12/2024 → 06/07/2026** (last day with
    only `CONFIGURATION_ID` 2, question 6), with 15–30/11/2024 as warm-up of the baseline. OK for you?
    The housekeeping gives `RADEM_MODE` = 15 (normal) in every minute of this period that has housekeeping
    (73 minutes have none), including the `payload_checkout` days: can we treat those days as normal science data?
    — Source: team decision 21/11; NOTES §1.4. — Status: dropped (23/11: not asked; scope stays 01/12/2024 → 06/07/2026; `payload_checkout` days are treated as normal science data, housekeeping mode 15)
15. **ELECTRONS bin 2 dropped.** We removed e2 from the combined channel because of the step of 10/11/2025
    (question 5). Does the step continue in 2026, and are e3–e7 stable there?
    — Source: team decision 21/11. — Status: dropped (23/11: not asked; e3–e7 stay in the combined channel)
16. **Data access and data in the repository.** The PSA HTTP archive
    (`archives.esac.esa.int/psa/ftp/Juice/juice_radem/data_raw/`) now requires a (free) COSMOS account;
    `scripts/download_psa.py` asks for it (22/11). Is that acceptable for the graders? (Not urgent.)
    Can we put the small files (NASA lists, your tables) or our derived minute table (~20 MB) in the
    repository or in a release (e.g. Zenodo)?
    — Source: Claudia, 21/11; course rules on data. — Status: open
17. **AMDA.** Which RADEM parameters does AMDA expose (all channels or only protons; raw counts or fluxes)?
    We use the PSA raw files for all channels; AMDA only for quick-looks.
    — Source: tutor's email (AMDA + PSA links). — Status: open
18. **Electron-head events in 2026.** On 18/03, 19/03, 24/04 and 26/04/2026, between 00 and 07 UTC, the
    ELECTRONS bins burst for 3–7 h (e2 up to ~1.5·10⁶ counts/min). After the burst of 19/03, e1–e7 stay
    down to −90% of their baseline until 21/03 ~06 UTC; e1 alone is down to −85% on 25–26/04. ch8 stays
    flat, `RADEM_MODE` = 15, and the days 18–21/03 and 24–26/04 are partially missing. Are these known
    events (tests, calibrations, threshold or high-voltage changes)? We mask e1–e7 in these periods
    (without the mask our detector found a −75% "FD" on 19/03/2026).
    — Source: Claudia 21/11; NOTES §1.3, §1.4. — Status: dropped (23/11: not asked; masks kept)
19. **Adel's baseline (for our baseline B0).** From the data inside your html plots we reconstructed the
    baseline "average counts from previous 14 days no peak" as: daily sums cut to the window t_pred ± 14 d
    (missing minutes and days without data count as 0), then the mean of the daily sums **below their mean**,
    over the 2nd–14th days of the list (the first day is partial). This reproduces the baseline of all 154
    plots of 2025. Is this the rule you used? Was keeping only the values below the mean intended as the
    peak (SEP) removal? It puts the baseline ~1.7% below the 13-day mean, so depths come out smaller.
    — Source: Claudia 21/11; NOTES §3, §7 (B0). — Status: dropped (23/11: not asked; B0 stays our reconstruction of the tutors' method, similar but not identical, and the report says so)
20. **"lmedium" in the backward catalogue.** One row has certainty "lmedium": is it "medium" (typo) or
    "low–medium"? We read it as medium for now.
    — Source: Claudia 21/11 (`src/radem_fd/tutors.py`). — Status: open
21. **Quiz v1 and a later v2 with synthetic FDs.** (a) Is v1 fine as it is (panel length, channels shown,
    onset / minimum / confidence, tags), or should we change something before you and the team label?
    (b) Would you also do a short **v2** later (phase 2, after the injector)? It would mix real panels with
    panels where we inject artificial FDs into quiet real data (binomial thinning, NOTES §6.3), without saying
    which is which: for each panel you say whether you see an FD and whether it looks real or artificial. This
    tells us whether our synthetic FDs are realistic (the synthetic-to-real gap is the main risk of training
    on them), and gives a human detection limit to compare with our detectors (recall vs depth).
    — Source: Claudia 21/11; NOTES §6.3. — Status: answered (23/11): (a) the tutors accepted to do quiz v1; (b) v2: no answer recorded
22. **Quiz v1.1 blind to dates.** We removed the dates from the quiz (random order, random panel codes, x axis
    in days of the panel), so that people who know the events (e.g. Adel) judge only the signal. Is this fine for
    you? Labels are given alone first, then matched across annotators and only the disagreements discussed.
    — Source: Gaia 22/11; NOTES §6.3. — Status: answered (23/11: the tutors accepted to do the quiz; no answer recorded on the date-blind format)
23. **Slow decreases (CIR-like).** Should slow, possibly recurrent decreases (days to the minimum, no SEP) count
    as FDs for this project, or as a separate class? This decides the labels of the synthetic slow class and of
    the quiz tag "slow / possibly recurrent".
    — Source: Gaia 22/11; NOTES §6.3 (injector v2). — Status: dropped (23/11: decided not to study slow, possibly recurrent decreases: they are not caused by CMEs, so they are out of scope)
---

## Answered (earlier calls)

- **CSV time stamps:** UTC (checked by us: PSA PROTONS = CSV ch1–ch8 with zero time shift). NOTES §1.3.
- **Configuration in 2025:** a single one (id 2). NOTES §1.3.
- **NASA matching tolerance:** ±24 h main, ±12 h sensitivity (tutor's email after the call of 9 Nov). NOTES §1.2.
