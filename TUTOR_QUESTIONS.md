# Questions for the tutors

Running list for the weekly calls. One block per call; after the call, write the answer under each
question and move the decision to `NOTES.md` (with date and source, e.g. "call 23/11").
Status: **open** · **answered** · **dropped**. Source = where the question came from.

---

## Call Mon 23 Nov 2026

### A. Channels and instrument (priority: our method depends on these)

1. **Combined GCR channel ch8 + ELECTRONS 2–7.** We sum ch8 with electron bins 2–7 (they also count
   protons > ~45–70 MeV, i.e. GCR): hourly noise 5.1% → 1.9%, same FD depth as ch8 on the clear FDs of
   2025. Do you agree that these bins are GCR-dominated in Config 2, and is there a reason not to sum
   them? (Show `report/figures/chsel_fd_vs_sep`, `chsel_reference_events`, `chsel_2025_ch8_vs_combined`.)
   — Source: Gaia, LOGBOOK 18/11; NOTES §2.4. — Status: open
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
   — Source: Gaia, LOGBOOK 18/11; NOTES §1.3, §2.3. — Status: open
5. **Step in ELECTRONS bin 2.** From 10/11/2025 ~15 UTC to the end of the data, e2 counts ~+30% more
   relative to e3–e7 (8 → 11 counts/min), with no change in the other channels. Was a setting of the
   electron head changed then? Should we drop e2 from the combined channel, or treat it as a level
   change (restart the baseline)?
   — Source: Paolo, LOGBOOK 21/11; NOTES §2.3. — Status: open
6. **Configuration ids.** `CONFIGURATION_ID` = 2 in all PSA files 01/12/2024 → 22/12/2025, also after the
   04/08/2024 change of proton bin 3. A PSA file of 12/10/2026 has `CONFIGURATION_ID = 4`. Which id is
   which configuration, and what changed in 2026? (Only needed for the extension to 2026.)
   — Source: NOTES §1.3, §2.3. — Status: open

### B. Labels and ground truth

7. **Tutors' table and backward catalogue as test labels.** Can we use Adel's Yes / Maybe / No and
   `possible forbush_noJuno.xlsx` (certainty high / medium / low) as a test set? Is "Yes" partly based on
   the simulated CME density (as the brief suggests), not only on RADEM? What does "Unevaluated" mean?
   — Source: NOTES §1.3, §3, §6.1. — Status: open
8. **Anchor events.** Can you confirm a few FDs that you consider certain (e.g. 06–07/01/2025,
   24–28/10/2025)? We would use them as anchor events of the test set.
   — Source: NOTES §1.3. — Status: open

### C. NASA lists

9. **2026 list.** Is the 2026 list complete? One entry has an impact time 340 days after its CME
   (`2026-01-22T01:26:00-CME-001`): error in the list? (Only for the extension.)
   — Source: Paolo, LOGBOOK 21/11; NOTES §1.3. — Status: open
10. **Time stamps of the 2024 list.** All 25 rows of `Juice_impacts_2024…csv` are exactly 1 h later than the
    raw list `Juice_impacts_20200101_20260108.xlsx` and Adel's table (e.g. 12:34 vs 11:34Z). We will use the
    raw-list times (UTC): correct? Two of these rows are Impact predictions of 01/01/2025.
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
    — Source: Gaia/Claudia, 21/11. — Status: open
14. **Extension to all of Config 2.** We plan to analyse 01/12/2024 → end of Config 2 in 2026 (PSA raw files).
    When did the configuration change in 2026 (CONFIGURATION_ID 3 and 4: dates and what changed)? Were the
    Feb–Mar 2026 `payload_checkout` days in normal science mode?
    — Source: team decision 21/11; PSA folder `payload_checkout/sc/202602–202603`. — Status: open
15. **ELECTRONS bin 2 dropped.** We removed e2 from the combined channel because of the step of 10/11/2025
    (question 5). Does the step continue in 2026, and are e3–e7 stable there?
    — Source: team decision 21/11. — Status: open
16. **Data access and data in the repository.** The PSA HTTP archive
    (`archives.esac.esa.int/psa/ftp/Juice/juice_radem/data_raw/`) asks for a username and password from our
    network, so we download through the PSA search page. Is there public scripted access for the graders?
    Can we put the small files (NASA lists, your tables) or our derived minute table (~20 MB) in the
    repository or in a release (e.g. Zenodo)?
    — Source: Claudia, 21/11; course rules on data. — Status: open
17. **AMDA.** Which RADEM parameters does AMDA expose (all channels or only protons; raw counts or fluxes)?
    We use the PSA raw files for all channels; AMDA only for quick-looks.
    — Source: tutor's email (AMDA + PSA links). — Status: open

---

## Answered (earlier calls)

- **CSV time stamps:** UTC (checked by us: PSA PROTONS = CSV ch1–ch8 with zero time shift). NOTES §1.3.
- **Configuration in 2025:** a single one (id 2). NOTES §1.3.
- **NASA matching tolerance:** ±24 h main, ±12 h sensitivity (tutor's email after the call of 9 Nov). NOTES §1.2.
