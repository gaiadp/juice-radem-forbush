# PLAN — schedule by call

Simple index: *what* is due at each call. *How* → [`NOTES.md`](NOTES.md) (§ in brackets).
Tick `[x]` when done and write the details in [`LOGBOOK.md`](LOGBOOK.md).

**Key dates:** lab registration form 12 Nov · team of 3 by 18 Nov · calls every Monday from 23 Nov ·
**final submission Thu 17 Dec 2026, 16:00** (report PDF + link to the final GitHub commit).

**Scope:** Config 2, 11/07/2024 → 31/03/2026 (NOTES §1.4). Config 1 only as an extension (end of this file).

Suggested split (3 parallel tracks, rotate if needed):
**A** data & preprocessing · **B** labels, NASA matching & evaluation · **C** synthetic data & models.

---

### Phase 1 · until call Mon 23 Nov — data, preprocessing, first look
*(optional quick call Fri 13 Nov 17:00 if blocked)*
- [x] Repository + structure + notes (Gaia, 11/11)
- [ ] Everyone: environment set up, data local, `scripts/01_preprocess.py` runs (README)
- [ ] Read Cane 2000 + RADEM article + NOTES §2 (everyone)
- [ ] A — EDA: gaps, configurations, count levels, noise vs resolution (§3, §4)
- [ ] A — Finish preprocessing for the Config 2 scope: gaps, SEP flag on hourly ch1 (§1.4, §5)
- [ ] A — **Priority:** get the heavy-ion channel(s) (PSA/AMDA or tutors): in Config 2 ch8 is the only GCR channel (§1.3, §2.3)
- [ ] B — Load all NASA lists + tutors' tables, clean duplicates/groups (§3, §6.4)
- [ ] B — Reproduce Adel's plots on 2–3 Config 2 events (e.g. 02/06/2025 and the "Yes" events): daily sums must match (§5 sanity checks)
- [ ] C — Synthetic injector: check it on quiet periods (§6.3)
- [ ] Questions for the call (§1.3): heavy-ion channels, configuration changes in 2026

### Phase 2 · 23 Nov → call Mon 30 Nov — baselines and evaluation framework
- [ ] B — Gold set: labelling protocol + independent labelling + consensus, blind (RADEM data only, before running models; compare with Adel afterwards) (§6.3)
- [ ] B — Evaluation code: event metrics, NASA matching, superposed epoch analysis (§6.4, §8)
- [ ] A — Baselines B0 (literal + gaps handled) and B1; multi-channel coherence only if we have the heavy-ion channels (§7)
- [ ] C — Template matching + Poisson fit B2, onset refinement (§6.4, §7)
- [ ] C — Synthetic dataset v1 + hard negatives (time-block splits, ±14 d buffer around gold-set events), detection-limit curve for B1/B2 (§6.3)
- [ ] For the call: first baseline results vs gold set and NASA

### Phase 3 · 30 Nov → call Mon 7 Dec — ML models
- [ ] C — M1 (gradient boosting on features) trained on synthetic (§7.2)
- [ ] C — M2 (1D CNN) if M1 works (§7)
- [ ] A — Error analysis on real data: top false positives / negatives (§7.3)
- [ ] B — Full run on the main period → FD catalogue + NASA matching table v1, ±24 h main tolerance (§1.4, §6.4)
- [ ] All — Report outline + list of figures (§9)
- [ ] For the call: comparison table B0–M2, choose the final pipeline; go / no-go for the Config 1 extension

### Phase 4 · 7 Dec → call Mon 14 Dec — final results and report draft
- [ ] Freeze experiments by ~10 Dec (only fixes afterwards)
- [ ] Final tables/figures with bootstrap CIs (§8)
- [ ] Report draft complete, incl. ethics section and AI-usage appendix (§9)
- [ ] README reproducibility: run everything from a clean clone
- [ ] For the call: send the draft report to the tutors before the call

### Phase 5 · 14 Dec → **Thu 17 Dec 16:00** — submission
- [ ] Integrate tutors' feedback
- [ ] Proofreading (external person), page limit, figure labels
- [ ] Final commit + link `.../tree/<commit-hash>`; submit on mlcourse.epfl.ch (target: 16 Dec evening)

---

### Extension · only if the main pipeline is finished (decision at the call of 7 Dec)
- [ ] Config 1 (30/08/2023 → 04/07/2024): configuration masks and normalisation (NOTES §1.4, §5 steps 3, 4, 6), then rerun detection and NASA matching
