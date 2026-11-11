# PLAN — schedule by call

Simple index: *what* is due at each call. *How* → [`NOTES.md`](NOTES.md) (§ in brackets).
Tick `[x]` when done and write the details in [`LOGBOOK.md`](LOGBOOK.md).

**Key dates:** lab registration form 12 Nov · team of 3 by 18 Nov · calls every Monday from 23 Nov ·
**final submission Thu 17 Dec 2026, 16:00** (report PDF + link to the final GitHub commit).

Suggested split (3 parallel tracks, rotate if needed):
**A** data & preprocessing · **B** labels, NASA matching & evaluation · **C** synthetic data & models.

---

### Phase 1 · until call Mon 23 Nov — data, preprocessing, first look
*(optional quick call Fri 13 Nov 17:00 if blocked)*
- [x] Repository + structure + notes (Gaia, 11/11)
- [ ] Everyone: environment set up, data local, `scripts/01_preprocess.py` runs (README)
- [ ] Read Cane 2000 + RADEM article + NOTES §2 (everyone)
- [ ] A — EDA: gaps, configurations, count levels, noise vs resolution (§3, §4)
- [ ] A — Finish preprocessing: config masks, normalisation, SEP flag check (§5)
- [ ] A — Get the heavy-ion channel(s) (PSA/AMDA or tutors) (§1.3)
- [ ] B — Load all NASA lists + tutors' tables, clean duplicates/groups (§3, §6.4)
- [ ] B — Reproduce Adel's plots (B0) on 24/03/2024 and the "Yes" events (§5 sanity checks)
- [ ] C — Synthetic injector: check it on quiet periods (§6.3)
- [ ] Questions for the call (§1.3)

### Phase 2 · 23 Nov → call Mon 30 Nov — baselines and evaluation framework
- [ ] B — Gold set: labelling protocol + independent labelling + consensus (§6.3)
- [ ] B — Evaluation code: event metrics, NASA matching, superposed epoch analysis (§6.4, §8)
- [ ] A — Baselines B0, B1 with multi-channel coherence (§7)
- [ ] C — Template matching + Poisson fit B2, onset refinement (§6.4, §7)
- [ ] C — Synthetic dataset v1 + hard negatives, detection-limit curve for B1/B2 (§6.3)
- [ ] For the call: first baseline results vs gold set and NASA

### Phase 3 · 30 Nov → call Mon 7 Dec — ML models
- [ ] C — M1 (gradient boosting on features) trained on synthetic (§7.2)
- [ ] C — M2 (1D CNN) if M1 works (§7)
- [ ] A — Error analysis on real data: top false positives / negatives (§7.3)
- [ ] B — Full run on the whole series → FD catalogue + NASA matching table v1 (§6.4)
- [ ] All — Report outline + list of figures (§9)
- [ ] For the call: comparison table B0–M2, choose the final pipeline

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
