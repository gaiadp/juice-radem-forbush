# Forbush decreases in JUICE/RADEM data vs. NASA CME arrival predictions

EPFL CS-433 Machine Learning, Project 2 (ML4Science), in collaboration with ESA (JUICE RADEM team).
Team: Gaia Di Paolo (gaia.dipaolo@epfl.ch), Paolo Cermelli (paolo.cermelli@epfl.ch), Claudia Berra
(claudia.berra@epfl.ch).

**Goal.** Detect Forbush decreases (FDs: drops of a few % of the galactic cosmic-ray rate caused by the passage of a
coronal mass ejection, CME) in the raw counts of the RADEM radiation monitor on board ESA's JUICE spacecraft, date
their onset, and use them to check the CME arrival times at JUICE predicted by NASA (CCMC/DONKI).

> **Note.** The FD catalogue is not a ground truth and is subject to further refinement: a NASA prediction marked "not observed" does not necessarily mean that the forecast was wrong.

**Approach.** There are no FD labels, and the NASA predictions cannot be used for training, otherwise the final
comparison with them would be circular. So:
- **training**: synthetic FDs injected into the real counts (binomial thinning keeps the Poisson noise), so every
  training example has an exact onset;
- **testing**: a gold set from a blind labelling quiz answered by five experts;
- **NASA**: used only at the end, compared with chance.

**Detectors**, all compared at the same number of candidates: B0 (the tutors' method, daily sums of one channel), B1
(threshold on the hourly rate of a combined, less noisy channel), B2 (matched filter for the FD shape), M1 (gradient
boosting on 40 window features, the final detector), a logistic regression on the same features (linear baseline of
M1) and M2 (1D CNN on the hourly series). The main figures are in [`results/figures/main/`](results/figures/main/).

## Repository structure

```
├── README.md
├── run_all.py                # runs the whole pipeline in order with the versioned models (see "Reproduce the results")
├── environment.yml           # conda environment (exact versions); requirements.txt: the same for pip
├── config/
│   ├── default.yaml          # every parameter (period, channels, thresholds, models) and the default data paths
│   └── local.example.yaml    # copy to config/local.yaml (git-ignored) to point to data stored elsewhere
├── data/                     # not versioned (see "Data"), except:
│   ├── README.md             # sources, download, file formats, columns of the interim tables
│   ├── raw/nasa/             # NASA predictions of CME arrival at JUICE (input of the NASA comparison)
│   ├── raw/edac/             # JUICE EDAC counters (input of notebooks 03 / 03b)
│   └── gold/                 # anonymised answers + key of the labelling quiz (input of the gold set, script 18)
├── src/radem_fd/             # importable package: all the logic, one module per part of the method
│   ├── config.py             # load default.yaml (+ local.yaml); path() helper
│   ├── io.py                 # read RADEM (PSA CDF files and CSV), NASA predictions, tutors' tables
│   ├── psa_download.py       # download of the ESA PSA raw files
│   ├── preprocessing.py      # minute grid, channel masks, hourly series, causal baselines, relative rate, SEP flags
│   ├── synthetic.py          # injection of synthetic FDs (binomial thinning)
│   ├── dataset.py            # synthetic training set: 14-day windows, hourly labels, month-block folds
│   ├── baseline_b0.py        # B0: the tutors' method on daily sums
│   ├── detection.py          # B1 threshold; B2 matched-filter bank + Poisson fit of the onset
│   ├── noise.py              # noise model of the GCR rate (B2 variant, rejected)
│   ├── calibration.py        # thresholds at a fixed false-alarm rate without labels (mirror test), recall
│   ├── features.py           # the 40 window features of M1
│   ├── models.py             # M1 (HistGradientBoosting), logistic baseline, metrics, permutation importance
│   ├── m2.py                 # M2: dilated 1D CNN (PyTorch), scoring of the real series
│   ├── label_quiz.py         # panels of the blind labelling quiz
│   ├── quiz_answers.py       # collection and anonymisation of the quiz answers
│   ├── gold_set.py           # gold set (consensus of the answers), comparison of a catalogue with it
│   ├── gold_schemes.py       # the votes counted in other ways (sensitivity check)
│   ├── evaluation.py         # event matching, NASA comparison vs chance, FD profile, paired onset errors
│   ├── epoch.py              # superposed epoch analysis around the NASA predictions
│   ├── final_catalogue.py    # final catalogue and the NASA cases it confirms
│   ├── insitu.py             # spacecraft aligned with JUICE (STEREO-A, Solar Orbiter, Parker Solar Probe)
│   ├── tutors.py             # the tutors' previous tables in clean form
│   ├── plotting.py           # figures (layout of the tutors' quick-look plots)
│   └── utils.py              # helpers shared by the scripts
├── scripts/                  # one script per step, NN_name.py (numbered in the order they were written: the order
│   │                         # to run them is in "Reproduce the results"); download_psa.py; hash_outputs.py
│   ├── apps_script/          # Google Apps Script that collected the quiz answers online (not Python, not needed to reproduce)
│   └── extra/                # checks not used in the results and material sent to the tutors (see "Other scripts")
├── tests/                    # pytest, 191 tests on small simulated data (no real data needed)
├── notebooks/                # exploration only: 02 tutors' plots reproduced, 03 / 03b EDAC counters (negative result)
├── models/                   # pre-trained fold models of M1 (m1_v4), its logistic baseline (m1_v4_logreg), M2 (m2_v1)
└── results/
    ├── tables/               # outputs; the tables behind the main numbers are versioned (.gitignore)
    ├── figures/              # outputs, not versioned, except main/ (the report figures, scripts 30 and 36)
    ├── label_quiz/gold/      # gold set (script 18); gold_events.csv and agreement.csv are versioned
    └── solar_mach/           # spacecraft aligned with JUICE (scripts 37 and 31, versioned)
```

The scripts only parse options, read and write files: the computations are in `src/radem_fd/`, so the tests cover
them. Every script starts with a docstring that lists its inputs, outputs and options. Paths are never written in
the code: they come from `config/default.yaml`, overridden by `config/local.yaml` if present.

## Setup

Run on Windows 11 with conda; no GPU needed. Run every command from the repository root.

```bash
conda env create -f environment.yml
conda activate radem-fd
pytest -q                    # 191 tests, about 1 min
```

Without conda: Python 3.14 and `pip install -r requirements.txt` (same versions). For the notebooks:
`python -m ipykernel install --user --name radem-fd` and `nbstripout --install` (strips outputs at commit).

## Data

| Data | Needed for | How to get it |
|---|---|---|
| RADEM raw files (ESA PSA, all channels, CDF, ~0.5 GB) | everything | `scripts/download_psa.py` (below) |
| NASA predictions of CME arrival at JUICE (`Juice_impacts_*.csv` / `.xlsx`, from CCMC/DONKI) | steps 05, 21, 25, 30, 35 | in the repository, `data/raw/nasa/` (shared by the ESA tutors) |
| Quiz answers (anonymised) and key | gold set, steps 18 → 35 | in the repository, `data/gold/` |
| Pre-trained models of M1, its logistic baseline and M2 | to score without retraining | in the repository, `models/` |
| Field and plasma of STEREO-A, Solar Orbiter, Parker Solar Probe | step 31 (supplementary) | downloaded by the script (public, no account) |
| JUICE EDAC counters (`EDAC_forward_diff.xls`) | notebooks 03 / 03b (supplementary) | in the repository, `data/raw/edac/` (sent by the ESA tutors) |
| `RADEM_data.csv` (first file of the tutors: proton ch1–ch8 only, replaced by the PSA files) | optional comparison of step 00 | not in the repository: run step 00 with `--no-compare` |
| Tutors' previous analysis (Adel's matching table, backward FD catalogue, html plots) | checks only (`extra/08`, notebook 02) | private, not in the repository and not distributed |

Every step of "Reproduce the results" and the EDAC notebooks run with the RADEM download, the files in the
repository and the public downloads of step 31. The tutors' previous analysis is private: `scripts/extra/08_tutor_tables.py` and
`notebooks/02_reproduce_tutor_plots.ipynb` cannot be run from a clone, and no result depends on them (B0 only
re-implements the tutors' method, `src/radem_fd/baseline_b0.py`).

**RADEM download.** The PSA archive needs a free ESA COSMOS account
(https://www.cosmos.esa.int/web/psa/self-registration). The script uses only the Python standard library and skips
files already downloaded, so it can be run again if it stops.

```bash
# Linux / macOS
export PSA_USER=your_cosmos_user          # the password is asked at the prompt (or: export PSA_PASSWORD=...)
python scripts/download_psa.py --dry-run  # list the files, download nothing
python scripts/download_psa.py           # period of config `period`: 15/11/2024 -> 06/07/2026, into data/raw/psa/archive/
```
```powershell
# Windows PowerShell
$env:PSA_USER = "your_cosmos_user"
python scripts/download_psa.py
```

Without the script, the same files can be downloaded by hand from the PSA search page
(https://psa.esa.int/psa/#/pages/search; JUICE / RADEM, raw `sc` and `hk` products) for **15/11/2024 → 06/07/2026**:
the analysis starts on 01/12/2024, and the two weeks before it are needed by the causal 14-day baseline (config
`period`). Details in `data/README.md`, Sources. Any folder layout under `data/raw/psa/` works: the files are found
recursively and the latest version of each day is kept.

Data stored elsewhere: copy `config/local.example.yaml` to `config/local.yaml` and write the paths there. Formats,
known quirks of the files and the columns of every interim table are in [`data/README.md`](data/README.md).

## Reproduce the results

The commands below rebuild every number, table and figure, in this order. Times measured in one full run (about 45 min
in total, supplementary analyses included), rounded; "–" means less than 30 s. M1, its logistic baseline and M2 are
scored with the versioned models (`--eval-saved`): retraining is possible (same scripts without the option) but not
bit-identical across machines, because the multithreaded sums of the boosting and of PyTorch differ.

**One command.** After the RADEM download (section "Data"), `run_all.py` runs the steps below in this order, with the
versioned models (no retraining of M1, its logistic baseline or M2; only the two ablations of step 12 are trained,
since they are not versioned), and stops at the first error:

```bash
python run_all.py --check            # steps 1-23 below, then script 34; compares the outputs with the versioned ones
python run_all.py --check --extra    # + the supplementary analyses below that do not need internet (03, 14, 17, 22, 27)
python run_all.py --online           # + scripts 37 and 31 (JPL Horizons and spacecraft data, internet)
python run_all.py --list             # the steps; --dry-run prints the commands, --from N resumes at step N
```

`--check` hashes the tables, the PNG figures, the gold set and the Solar-MACH tables before and after the run and
lists the files that changed (PDF files embed their creation date and are not compared). In a test from a fresh copy
of the repository (Linux, 8 cores; 57 min for the main steps, 74 min with `--extra`), every table behind the numbers of
the report was reproduced identically (Table I rows, final catalogue, NASA cases and comparisons, gold set, onset
errors, superposed epoch, Solar-MACH tables). Expected differences: the two ablations of step 12 and the sweep of
script 17 retrain models, so their numbers (App. B, C) move slightly; the training metrics of M1 and LR
(`m1_cv_metrics_*.csv`) can differ in the 4th decimal; and the figures can be cropped slightly differently on another
machine (same content).

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `python scripts/00_psa_to_interim.py` (`--no-compare` without `RADEM_data.csv`) | PSA files → minute table `data/interim/radem_psa_minutes.parquet` | ~1 min |
| 2 | `python scripts/01_preprocess_psa.py` | hourly series, channel masks, combined GCR channel, SEP flags → `radem_psa_hourly.parquet` | – |
| 3 | `python scripts/18_gold_set.py` | gold set from `data/gold/` → `results/label_quiz/gold/` | – |
| 4 | `python scripts/02_baseline_detection.py --channel gcr` and `... --channel gcr --threshold -0.02 --out results/tables/candidates_B1_gcr_low.csv` | B1 catalogue; low-threshold one for the dataset labels | – |
| 5 | `python scripts/02b_b0_catalogue.py` | B0 catalogue | – |
| 6 | `python scripts/12_b2_catalogue.py` and `... --threshold 6 --out results/tables/candidates_B2_gcr_low.csv` | B2 catalogue; low-threshold one | ~1.5 min |
| 7 | `python scripts/10_build_dataset.py` | synthetic training set: 12,000 windows of 14 days, 5 month-block folds | ~5 min |
| 8 | `python scripts/11_threshold_calibration.py` | thresholds of B0, B1, B2 at 0.5 false alarms per month (mirror test) | ~2 min |
| 9 | `python scripts/15_m1_features.py` | the 40 window features | ~3.5 min |
| 10 | `python scripts/16_train_m1.py --eval-saved` | M1: held-out scores, average precision, real series | ~2 min |
| 11 | `python scripts/16_train_m1.py --model logreg --m1-version m1_v4_logreg --eval-saved` | logistic baseline | ~0.5 min |
| 12 | `python scripts/16_train_m1.py --only-families b2 --m1-version m1_v4_b2only` and `python scripts/16_train_m1.py --only-families drop asymmetry coherence quality b2 --m1-version m1_v4_noSEP` | ablations of M1: the 4 B2 features only; every feature except the 7 SEP ones (retrained, models not versioned) | ~3 min |
| 13 | `python scripts/23_train_m2.py --eval-saved` | M2: held-out scores, real series (training: ~45 min) | ~1 min |
| 14 | `python scripts/20_m1_catalogue.py --far 0.5 1`, the same with `--m1-version m1_v4_logreg`, `--m1-version m1_v4_b2only`, `--m1-version m1_v4_noSEP` and `--detector M2` | catalogues of M1, LR, the two ablations and M2: at 0.5 and 1 false alarm per month and with as many candidates as B1 and B2 | – |
| 15 | `python scripts/05_nasa_comparison.py --candidates FILE` for every catalogue (loop below) | NASA predictions confirmed, vs chance | ~10 min (24 catalogues) |
| 16 | `python scripts/19_gold_comparison.py` | recall and precision on the gold set | – |
| 17 | `python scripts/33_heldout_rules.py` | recall of B0, B1, B2 on the same synthetic FDs as M1, and paired comparison with M1 (McNemar) | ~4.5 min |
| 18 | `python scripts/21_summary_table.py` | summary table of every detector → `results/tables/summary_comparison.csv` | – |
| 19 | `python scripts/32_onset_paired.py` | onset errors of the detectors on the same gold events | – |
| 20 | `python scripts/25_superposed_epoch.py` | average rate around the NASA predictions | ~1 min |
| 21 | `python scripts/30_main_figures.py` | main figures → `results/figures/main/` | – |
| 22 | `python scripts/35_final_catalogue.py` | final catalogue, table of the NASA cases | – |
| 23 | `python scripts/36_report_case_figures.py` | case figures of the report (Fig. 4, 5, 7) → `results/figures/main/fig_case_*.pdf` | – |

Loop of step 15 (every catalogue except the low-threshold ones):
```bash
for f in results/tables/candidates_*.csv; do case $f in *_low.csv) ;; *) python scripts/05_nasa_comparison.py --candidates "$f";; esac; done
```
```powershell
Get-ChildItem results/tables/candidates_*.csv | Where-Object { $_.BaseName -notlike '*_low' } | ForEach-Object { python scripts/05_nasa_comparison.py --candidates $_.FullName }
```

**Supplementary analyses** (checks of a choice):

| Command | What it does |
|---|---|
| `python scripts/03_channel_selection.py` | choice of the channels combined into the GCR channel |
| `python scripts/09_injector_study.py --variant V0` (one run per variant, then `--summary`) | comparison of the synthetic-FD injectors (the injection code is also used by step 8) |
| `python scripts/14_null_thresholds.py` | thresholds from a second false-alarm estimate (real hours far from known events) |
| `python scripts/17_m1_hyperparams.py` | sensitivity of M1 to its hyper-parameters (~6 min) |
| `python scripts/22_injector_realism.py` | can a classifier tell injected from real FDs? (AUC; ~1.5 min) |
| `python scripts/34_gold_schemes.py` | the expert votes counted in other ways (Dawid–Skene, weights, ...) |
| `python scripts/27_nasa_lag_distribution.py` | distribution of the lag FD onset − NASA arrival |
| `python scripts/37_solar_mach_tables.py` | Impact predictions without an FD, FDs without a prediction, spacecraft aligned with JUICE (JPL Horizons, internet) |
| `python scripts/31_other_instruments.py` | spacecraft aligned with JUICE: is the CME seen there? (after 37; downloads ~200 MB) |

**Other scripts** (not needed for the results):
- `scripts/06_label_quiz.py` built the quiz page; `scripts/07_fetch_quiz_answers.py --anonymise` downloaded the
  answers (with a private token) and wrote the anonymised copy in `data/gold/`.
- `scripts/extra/`: quick-look figures of the candidates (04), the tutors' tables (08), B2 variants and noise model
  that we rejected (13, 26), checks of M2 (24), figures and package sent to the tutors (28, 29).
- `scripts/hash_outputs.py snapshot OUT.json PATH...` / `compare A.json B.json`: sha256 of every output, to check
  that a change of the code leaves the results unchanged.

## From the code to the report

Sections, figures, tables and appendices as numbered in the report; tables in `results/tables/` unless a folder is
given. The file marked * is not versioned: it is rebuilt by the script.

| Report | Script | File |
|---|---|---|
| Sec. II and App. A: combined channel `gcr`, choice of the channels | 03, from 00, 01 | `chsel_*.csv`* |
| Fig. 1 (overview, one FD in detail) | 30, from 01, 02, 12, 18, 20 | `results/figures/main/fig_overview.*` |
| Sec. III: gold set, agreement of the experts (Cohen's kappa) | 18 | `results/label_quiz/gold/gold_events.csv`, `agreement.csv` |
| Table I | 21, from 02, 02b, 05, 12, 16, 18, 20, 23, 33 | `summary_comparison.csv`, rows `B0_gaps_ch8`, `B1_gcr`, `B2_gcr`, `M1_m1_v4_logreg_n18_as_B2_gcr`, `M1_m1_v4_n18_as_B2_gcr`, `M2_m2_v1_n18_as_B2_gcr` |
| Fig. 2 (detectors at the same number of candidates) | 30, from 21 | `results/figures/main/fig_detectors.*` |
| Sec. V: synthetic recall of B0, B1, B2 on the same FDs as M1 | 33 | `heldout_rules_recall.csv` |
| Sec. V: M1 vs B1 on the same FDs (222 vs 98, McNemar), fall time of the deep FDs M1 misses | 33, from 16, 20 | `heldout_paired.csv` |
| App. C: conservative chance correction (gain of M1 over B1 at 3–5 %) | 33, from 16, 20 | `heldout_paired.csv`, columns `recall_cons_*`, `gain_cons*` |
| Sec. V and App. E: onset errors on the same gold events | 32 | `gold_onset_errors.csv`, `gold_onset_paired.csv` |
| Sec. V: final catalogue of M1 | 35 | `final_M1_catalogue.csv` |
| Sec. V: NASA predictions confirmed, median lag | 05, 21 | `nasa_vs_<catalogue>_summary.csv`, `summary_comparison.csv` |
| Sec. V: error of the single confirmed Impact predictions (mean of \|Δt\|, about 6 h) | 35 | `final_M1_nasa_cases.csv`, column `lag_h` |
| App. B, Table II (hyper-parameters and search ranges) | 17; config `m1`, `m2` | `m1_hyperparams_summary_m1_v4.csv`, `config/default.yaml` |
| App. C: training vs held-out average precision | 16, 23 | `m1_cv_metrics_m1_v4.csv`, `m1_cv_metrics_m1_v4_logreg.csv`, `m2_cv_metrics_m2_v1.csv` |
| App. C: ablations of M1 | 16, 20, 05, 21 (step 12) | `summary_comparison.csv`, rows `M1_m1_v4_b2only_*`, `M1_m1_v4_noSEP_*`; `m1_cv_metrics_m1_v4_b2only.csv`, `..._noSEP.csv` |
| Sec. V and App. C: realism of the injected FDs (AUC) | 22 | `injector_realism_summary.csv` |
| App. D: the expert votes counted in other ways | 34 | `gold_schemes_metrics.csv` |
| App. F, Table III (final catalogue of M1) | 35 | `final_M1_catalogue.csv` |
| App. G, Table IV (NASA tolerance) | 05 | `nasa_vs_<catalogue>_summary.csv` (rows `group`, `Impact`) |
| App. G, Fig. 3 (superposed epoch) | 30, from 25 | `results/figures/main/fig_epoch.*`, `superposed_epoch_summary.csv` |
| App. G, Table V (NASA cases confirmed by M1) | 35 | `final_M1_nasa_cases.{csv,tex}` |
| App. G, Fig. 4 and 5; App. J, Fig. 7 (case figures) | 36 | `results/figures/main/fig_case_{m1,dec2024,punch}.pdf` |
| App. H: spacecraft aligned with JUICE | 37, 31 | `results/solar_mach/*.csv` (signatures read by eye, see its README) |
| App. I, Fig. 6: EDAC counters | notebooks 03, 03b | `notebooks/03_edac_quicklook.ipynb`, `03b_edac_events.ipynb` |
| App. J: B0 and B1 around the PUNCH event | 02, 02b | `candidates_B1_gcr_low.csv`*, `candidates_B0_gaps_ch8.csv`* |

## Pre-trained models

- `models/m1_v4/fold-<k>.joblib` (5 × 1.1 MB): `joblib.load` gives a dict with `model` (scikit-learn
  `HistGradientBoostingClassifier`), `columns` (the 40 features) and `fold`. Load with scikit-learn 1.9.1 (joblib
  files are not guaranteed to load with other versions).
- `models/m1_v4_logreg/fold-<k>.joblib` (5 × 6 KB): same dict, with `model` a scikit-learn pipeline (median
  imputation with missing-value indicators, standardisation, `LogisticRegression`); same scikit-learn version.
- `models/m2_v1/fold-<k>.pt` (5 × 0.13 MB): `state_dict` of `radem_fd.m2.M2Net`; load with
  `torch.load(path, weights_only=True)` into `radem_fd.m2.build(cfg)`.

Fold `k` is trained without the months of fold `k`; each hour of the real series is scored by the model that did not
see its month (cross-fitting).

## Data sources and libraries

- RADEM raw data: ESA Planetary Science Archive, JUICE/RADEM (https://psa.esa.int).
- CME arrival predictions at JUICE: NASA CCMC, DONKI (https://kauai.ccmc.gsfc.nasa.gov/DONKI/), shared by the tutors
  (copy in `data/raw/nasa/`).
- JUICE EDAC counters: sent by the ESA tutors (copy in `data/raw/edac/`).
- STEREO-A: STEREO Science Center; Solar Orbiter and Parker Solar Probe: NASA SPDF, COHOWeb.
- Libraries: numpy, pandas, scipy, matplotlib, scikit-learn, PyTorch, cdflib, pyarrow, pyyaml, openpyxl, pytest
  (versions in `environment.yml`).
