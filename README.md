# Forbush decreases in JUICE/RADEM data vs. NASA CME arrival predictions

EPFL CS-433 Machine Learning, Project 2 (ML4Science), in collaboration with ESA (RADEM team).

**Goal.** Detect Forbush decreases (FDs: drops of the galactic cosmic-ray rate caused by the passage of a coronal
mass ejection) in the raw counts of the RADEM radiation monitor on board ESA's JUICE spacecraft, estimate their onset
time, and use them to check the CME arrival times predicted by NASA (CCMC/DONKI, WSA-ENLIL+Cone) at JUICE.

**Scope.** RADEM counts from the ESA PSA, 01/12/2024 to 06/07/2026 (13,992 hourly bins in scope). There are no official
FD labels: the detectors are compared on synthetic FDs injected into real quiet periods, on a gold set built from a
blind labelling quiz, and against the NASA predictions.

**Detectors.** B0 (the tutors' method, daily sums of one channel), B1 (threshold on the relative rate of the combined
GCR channel), B2 (matched filter with a Poisson fit of the onset), M1 (gradient boosting on window features, with a
logistic regression as its baseline) and M2 (1D CNN). M1 and M2 are trained only on synthetic FDs.

> Team documents: [`PLAN.md`](PLAN.md) (schedule by call) · [`NOTES.md`](NOTES.md) (method and decisions) ·
> [`LOGBOOK.md`](LOGBOOK.md) (who did what, where to restart).

## Repository structure

```
├── config/
│   ├── default.yaml          # all parameters + default data paths
│   └── local.example.yaml    # copy to local.yaml (git-ignored) to point to YOUR data
├── data/                     # NOT versioned, see data/README.md
├── src/radem_fd/             # importable package (one module per step of the method)
│   ├── config.py             # load default.yaml, overridden by local.yaml; path() helper
│   ├── io.py                 # load RADEM (PSA and CSV), NASA predictions, tutors' tables
│   ├── psa_download.py       # download of the ESA PSA raw files
│   ├── preprocessing.py      # minute grid, channel masks, hourly resampling, causal baselines, relative rate, SEP flags
│   ├── noise.py              # noise model of the GCR rate for the whitened B2
│   ├── synthetic.py          # injection of synthetic FDs (binomial thinning)
│   ├── dataset.py            # synthetic training set: windows, labels, month-block CV folds
│   ├── baseline_b0.py        # B0: the tutors' method on daily sums
│   ├── detection.py          # B1 threshold, B2 matched-filter bank + Poisson fit of the onset
│   ├── calibration.py        # thresholds at a fixed false-alarm rate (mirror test), recall on injections
│   ├── features.py           # M1 window features
│   ├── models.py             # M1 (HistGradientBoosting), logistic baseline, metrics, permutation importance
│   ├── m2.py                 # M2: fully convolutional 1D CNN (PyTorch), scoring of the real series
│   ├── label_quiz.py         # data of the blind labelling quiz
│   ├── quiz_answers.py       # collection of the quiz answers
│   ├── gold_set.py           # gold set from the quiz answers, comparison of the catalogues with it
│   ├── tutors.py             # the tutors' previous tables in clean form
│   ├── evaluation.py         # event matching, NASA comparison, summary metrics, paired onset errors
│   ├── epoch.py              # superposed epoch analysis around the NASA predictions
│   ├── plotting.py           # quick-look figures (tutors' layout) and B2 event figures
│   ├── insitu.py             # spacecraft aligned with JUICE: expected CME arrival, field + plasma of STEREO-A, Solar Orbiter, Parker Solar Probe
│   └── utils.py              # helpers shared by the scripts (load a script as a module, save a figure)
├── scripts/                  # pipeline steps NN_*.py, run in order (see Reproduce); hash_outputs.py = equivalence check
├── notebooks/                # exploration: 02 tutors' plots, 03 / 03b EDAC counters (negative result)
├── results/{figures,tables}/ # generated outputs (tables and figures are not versioned, except the report figures)
├── models/                   # pre-trained fold models of M1 and M2 (m1_v4, m2_v1), versioned
├── report/                   # LaTeX report (4 pages + references, ethics, appendices) and its figures
└── tests/                    # pytest, 174 tests, no real data needed
```

## Setup

Use the conda environment: it pins every library, including PyTorch (CUDA build if an NVIDIA GPU is found, CPU
build otherwise; no GPU is needed). The code was run with Python 3.14 and all 174 tests pass in this environment.
Run the commands from the repository root.

```bash
conda env create -f environment.yml
conda activate radem-fd
python -m ipykernel install --user --name radem-fd --display-name "Python (radem-fd)"   # Jupyter kernel
nbstripout --install                                                                    # strip notebook outputs at commit time
```

`requirements.txt` lists the same libraries with lower bounds only (Python ≥ 3.10) for a plain `pip install -r
requirements.txt` in a virtual environment; this route is not tested as often as the conda one.

## Data

The data are not in the repository (some files exceed GitHub's 100 MB limit and the tutors provided them). The steps
to get them are in [`data/README.md`](data/README.md):

- **RADEM raw files (all channels):** `python scripts/download_psa.py` downloads them from the ESA PSA archive into
  `data/raw/psa/` (a free ESA COSMOS account is needed; ~0.5 GB, ~600 days).
- **NASA predictions, tutors' tables, `RADEM_data.csv`, EDAC counters:** provided by the tutors (shared folder).
  Put them in `data/raw/` or write their paths in `config/local.yaml` (copy `config/local.example.yaml`; the keys are
  under `paths:`, among them `radem_csv`, `nasa_dir`, `tutors_matching_xlsx`, `tutors_catalogue_xlsx` and `edac_csv`).
- **Labelling quiz answers** (`results/label_quiz/`, not versioned: they contain the annotators' names): needed only by
  the steps that use the gold set (18, 19, 21, 22, 24, 27 to 30). Ask the team for them.

## Reproduce

Everything is run from the repository root. Run times were measured on a laptop without GPU (08/12/2026) and are
rounded; "–" means short (a few seconds) or not measured.

| Step | Command | Output | Time |
|---|---|---|---|
| download | `python scripts/download_psa.py` | `data/raw/psa/archive/` | – |
| 00 | `python scripts/00_psa_to_interim.py` | `data/interim/radem_psa_minutes.parquet`, checks against `RADEM_data.csv` | – |
| 01 | `python scripts/01_preprocess_psa.py` | `data/interim/radem_psa_hourly.parquet` | – |
| 02 | `python scripts/02_baseline_detection.py --channel gcr` (B1 catalogue); also `--threshold -0.02 --out results/tables/candidates_B1_gcr_low.csv` for the dataset builder | `results/tables/candidates_B1_gcr*.csv` | – |
| 03 | `python scripts/03_channel_selection.py` | `results/tables/chsel_*.csv`, `results/figures/chsel_*` | – |
| 02b | `python scripts/02b_b0_catalogue.py` (B0, the tutors' method: daily sums of ch8, gaps version at config `b0.threshold` −2 %, 0.5 false alarms per month; `--mode literal` for Adel's version) | `results/tables/candidates_B0_gaps_ch8.csv` | – |
| 12 | `python scripts/12_b2_catalogue.py` and `--threshold 6 --out results/tables/candidates_B2_gcr_low.csv` | `results/tables/candidates_B2_gcr*.csv` | ~1 min |
| 04 | `python scripts/04_plot_candidates.py [--detector B2]` | `results/figures/candidates_*/` | – |
| 05 | `python scripts/05_nasa_comparison.py --candidates FILE` | `results/tables/nasa_vs_<name>_*.csv` | – |
| 06–08 | quiz and tutors' tables: `06_label_quiz.py`, `07_fetch_quiz_answers.py`, `08_tutor_tables.py` | `results/label_quiz/`, `data/processed/tutors_*.parquet` | – |
| 18 | `python scripts/18_gold_set.py` | `results/label_quiz/gold/gold_events.csv` | – |
| 09, 09b | `python scripts/09_injector_study.py --variant V0` (one run per variant, then `--summary`; `09b` is called by the summary) | `results/tables/injector_study_*.csv`, `results/figures/injector_*` | ~1 min per variant |
| 10 | `python scripts/10_build_dataset.py` | `data/processed/synthetic_v4/`, `results/tables/dataset_synthetic_v4_summary.csv` | ~5 min |
| 11 | `python scripts/11_threshold_calibration.py` | `results/tables/threshold_calibration_*.csv`, `results/figures/threshold_calibration.*` | ~2 min |
| 13 | `python scripts/13_b2_variants.py` | `results/tables/b2_variants_*.csv` | ~15 min |
| 14 | `python scripts/14_null_thresholds.py [--recall]` | `results/tables/null_*.csv` | ~10 s (`--recall` ~6 min) |
| 15 | `python scripts/15_m1_features.py` | `data/processed/synthetic_v4/m1_features_v2/`, `results/tables/m1_feature_check.csv` | ~2.5 min |
| 16 | `python scripts/16_train_m1.py` (`--model logreg` for the baseline; `--eval-saved`: no training, scores of the versioned `models/m1_v4/`, i.e. the M1 of the report on any machine) | `models/m1_v4/`, `results/tables/m1_cv_metrics_<version>.csv`, `m1_importance_<version>.csv` | ~3.5 min |
| 17 | `python scripts/17_m1_hyperparams.py` | `results/tables/m1_hyperparams*_<version>.csv`, `results/figures/m1_hyperparams_<version>.png` | ~7 min |
| 23 | `python scripts/23_train_m2.py` (`--score-only`: real series with the saved models; `--eval-saved`: also their held-out scores and metrics, needed by 21 and 24) | `models/m2_v1/`, `results/tables/m2_cv_metrics_m2_v1.csv` | ~45 min on CPU (`--score-only`: seconds) |
| 20 | `python scripts/20_m1_catalogue.py --far 0.5 1` (`--detector M2` for M2) | `results/tables/candidates_M1_<tag>.csv` | – |
| 19 | `python scripts/19_gold_comparison.py` | `results/tables/gold_{comparison,matches}.csv` | – |
| 21 | `python scripts/21_summary_table.py` (needs 05 for every catalogue) | `results/tables/summary_comparison.csv` | – |
| 22 | `python scripts/22_injector_realism.py` | `results/tables/injector_realism_*.csv` | – |
| 24 | `python scripts/24_m2_diagnostics.py` | `results/tables/m2_diagnostics_*.csv` | – |
| 25 | `python scripts/25_superposed_epoch.py [--strict-sep]` | `results/tables/superposed_epoch_*.csv`, `results/figures/superposed_epoch*` | ~35 s |
| 26 | `python scripts/26_b2_noise_model.py` (values copied into `detection.b2_noise`) | `results/tables/b2_noise_*.csv` | – |
| 27–29 | NASA lags (27), FD details (28), folder for the tutors (29) | `results/figures/`, `results/for_tutors/` | – |
| 30 | `python scripts/30_report_figures.py` | `report/figures/fig_{overview,detectors,epoch}.{pdf,png}` | ~10 s |
| 31 | `python scripts/31_other_instruments.py` (spacecraft aligned with JUICE, Solar-MACH tables of `results/solar_mach/`; STEREO-A, Solar Orbiter and Parker Solar Probe field + plasma downloaded the first time, ~200 MB; signature read by eye, config `other_instruments.assessment`) | `results/solar_mach/aligned_spacecraft_check.csv`, `results/figures/other_instruments/<date>_<spacecraft>.png` | ~3 min (first run), then ~1 min |
| 33 | `python scripts/33_heldout_rules.py` (recall of B0, B1, B2 on the synthetic FDs of the dataset windows, the same windows as M1 / LR / M2, at the thresholds of their catalogues; read by script 21) | `results/tables/heldout_rules_{hits,recall}.csv` | ~15–20 min |
| 32 | `python scripts/32_onset_paired.py` (onset errors of the detectors of `report.detectors` on the same certain + probable gold events: bias, SD, MAE, bias measured on synthetic FDs, paired differences with bootstrap interval and sign test) | `results/tables/gold_onset_{errors,paired,events}.csv` | – |
| 34 | `python scripts/34_gold_schemes.py` (the gold set counted in other ways, config `gold.schemes`: at least 1 or 2 votes, unanimous, one tutor counted twice, majority without one tutor, confidence / agreement weights, Dawid–Skene; metrics of `report.detectors` under every count) | `results/tables/gold_schemes_{events,metrics,annotators}.csv`, `results/figures/gold_schemes.png` | ~1 min |
| 35 | `python scripts/35_final_catalogue.py` (final catalogue and the NASA cases it confirms, for the detectors of config `final.detectors`: table of the cases with the time difference, as CSV and LaTeX, and one RADEM figure per case; `--detectors M1`, `--types` for other impact types) | `results/tables/final_<det>_{catalogue,nasa_cases}.csv`, `final_<det>_nasa_cases.tex`, `results/figures/nasa_cases_<det>/` | ~1 min |
| report | `cd report && latexmk -pdf main.tex` | `report/main.pdf` | – |
| tests | `pytest -q` | 184 tests | ~30 s |

Scripts 05, 19, 20, 21 and 27 to 29 take the catalogue to use on the command line; their docstrings list the options
and the inputs they expect. The model-comparison table of the report is built by script 21 from the outputs of 05, 11,
16, 19, 20 and 23.

**Check that a refactoring changes no result.** `scripts/hash_outputs.py snapshot OUT.json PATH...` records the sha256 of
every CSV, Parquet, PNG, model and YAML file under the given paths; `compare BEFORE.json AFTER.json` lists the files that
differ (PDFs are skipped because matplotlib writes the date in them).

## From the report to the code

| Report | Script | File |
|---|---|---|
| Fig. 1 (overview, one FD in detail) | 30, from 01, 18, 02, 12, 20 | `report/figures/fig_overview.*` |
| Fig. 2 (detectors at the same number of candidates) | 30, from 21 | `report/figures/fig_detectors.*` |
| Fig. 3 (superposed epoch) | 30, from 25 | `report/figures/fig_epoch.*` |
| Table I (detectors: synthetic recall, gold set, NASA) | 21, from 05, 11 or 33, 16, 19, 20, 23 | `results/tables/summary_comparison.csv` |
| Training vs held-out AP of M1, LR and M2 | 16, 23 | `results/tables/m1_cv_metrics_<version>.csv`, `m2_cv_metrics_m2_v1.csv` |
| Hyper-parameter search of M1 (appendix, Table II) | 17 | `results/tables/m1_hyperparams_summary_m1_v4.csv` |
| Thresholds and search ranges of B0, B1, B2 (Table II) | 11, 13 | `results/tables/threshold_calibration_thresholds.csv`, `b2_variants_*.csv` |
| Realism of the injected FDs (AUC) | 22 | `results/tables/injector_realism_summary.csv` |
| NASA tolerance (appendix) | 05 | `results/tables/nasa_vs_<name>_summary.csv` |
| Superposed epoch numbers | 25 | `results/tables/superposed_epoch_summary.csv` |
| Cohen's kappa of the annotators | 18 | `results/label_quiz/gold/agreement.csv` |
| Onset errors on the same gold events (bias, paired comparison) | 32, from 11, 16, 18, 20, 23 | `results/tables/gold_onset_errors.csv`, `gold_onset_paired.csv` |
| EDAC counters (negative result) | notebooks 03, 03b | `notebooks/03_edac_quicklook_cb.ipynb`, `notebooks/03b_edac_events.ipynb` |

## Pre-trained models

The fold models of the final detectors are versioned, so that the real series can be scored without retraining:

- `models/m1_v4/fold-<k>.joblib` (5 × 1.1 MB): `joblib.load` returns a dict with `model` (scikit-learn
  `HistGradientBoostingClassifier`), `columns` (the 40 input features) and `fold`. Load them with scikit-learn 1.9.1,
  the version of `environment.yml`, since joblib files are not guaranteed to load with other versions.
- `models/m2_v1/fold-<k>.pt` (5 × 0.13 MB): `state_dict` of `radem_fd.m2.M2Net`; load with
  `torch.load(path, weights_only=True)` and `radem_fd.m2.build(cfg)`. `python scripts/23_train_m2.py --score-only`
  scores the real series with them.

Fold `k` is the model trained without the month blocks of fold `k`; the real series is scored cross-fitted (each hour
by the model that did not see its month). Other model versions are produced by scripts 16 and 23, written to `models/`
and are not versioned (`.gitignore` keeps only these two).

## Team

- Gaia Di Paolo (gaia.dipaolo@epfl.ch)
- Paolo Cermelli (paolo.cermelli@epfl.ch)
- Claudia Berra (claudia.berra@epfl.ch)

## Data and libraries

Data: RADEM raw counts from the ESA Planetary Science Archive (JUICE/RADEM), CME predictions from the NASA CCMC DONKI
database, previous work and EDAC counters from the tutors. Libraries: numpy, pandas, scipy, matplotlib, scikit-learn,
PyTorch, cdflib (PSA `.cdf` files), pyarrow (Parquet), pyyaml, openpyxl, pytest (versions in `environment.yml`).
