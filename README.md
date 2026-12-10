# Forbush decreases in JUICE/RADEM data vs. NASA CME arrival predictions

EPFL CS-433 Machine Learning — Project 2 (ML4Science), in collaboration with the RADEM team.

**Goal.** Detect Forbush decreases (FDs: drops of the galactic cosmic-ray rate caused by the
passage of a coronal mass ejection) in the raw counts of the RADEM radiation monitor on board
ESA's JUICE spacecraft, estimate their onset time, and use them to validate the CME arrival
times predicted by NASA (CCMC/DONKI, WSA-ENLIL+Cone) at JUICE.

> Team docs: [`PLAN.md`](PLAN.md) (schedule by call) · [`NOTES.md`](NOTES.md) (method, decisions, tips) ·
> [`LOGBOOK.md`](LOGBOOK.md) (who did what, where to restart).

## Repository structure

```
├── config/
│   ├── default.yaml          # all parameters + default data paths
│   └── local.example.yaml    # copy to local.yaml (git-ignored) to point to YOUR data
├── data/                     # NOT versioned, see data/README.md
├── src/radem_fd/             # importable package
│   ├── io.py                 # load RADEM, NASA predictions, tutors' tables
│   ├── preprocessing.py      # minute grid, exclusions, resampling, baseline, x_rel, SEP flag
│   ├── synthetic.py          # injection of synthetic FDs (binomial thinning)
│   ├── detection.py          # non-ML detectors: B1 threshold, B2 matched-filter bank (phase 1)
│   ├── calibration.py        # thresholds at a fixed false-alarm rate (mirror test) + recall on injections
│   ├── features.py           # sliding windows + hand-crafted features
│   ├── models.py             # ML models (GBM, 1D-CNN)
│   ├── evaluation.py         # event matching, metrics, NASA comparison
│   ├── plotting.py           # quick-look figures (tutors' layout): plot_event (CSV), plot_psa_event (PSA)
│   ├── insitu.py             # spacecraft aligned with JUICE: expected CME arrival, STEREO-A field + plasma
│   └── utils.py              # helpers shared by the scripts (load another script as a module, save a figure)
├── scripts/                  # pipeline steps, run in order (01_, 02_, ...)
├── notebooks/                # exploration (NN_topic_initials.ipynb)
├── results/{figures,tables}/ # generated outputs
├── models/                   # trained models (not versioned)
├── report/                   # LaTeX report (4 pages)
└── tests/
```

## Setup

> **Note:** the package lists (`requirements.txt`, `environment.yml`) are **provisional** and still
> to be reviewed (which optional libraries we keep, PyTorch for the 1D-CNN, version pins).

Python **≥ 3.10** is required (the code uses `X | None` type hints). Two options, both run from the repository root.
**Use option B (conda, `environment.yml`)**, so that the whole team runs the same library versions
(NOTES §10); option A is only a fallback.

**Option A: pip + venv**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Option B: conda** with [`environment.yml`](environment.yml) (conda-forge only, exact versions pinned).
It also includes PyTorch (still commented out in `requirements.txt`): conda installs the CUDA build
if it finds an NVIDIA GPU, the CPU build otherwise.

```bash
conda env create -f environment.yml
conda activate radem-fd
python -m ipykernel install --user --name radem-fd --display-name "Python (radem-fd)"   # Jupyter kernel
# after changes to environment.yml: conda env update -f environment.yml --prune
```

**Then, in both cases:**

```bash
nbstripout --install          # strip notebook outputs at commit time
cp config/local.example.yaml config/local.yaml   # ONLY if your data are not in data/raw/; then edit the paths
```

## Data

See [`data/README.md`](data/README.md). Data are not in the repository: put them in `data/raw/`
or set your own paths in `config/local.yaml`. Besides the tutors' files, the raw RADEM files with all
channels come from the ESA PSA (`data/raw/psa/`, how to get them in `data/README.md`).
Main scope: 2025 (see [`NOTES.md`](NOTES.md) §1.4).

## Reproduce

```bash
# main pipeline for 2025 (ESA PSA raw files, all channels)
python scripts/download_psa.py            # ESA PSA raw files (sc + hk) -> data/raw/psa/archive/
                                          #   (period of config `period`, or --start / --end; --dry-run to list)
python scripts/00_psa_to_interim.py        # -> data/interim/radem_psa_minutes.parquet (+ checks vs RADEM_data.csv)
python scripts/01_preprocess_psa.py        # -> data/interim/radem_psa_hourly.parquet
python scripts/02_baseline_detection.py    # B1, --channel ch8 by default (--channel gcr = combined channel), threshold
                                           #   of config `detection` (calibrated, 0.5 false alarms per month)
                                           #   -> results/tables/candidates_B1_<channel>.csv; for the dataset builder also
                                           #   --channel gcr --threshold -0.02 --out results/tables/candidates_B1_gcr_low.csv
python scripts/03_channel_selection.py     # -> results/tables/chsel_*.csv, report/figures/chsel_*.{pdf,png}
python scripts/04_plot_candidates.py       # quick-look figure of each B1 candidate, --channel gcr by default;
                                           #   --detector B2 for the B2 catalogue (after script 12)
                                           #   -> results/figures/candidates_<B1|B2>_<channel>/*.png + index.csv
python scripts/05_nasa_comparison.py       # FD catalogue vs NASA predictions (default candidates_B1_gcr.csv):
                                           #   many-to-one, undeterminable, null rate from random times
                                           #   -> results/tables/nasa_vs_<name>_{tol*h,groups_tol*h,summary,pairs}.csv
python scripts/10_build_dataset.py         # synthetic training set (V5 injector, 5 month-block CV folds, ~5 min;
                                           #   needs candidates_B1_gcr.csv, candidates_B1_gcr_low.csv (script 02, above)
                                           #   and candidates_B2_gcr_low.csv (script 12 --threshold 6, below);
                                           #   --check, --gold FILE, --scale 0.05)
                                           #   -> data/processed/synthetic_v2/, read with radem_fd.dataset.load
python scripts/11_threshold_calibration.py # thresholds of B0 / B1 / B2 at 0.25, 0.5, 1 false alarm per month
                                           #   (mirror test) + recall on V5 injections (~5 min; needs
                                           #   candidates_B1_gcr.csv) -> results/tables/threshold_calibration_*.csv,
                                           #   report/figures/threshold_calibration.{png,pdf}
python scripts/12_b2_catalogue.py          # B2 on the real series: phase 1 (threshold of config `detection`) + phase 2
                                           #   (Poisson fit of the onset, ~1 min) -> results/tables/candidates_B2_<channel>.csv;
                                           #   --threshold 6 --out results/tables/candidates_B2_gcr_low.csv for the
                                           #   ignore labels of the dataset builder (~2 min)
python scripts/13_b2_variants.py           # SEP-flag and B2 variants at the same false-alarm rate, same
                                           #   injections for all (~15 min) -> results/tables/b2_variants_*.csv
python scripts/14_null_thresholds.py       # thresholds of B0 / B1 / B2 on the null data (real series, known events
                                           #   = catalogues of the other detectors) vs the mirror test (~10 s;
                                           #   --recall: recall on the injections of script 11, ~6 min)
                                           #   -> results/tables/null_{far,thresholds,recall}.csv
python scripts/15_m1_features.py           # M1 window features (NOTES §7.2) at every usable hour of the synthetic
                                           #   windows + null data, check of every feature alone (needs script 10)
                                           #   -> data/processed/synthetic_v2/m1_features_v1/,
                                           #   results/tables/m1_feature_check.csv, results/figures/m1_feature_hist.png
python scripts/16_train_m1.py              # M1 = HistGradientBoosting, group k-fold on the 5 folds: out-of-fold scores
                                           #   at every hour + null hours, AP, permutation importance (--folds 0 quick)
                                           #   -> .../m1_features_v1/m1_v1/, models/m1_v1/, results/tables/m1_*.csv
python scripts/17_m1_hyperparams.py        # M1 hyper-parameter sensitivity: learning curves of the configs of
                                           #   m1.sweep on the same folds (~20 min) -> results/tables/m1_hyperparams*.csv,
                                           #   results/figures/m1_hyperparams.png
python scripts/18_gold_set.py              # gold set = consensus of the quiz answers (after script 07 for every
                                           #   version of gold.versions) -> results/label_quiz/gold/ (gold_events.csv:
                                           #   onset, level certain / probable / uncertain, soft label; agreement.csv)
python scripts/19_gold_comparison.py       # catalogues (column onset) vs gold set: recall per level, precision,
                                           #   onset lag, bootstrap CIs -> results/tables/gold_{comparison,matches}.csv
python scripts/20_m1_catalogue.py          # M1 catalogue on the real series from the cross-fitted scores of script 16:
                                           #   peaks (NMS 48 h), threshold at --far X per month (null hours far from
                                           #   known events) or at the number of candidates of B1 / B2
                                           #   -> results/tables/candidates_M1_<tag>.csv (then script 19)
python scripts/21_summary_table.py         # one table per catalogue: gold set (as script 19), NASA (needs script 05
                                           #   for every catalogue), synthetic recall by depth (B0-B2: script 11;
                                           #   M1: held-out windows of script 16) -> results/tables/summary_comparison.csv
python scripts/26_b2_noise_model.py       # noise model of gcr for the whitened B2 (red-noise kernel of the slow GCR
                                           #   variations, calibration of T) -> results/tables/b2_noise_{acov,model}.csv,
                                           #   results/figures/b2_noise_acov.png; values copied into config detection.b2_noise
python scripts/25_superposed_epoch.py      # superposed epoch analysis of the gcr rate around the NASA predicted
                                           #   arrivals (per impact type; Impact with / without a detected FD), chance
                                           #   band from shifted prediction lists, bootstrap (~1.5 min; --strict-sep)
                                           #   -> results/tables/superposed_epoch_{summary,curves}.csv,
                                           #   report/figures/superposed_epoch.{png,pdf}
python scripts/27_nasa_lag_distribution.py  # good matches + lag histograms per detector (needs script 05 on each
                                           #   catalogue; --names B1_gcr B2_gcr M1_<tag>; gold set added as reference):
                                           #   one lag per group of predictions, all / Impact / Minor+Glancing, misses of
                                           #   the Impact groups, median lag per catalogue with bootstrap interval, chance
                                           #   from shifted prediction lists -> results/figures/nasa_lags/,
                                           #   results/tables/nasa_good_matches_Impact_tol24h.csv, nasa_lags_tol24h_stats.csv
python scripts/28_fd_details.py            # relevant FDs in detail for the tutors (events of config
                                           #   evaluation.fd_details: gold-set onsets with a NASA forecast): SEP channels,
                                           #   gcr vs baseline, onsets of annotators / B1 / B2 / M1, NASA forecasts, depth,
                                           #   main phase, recovery -> results/figures/fd_details/, results/tables/fd_details.csv;
                                           #   --catalogue M1: every M1 FD with a NASA forecast within ±24 h (18 with m1_v4_far1)
                                           #   -> results/figures/fd_details_M1/{in_gold_set,not_in_gold_set}/, results/tables/fd_details_M1.csv
python scripts/29_tutor_package.py         # folder for the tutors (after 21, 27, 28): selected figures, two summary
                                           #   tables (detectors_summary.csv, nasa_impact_matches.csv), README with
                                           #   captions -> results/for_tutors/ (not versioned)

python scripts/30_report_figures.py         # figures of the report at their printed size, from the outputs of scripts
                                           #   01, 18, 21, 25 and the catalogues of config `report` (~10 s; --only NAME)
                                           #   -> report/figures/fig_{overview,detectors,epoch}.{pdf,png}
python scripts/31_other_instruments.py      # spacecraft aligned with JUICE (Solar-MACH tables of results/solar_mach/):
                                           #   expected arrival windows, STEREO-A field + plasma (downloaded the first time,
                                           #   ~200 MB, ~3 min; then ~1 min), signature read by eye from config
                                           #   other_instruments.assessment -> results/solar_mach/aligned_spacecraft_check.csv,
                                           #   results/figures/other_instruments/<date>_STEREO-A.png
cd report && latexmk -pdf main.tex && cd ..  # report PDF (IEEEtran.cls / .bst of the course template are in report/)

# older CSV version (RADEM_data.csv, ch1-ch8 only), kept for now; no longer used by the other scripts
python scripts/01_preprocess.py            # -> data/interim/radem_hourly.pkl

pytest -q
```

*(Further steps — synthetic data, ML models, final evaluation — will be added here.)*

## Team

- Gaia TODO (full name, EPFL email)
- TODO
- TODO

## External libraries / data

numpy, pandas, scipy, matplotlib, scikit-learn, cdflib (PSA `.cdf` files), pyarrow (Parquet files)
(see `requirements.txt` / `environment.yml`, provisional).
RADEM data: ESA PSA. CME predictions: NASA CCMC DONKI.
