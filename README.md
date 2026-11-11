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
│   ├── detection.py          # non-ML baselines (threshold, template matching)
│   ├── features.py           # sliding windows + hand-crafted features
│   ├── models.py             # ML models (GBM, 1D-CNN)
│   ├── evaluation.py         # event matching, metrics, NASA comparison
│   └── plotting.py
├── scripts/                  # pipeline steps, run in order (01_, 02_, ...)
├── notebooks/                # exploration (NN_topic_initials.ipynb)
├── results/{figures,tables}/ # generated outputs
├── models/                   # trained models (not versioned)
├── report/                   # LaTeX report (4 pages)
└── tests/
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install          # strip notebook outputs at commit time
cp config/local.example.yaml config/local.yaml   # then edit the paths
```

## Data

See [`data/README.md`](data/README.md). Data are not in the repository: put them in `data/raw/`
or set your own paths in `config/local.yaml`.

## Reproduce

```bash
python scripts/01_preprocess.py            # -> data/interim/radem_hourly.pkl
python scripts/02_baseline_detection.py    # -> results/tables/candidates_B1.csv, nasa_vs_B1_*.csv
pytest -q
```

*(Further steps — synthetic data, ML models, final evaluation — will be added here.)*

## Team

- Gaia TODO (full name, EPFL email)
- TODO
- TODO

## External libraries / data

numpy, pandas, scipy, matplotlib, scikit-learn (see `requirements.txt`).
RADEM data: ESA PSA. CME predictions: NASA CCMC DONKI.
