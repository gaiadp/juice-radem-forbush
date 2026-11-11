# Data (not versioned)

Data files are **not** committed (size + they are provided by the RADEM team).
Each team member keeps a local copy and either

1. puts the files here with this layout, **or**
2. writes their own paths in `config/local.yaml` (see `config/local.example.yaml`).

```
data/
├── raw/
│   ├── radem/RADEM_data.csv          # minute raw counts, proton ch1..ch8 (from tutors / ESA PSA)
│   ├── nasa/Juice_impacts_*.csv|xlsx # NASA (CCMC/DONKI, WSA-ENLIL) predicted CME arrivals at JUICE
│   └── tutors/                       # tutors' previous work (Adel): matching table + FD catalogue
├── interim/                          # cleaned / resampled series (.pkl), produced by scripts/
└── processed/                        # windows, features, synthetic datasets
```

## Sources
- **RADEM raw counts**: shared by the tutors (Nov 2026). Official archive: ESA PSA
  (https://psa.esa.int, JUICE / RADEM). Quick-look plots: AMDA (http://amda.irap.omp.eu).
- **NASA predictions**: lists of predicted CME impacts at JUICE from CCMC DONKI
  (https://kauai.ccmc.gsfc.nasa.gov/DONKI/), shared by the tutors.
- **Tutors' previous analysis**: `matching_date_collection_html_links_correctedv3.xlsx`
  (prediction ↔ FD manual match: Yes / Maybe / No / Unevaluated) and
  `possible forbush_noJuno.xlsx` (backward catalogue of candidate FDs with certainty).

## Known format quirks (handled in `src/radem_fd/io.py`)
- `Juice_impacts_2024...csv`: `;` separator, dates `dd/mm/yyyy HH:MM`.
- `Juice_impacts_2026...csv`: `,` separator, ISO dates with `Z`.
- `Juice_impacts_2025...xlsx`: Excel, ISO dates with `Z`.
- `RADEM_data.csv`: header uses the *theoretical* energy ranges (e.g. "ch8:>125 MeV"),
  which are **not** the real ones (see NOTES.md §2.3). Missing minutes are missing rows.
