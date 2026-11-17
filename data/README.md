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
│   ├── psa/                          # ESA PSA raw RADEM files (sc + hk CDF), one folder per download script:
│   │                                 #   PSA_<date>_<time>/juice_radem/data_raw/<phase>/{sc,hk}/YYYYMM/*.cdf
│   │                                 #   several PSA_* folders are fine: do not merge them (the loader
│   │                                 #   searches data/raw/psa/ recursively)
│   └── tutors/                       # tutors' previous work (Adel): matching table + FD catalogue
├── interim/                          # produced by scripts/: radem_psa_minutes.parquet, radem_psa_hourly.parquet
│                                     #   (PSA pipeline), radem_hourly.pkl (older CSV version)
└── processed/                        # windows, features, synthetic datasets
```

## Sources
- **RADEM raw counts**: shared by the tutors (Nov 2026). Official archive: ESA PSA
  (https://psa.esa.int, JUICE / RADEM). Quick-look plots: AMDA (http://amda.irap.omp.eu).
- **RADEM raw files with all channels (PSA)**: search page https://psa.esa.int/psa/#/pages/search →
  JUICE / RADEM, raw data, products `radem_raw_sc_*` (science: PROTONS, ELECTRONS, HEAVY_IONS, DD, CUSTOM,
  `CONFIGURATION_ID`) and `radem_raw_hk_*` (housekeeping: instrument mode and status), period
  **01/12/2024 → 31/12/2025**.
  - **Do not filter by target**: most files have target "SOLAR WIND", but the Venus flyby days
    (24/08 → 06/09/2025) are in their own folder.
  - The page generates a download script (bash + wget, max 500 products per script): leave out the
    browse products (png previews) to stay under the limit. Save the script in `data/raw/psa/` and run it
    there with `bash <script>.sh`. Size: ~0.48 MB/day (`sc`) + ~0.3 MB/day (`hk`).
  - Each script creates its own `PSA_<date>_<time>/` folder: keep them as they are. The few files they
    share (readme, bundle label, collection lists) are identical.
  - After the download, check: every CDF readable, no empty files, no errors in the wget output (if a
    download fails, wget can save an error page under the target name). Expected for this period: 384 `sc`
    and 385 `hk` files; the data stop on 22/12/2025.
- **NASA predictions**: lists of predicted CME impacts at JUICE from CCMC DONKI
  (https://kauai.ccmc.gsfc.nasa.gov/DONKI/), shared by the tutors.
- **Tutors' previous analysis**: `matching_date_collection_html_links_correctedv3.xlsx`
  (prediction ↔ FD manual match: Yes / Maybe / No / Unevaluated) and
  `possible forbush_noJuno.xlsx` (backward catalogue of candidate FDs with certainty).

## Known format quirks (handled in `src/radem_fd/io.py` unless marked *to do*)
- `Juice_impacts_2024...csv`: `;` separator, dates `dd/mm/yyyy HH:MM`.
- `Juice_impacts_2026...csv`: `,` separator, ISO dates with `Z`.
- `Juice_impacts_2025...xlsx`: Excel, ISO dates with `Z`. *To do:* the row of activity
  `2025-08-14T19:15:00-CME-001` has the date `0205-08-17T10:00Z` → `2025-08-17T10:00Z` (today it is
  silently dropped).
- Files copied from Windows come with `*:Zone.Identifier` side files: delete them
  (`find data -name '*:Zone.Identifier' -delete`). *To do:* the NASA loader currently reads them as data.
- PSA CDF files (read by `io.load_radem_psa` with `cdflib`; `scripts/00_psa_to_interim.py` builds the
  minute table): one file per day and type, 1440 records;
  `TIME_UTC` a few seconds after the minute (round to the minute); fill value 4294967295; version
  `__1_0` or `__1_1` (one per day); phase folders `cruise`, `payload_checkout`,
  `planetary_flybys/venus_flyby`. HEAVY_IONS bin 1 is dead; DD bins 8, 9, 16–19, 25–28 are shadowed
  (see NOTES.md §2.3). Missing days 29–31/10/2025 (`hk` has 29/10) and from 23/12/2025; partial days
  28/10, 01/11 and 22/12/2025. The few minutes of safe mode (Nov–Dec 2025) have no science records:
  they are already gaps (see NOTES.md §3).
- `RADEM_data.csv`: header uses the *theoretical* energy ranges (e.g. "ch8:>125 MeV"),
  which are **not** the real ones (see NOTES.md §2.3). Missing minutes are missing rows. Times are UTC.
  On **14/10/2025 00:00 → 19:15 all channels are doubled** with respect to the PSA files: for 2025 use
  the PSA files.
