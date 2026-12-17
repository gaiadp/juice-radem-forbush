# Data

Data files are **not** committed (size + they are provided by the RADEM team), except `data/gold/` (anonymised
answers and key of the labelling quiz), `data/raw/nasa/` (NASA predictions, input of the NASA comparison) and
`data/raw/edac/EDAC_forward_diff.xls` (EDAC counters, notebooks 03 / 03b). The tutors' previous analysis
(`raw/tutors/`) is private: it is not in the repository and is not distributed. The first RADEM file of the tutors
(`raw/radem/RADEM_data.csv`) is not in the repository either: the PSA files replace it (see Sources). Download and reproduction: main README, "Data". Each user keeps a local copy and either

1. puts the files here with this layout, **or**
2. writes their own paths in `config/local.yaml` (see `config/local.example.yaml`).

```
data/
├── raw/
│   ├── radem/RADEM_data.csv          # first file of the tutors, proton ch1..ch8 (not in the repository, optional)
│   ├── nasa/Juice_impacts_*.csv|xlsx # versioned: NASA (CCMC/DONKI, WSA-ENLIL) predicted CME arrivals at JUICE
│   ├── psa/                          # ESA PSA raw RADEM files (sc + hk CDF), one folder per download script:
│   │                                 #   PSA_<date>_<time>/juice_radem/data_raw/<phase>/{sc,hk}/YYYYMM/*.cdf
│   │                                 #   several PSA_* folders are fine: do not merge them (the loader
│   │                                 #   searches data/raw/psa/ recursively)
│   ├── edac/EDAC_forward_diff.xls    # versioned: JUICE EDAC counters (CSV despite the .xls extension), see Sources
│   ├── tutors/                       # tutors' previous work (Adel): matching table + FD catalogue + html plots (private)
│   ├── stereo_a/                     # STEREO-A field and plasma, downloaded by scripts/31_other_instruments.py
│   ├── solar_orbiter/, psp/          # Solar Orbiter and Parker Solar Probe hourly data (NASA SPDF), same script
│   └── mex/MEX_counts.png            # Mars Express summary plot of Dec 2024 (tutors, 08/12/2026)
├── gold/                             # versioned: label_quiz_v1.3_answers_anonymous.csv + label_quiz_v1.3_key.csv
│                                     #   (scripts/07_fetch_quiz_answers.py --anonymise; read by scripts/18_gold_set.py)
├── interim/                          # produced by scripts/00 and 01: radem_psa_minutes.parquet, radem_psa_hourly.parquet
└── processed/                        # windows, features, synthetic datasets
    └── synthetic_v4/                 # scripts/10_build_dataset.py; read with radem_fd.dataset.load
```

## Sources
- **RADEM raw counts** (`RADEM_data.csv`): shared by the tutors (Nov 2026), proton ch1–ch8 only. Not in the
  repository: replaced by the PSA files (08/12/2026), it is read only by the optional comparison of
  `scripts/00_psa_to_interim.py` (skip it with `--no-compare`). Official archive: ESA PSA
  (https://psa.esa.int, JUICE / RADEM). Quick-look plots: AMDA (http://amda.irap.omp.eu).
- **RADEM raw files with all channels (PSA)**, automatic download (Windows, macOS, Linux, standard library only):
  `python scripts/download_psa.py [--start YYYY-MM-DD --end YYYY-MM-DD] [--dry-run] [--user NAME]` reads the PSA
  HTTP archive (config `psa.download_url`, https://archives.esac.esa.int/psa/ftp/Juice/juice_radem/data_raw/), keeps
  the latest version of each day and saves the files in `data/raw/psa/archive/` with the archive layout; files
  already present are skipped. Default period: config `period` (15/11/2024 → 06/07/2026, ~600 days, ~0.5 GB).
  - **The archive requires a COSMOS account** (HTTP 401 without it; free registration:
    https://www.cosmos.esa.int/web/psa/self-registration). Username from `--user` or `PSA_USER`, password from
    `PSA_PASSWORD` or asked at the prompt; nothing is saved to disk.
  - Manual alternative: search page https://psa.esa.int/psa/#/pages/search → JUICE / RADEM, raw data, products
    `radem_raw_sc_*` (science: PROTONS, ELECTRONS, HEAVY_IONS, DD, CUSTOM, `CONFIGURATION_ID`) and
    `radem_raw_hk_*` (housekeeping: instrument mode and status), same period as above.
  - **Do not filter by target**: most files have target "SOLAR WIND", but the Venus flyby days
    (24/08 → 06/09/2025) are in their own folder.
  - The page generates a download script (bash + wget, max 500 products per script; about 1,150 products for
    the default period, so split it into three searches): leave out the browse products (png previews) to stay
    under the limit. Save the script in `data/raw/psa/` and run it there with `bash <script>.sh`. Size:
    ~0.48 MB/day (`sc`) + ~0.3 MB/day (`hk`).
  - Each script creates its own `PSA_<date>_<time>/` folder: keep them as they are. The few files they
    share (readme, bundle label, collection lists) are identical.
  - After the download, check: every CDF readable, no empty files, no errors in the wget output (if a
    download fails, wget can save an error page under the target name). Expected for the default period
    (15/11/2024 → 06/07/2026): 574 `sc` and 575 `hk` files; there are no files for 29–31/10/2025 (`hk` from
    30/10) and from 23/12/2025 to 13/01/2026.
- **NASA predictions**: lists of predicted CME impacts at JUICE from CCMC DONKI
  (https://kauai.ccmc.gsfc.nasa.gov/DONKI/), shared by the tutors. Versioned in `data/raw/nasa/` as received (format
  quirks below, handled at loading).
- **STEREO-A in-situ data** (spacecraft aligned with JUICE): downloaded
  automatically by `python scripts/31_other_instruments.py` from the STEREO Science Center (public, no account;
  URLs in config `other_instruments.stereo_a`) into `data/raw/stereo_a/` (~200 MB, ~3 min the first time):
  merged IMPACT/PLASTIC level 2, 1 min, one file per year (`STA_L2_MAGPLASMA_1m_<year>_<version>.cdf`, 2024 and
  2025; the 2026 file ends on 30/04/2026), otherwise PLASTIC level 2 hourly protons
  (`STA_L2_PLA_1DMax_1hr_<YYYYMMDD>_<DOY>_V01.txt`) + IMPACT beacon magnetic field (`STA_LB_IMPACT_<YYYYMMDD>_V02.cdf`).
  Browse plots of the same data: https://stereo-ssc.nascom.nasa.gov/beacon/beacon_insitu.shtml (link from the tutors).
- **Solar Orbiter and Parker Solar Probe in-situ data** (same use): downloaded automatically by
  `python scripts/31_other_instruments.py` from NASA SPDF (public, no account; URLs in config
  `other_instruments.coho`) into `data/raw/solar_orbiter/` and `data/raw/psp/` (~170 kB per month): COHOWeb merged
  hourly magnetic field (RTN) and proton moments, one CDF per month
  (`solo_coho1hr_merged_mag_plasma_<YYYYMM>01_v01.cdf`, `psp_coho1hr_merged_mag_plasma_<YYYYMM>01_v01.cdf`), built
  from Solar Orbiter MAG + SWA/PAS and Parker Solar Probe FIELDS + SWEAP level 2. The Parker Solar Probe files of
  June–July 2026 have no values yet (10/12/2026).
- **MAVEN** (Mars, checked and not used): in-situ key parameters
  https://spdf.gsfc.nasa.gov/pub/data/maven/insitu/kp-4sec/cdfs/2024/12/ (~3.7 MB per day); in the window of the
  10/12/2024 prediction MAVEN is inside the Martian bow shock.
- **Mars Express**: `MEX_counts.png`, summary plot of total and background counts in December 2024 sent by the tutors
  (email of 08/12/2026; the instrument is not named). Only a picture: read by eye, not by a script. Put it in
  `data/raw/mex/`.
- **Tutors' previous analysis**: `matching_date_collection_html_links_correctedv3.xlsx`
  (prediction ↔ FD manual match: Yes / Maybe / No / Unevaluated) and
  `possible forbush_noJuno.xlsx` (backward catalogue of candidate FDs with certainty), and Adel's html plots
  (`html_matching_adel/matching_hit_date_*.html`, in the folder of the matching table). **Private material of the
  tutors: not in the repository and not distributed.** Only `scripts/extra/08_tutor_tables.py` and
  `notebooks/02_reproduce_tutor_plots.ipynb` read them (checks); no result depends on them.
- **JUICE EDAC counters**: `EDAC_forward_diff.xls`, sent by Adel (email of 07/12/2026). Despite the extension it is a
  comma-separated text file: columns `time`, `CST10720 - AVG - 1 Non [JUICE]`, `CST10721 - …`, `CST01577 - …`; hourly
  counts obtained by forward differences of the cumulative counters, 19/05/2023 → 21/10/2026, no cleaning (12 gaps:
  the first hour after a gap holds the counts of the whole gap). Versioned in `data/raw/edac/` (config
  `paths.edac_csv`); used only by `notebooks/03_edac_quicklook.ipynb` and `03b_edac_events.ipynb`.
  Reference method: Viet et al., IAC 2024 (`IAC_2024_final_viet.pdf`, sent by Olivier; not in the repository).

## Known format quirks (handled in `src/radem_fd/io.py` unless marked *to do*)
- `Juice_impacts_2024...csv`: `;` separator, dates `dd/mm/yyyy HH:MM`.
- `Juice_impacts_2026...csv`: `,` separator, ISO dates with `Z`.
- `Juice_impacts_2025...xlsx`: Excel, ISO dates with `Z`. The original row of activity
  `2025-08-14T19:15:00-CME-001` has the date `0205-08-17T10:00Z`: `io.load_nasa_predictions` gives it
  the year of the CME launch (2025-08-17 10:00), with a warning.
- Only `Juice_impacts_*.csv` / `.xlsx` are read: other files in the folder (e.g. the `:Zone.Identifier`
  copies left by Windows) are ignored.
- PSA CDF files (read by `io.load_radem_psa` with `cdflib`; `scripts/00_psa_to_interim.py` builds the
  minute table): one file per day and type, 1440 records;
  `TIME_UTC` a few seconds after the minute (round to the minute); fill value 4294967295; version
  `__1_0` or `__1_1` (one per day); phase folders `cruise`, `payload_checkout`,
  `planetary_flybys/venus_flyby`. HEAVY_IONS bin 1 is dead; DD bins 8, 9, 16–19, 25–28 are shadowed.
   Missing days 29–31/10/2025 (`hk` has 29/10) and from 23/12/2025; partial days
  28/10, 01/11 and 22/12/2025. The few minutes of safe mode (Nov–Dec 2025) have no science records:
  they are already gaps.
- `RADEM_data.csv`: header uses the *theoretical* energy ranges (e.g. "ch8:>125 MeV"),
  which are **not** the real ones. Missing minutes are missing rows. Times are UTC.
  On **14/10/2025 00:00 → 19:15 all channels are doubled** with respect to the PSA files: for 2025 use
  the PSA files.

## Interim files (`data/interim/`): column reference

Both files are generated from `data/raw/psa/` and are regenerated identically from the raw files, so
they are never committed:

```bash
python scripts/00_psa_to_interim.py   # -> data/interim/radem_psa_minutes.parquet
python scripts/01_preprocess_psa.py   # -> data/interim/radem_psa_hourly.parquet
```

Period: `config/default.yaml` → `period`, from `warmup_start` (15/11/2024) to `end` (06/07/2026, last day with
`CONFIGURATION_ID` 2 only). Gaps: see the quirks above. Read them with pandas (needs `pyarrow`); `columns=` loads only what you need:

```python
import pandas as pd
m = pd.read_parquet("data/interim/radem_psa_minutes.parquet")
h = pd.read_parquet("data/interim/radem_psa_hourly.parquet", columns=["ch8_rate", "ch8_xrel", "sep_flag"])
```

`scripts/00_psa_to_interim.py` also writes two small tables: `results/tables/psa_channel_levels.csv`
(per channel: median counts per complete day, Poisson noise per day in %, fraction of zero minutes) and
`results/tables/psa_vs_csv_shifts.csv` (agreement of the PSA PROTONS with ch1–ch8 of `RADEM_data.csv`
for several time shifts).

### Common conventions
- **Index:** timezone-aware UTC timestamps (`datetime64[us, UTC]`): start of the minute / of the hour.
- **Counts** are stored as `float64` so that missing values can be `NaN`; the values are integers ≥ 0.
- **Channel names:** the prefix is the PSA variable, i.e. the detector head.

| Prefix | PSA variable | Columns | Detector head | Notes (Config 2) |
|---|---|---|---|---|
| `ch` | PROTONS, bins 1–8 | `ch1`–`ch8` | PIDH (proton & heavy-ion head) | same channels as ch1–ch8 of `RADEM_data.csv`. `ch1` (5.7–8.9 & >70 MeV) is the SEP channel; `ch8` (protons >56 MeV, integral) counts GCR; ch2–ch7 are zero most of the time |
| `e` | ELECTRONS, bins 1–8 | `e1`–`e8` | EDH (electron head) | electrons above thresholds; all bins also count protons >~45–70 MeV, i.e. GCR (`e2`–`e8`: 10,700–14,400 counts/day each) |
| `hi` | HEAVY_IONS, bin 2 | `hi2` | PIDH | ions 30.9–90 and >100 MeV/n; the most SEP-sensitive channel. Bin 1 is dead and not loaded |
| `dd` | DD (directional) sensors | 20 columns: `dd1`–`dd7`, `dd10`–`dd15`, `dd20`–`dd24`, `dd29`–`dd31` | DDH (directional head) | electrons >0.3–0.5 MeV, also protons >~40–50 MeV. Sensors 8, 9, 16–19, 25–28 (shadowed by the spacecraft) are not loaded |
| `cu` | CUSTOM, bins 1–12 | `cu1`–`cu12` | EDH + PIDH | combinations of other bins: never add them to the channels they contain. `cu7` and `cu10` are almost always 0 |
| `gcr` | combined GCR channel (hourly table only) | `gcr` | PIDH + EDH | minute sum of `ch8` + `e3`–`e7` (config `psa.gcr_combined`; e2 dropped 21/11); ~3,060 counts/h. Not exactly Poisson: var/mean of the sum 1.28 |

⚠️ **Stuck counters:** `e8`, `cu5` (from 02/11/2025 01:32) and `cu4` (from 02/12/2025 19:03) count ~10⁷
per minute until the end of the data. The minute table keeps the raw values; in the hourly table these
channels are NaN from those hours on (config `psa.channel_masks`).
`e2` steps up by about +30% from 10/11/2025 ~15 UTC to the end of the data; it is not masked, but it is
no longer part of `gcr`.

### `radem_psa_minutes.parquet` — one row per science record
551,249 rows × 62 columns (01/12/2024 00:00 → 22/12/2025 15:33). Index `time`: minute of the record
(PSA `TIME_UTC`, a few seconds after the minute, floored to the minute).
- Only minutes with a record are present: **missing minutes are missing rows**, not NaN
  (`preprocessing.to_minute_grid` builds the regular grid).
- The counts are the raw counts of the 60 s record, unchanged. When two records fall in the same minute
  (clock jitter, 1 case), the first one is kept.

| Column(s) | Type | Meaning |
|---|---|---|
| `ch1` … `cu12` (50) | float | counts in the 60 s record (channel table above); NaN = PSA fill value (none in this period) |
| `config_id` | float | `CONFIGURATION_ID` of the record (2 everywhere in this period) |
| `integration_s` | float | integration time in seconds (60 everywhere) |
| `phase` | category | mission-phase folder of the file: `cruise`, `payload_checkout` (31/03 → 06/04/2025), `venus_flyby` (24/08 → 06/09/2025) |
| `radem_mode` | float | housekeeping: 15 = normal, 10 = calibration, 5 = safe |
| `pidh_on`, `edh_on`, `ddh_on` | float | detector head ON (1) or OFF (0) |
| `pidh_asic_status`, `edh_asic_status`, `ddh_asic_status` | float | ASIC scrubbing-error flag of each head (bit 0; 0 = no error) |
| `sw_errors` | float | bit field: bits 0/1 SRAM/MRAM correctable error, bits 2/3 SRAM/MRAM uncorrectable error, bits 4/5 EDH/PIDH access error. Bit 0 is set on normal days: not a quality flag |
| `param_errors` | float | bit field of parameters out of limits: temperatures (bits 0–3), bias (bits 4–6, 14), supply voltages (bits 7–13, 15, 29, 30) |

The housekeeping columns (`radem_mode` … `param_errors`) are NaN where no housekeeping record exists for
that minute (38 minutes).

### `radem_psa_hourly.parquet` — regular hourly grid
9,280 rows × 267 columns (01/12/2024 00:00 → 22/12/2025 15:00). Index (unnamed): start of the hour.
**Every hour of the period is present**; hours without enough data are NaN.

How it is built (`scripts/01_preprocess_psa.py`):
1. **Quality mask**, per detector head: minutes with `radem_mode` ≠ 15, with the head of the group OFF or
   with `integration_s` ≠ 60 are removed for that group. In this period it removes nothing (the safe-mode
   minutes have no science record).
2. **Regular minute grid.** For each group, a minute is valid when all channels of the group are present.
3. **Combined channel `gcr`:** minute sum of `psa.gcr_combined`, valid only when all its channels are
   present and none is masked; it is its own group (`n_valid_gcr`).
4. **Hourly sums** of the counts of the valid minutes: `<c>_counts` is exactly the sum of the minute
   counts, nothing else is changed.
5. An hour is kept only if ≥ 80% of its minutes are valid (`preprocessing.min_coverage`: ≥ 48 of 60),
   otherwise its counts and rates are NaN. The coverage is computed on the minutes of the grid, so the
   last, partial hour (22/12/2025 15:00, 34 minutes) is kept.
6. **Per-channel masks** (config `psa.channel_masks`): the hourly values of a masked channel are NaN in
   every hour touched by the mask; the other channels of its group and `n_valid_<group>` are not changed.
   `scripts/00_psa_to_interim.py` checks the candidate channels for absurd minute counts and writes
   `results/tables/psa_anomalies.csv`, saying whether the masks cover them.
7. Derived columns are added next to the counts: SEP context flag, baseline, x_rel, z, then the two
   SEP flags that need them (`sep_gcr` from `gcr_z`, `sep_tail` from `hi2_xrel`).

| Column(s) | Type | Meaning |
|---|---|---|
| `<c>_counts` (51: 50 channels + `gcr`) | float | sum of the counts of the valid minutes of the hour |
| `<c>_rate` (51) | float | counts per minute = `<c>_counts / n_valid_<group>`. Use the rate, not the counts, to compare hours: an hour with 57 valid minutes has fewer counts |
| `<c>_rate_err` (51) | float | Poisson error of the rate = √counts / n_valid |
| `n_valid_ch`, `n_valid_e`, `n_valid_hi`, `n_valid_dd`, `n_valid_cu`, `n_valid_gcr` | int | valid minutes in the hour for that group (0–60) |
| `config_id` | float | highest `config_id` in the hour (NaN = no data) |
| `phase` | category | mission phase of the first record of the hour |
| `in_scope` | bool | True from 01/01/2025 (main scope); December 2024 is only the warm-up of the baseline |
| `sep_flag` | bool | **SEP context**: the hourly rate of `ch1` or `ch2` is more than 5 robust σ (1.4826 × MAD) above its rolling 14-day median (9.9% of the 2025 hours). These hours are excluded from the baseline. ⚠️ It also covers whole FD days after strong SEPs: do not use it to remove hours in the detectors or to declare predictions undeterminable |
| `sep_gcr` | bool | **SEP contamination** of the combined channel: `gcr_z` above 3 × its robust std on quiet hours, counted only within ±6 h of `sep_flag` or `sep_tail` (without an SEP, `gcr` above its baseline is baseline lag or an instrumental step), then extended by ±3 h (config `psa.sep`; 2.6% of the 2025 hours). The detectors remove these hours |
| `sep_tail` | bool | **SEP tail**: 6 h centred mean of `hi2_xrel` above +50% (4.3% of the 2025 hours). Hours kept, but an FD onset found there is uncertain (an SEP tail can compensate the start of an FD) |
| `<c>_baseline` (34) | float | causal baseline in counts per minute: median of `<c>_rate` over the **previous** 14 days, SEP hours excluded, never across a `config_id` change, at least 168 valid hours (50% of the window); values ≤ 0 → NaN |
| `<c>_xrel` (34) | float | relative deviation `rate / baseline − 1` (−0.10 = 10% below the baseline) |
| `<c>_z` (34) | float | Poisson z-score `(counts − baseline · n_valid) / √(baseline · n_valid)` |

`_baseline`, `_xrel` and `_z` exist only for the 33 candidate GCR channels (`config/default.yaml` →
`psa.gcr_candidates`: `ch8`, `hi2`, `e1`–`e8`, the 20 DD sensors, `cu4`, `cu5`) and for `gcr`. They are
NaN until 08/12/2024 01:00 (the baseline needs 168 valid hours), in the gaps and, for masked channels,
from the start of the mask (their rate is NaN).

**`z` is not N(0, 1) on real data.** Its robust std on quiet hours of 2025 is ~1.14 for ch8 and ~1.9 for
`gcr`: on top of the Poisson noise, x_rel contains slow GCR variations relative to the causal baseline,
 and the electron bins of `gcr` share some counts. Calibrate thresholds on quiet data.

### Coarser resolutions (6 h, 12 h, 1 day)
They are not stored: `preprocessing.aggregate` derives them **exactly** from the hourly table, by
summing counts, valid minutes and expected counts (`E = Σ baseline · n_valid`), so `rate`, `rate_err`,
`xrel` and `z` keep the definitions above. A bin is kept only if ≥ 80% of its minutes are valid.

```python
from radem_fd import preprocessing as pp
d = pp.aggregate(h, "1D", ["ch8", "gcr"])   # columns: ch8_counts, ch8_n_valid, ch8_rate, ch8_rate_err,
                                            # ch8_expected, ch8_xrel, ch8_z, ..., n_hours, sep_frac,
                                            # sep_gcr_frac, sep_tail_frac, in_scope
```
