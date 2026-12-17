# Solar-MACH check: is JUICE aligned with another spacecraft?

## Why

Sometimes a NASA prediction and the RADEM data disagree:

- NASA predicts a CME impact at JUICE, but RADEM shows no Forbush decrease (FD).
- RADEM shows an FD, but NASA has no prediction at that time.

With RADEM alone we cannot tell what happened in these cases. If another spacecraft was on the same
radial line from the Sun as JUICE, its in-situ data can show whether the CME really passed there.
Beyond a few solar radii, CMEs propagate approximately radially away from the Sun. This is also the
assumption of the cone model used in NASA's WSA-ENLIL+Cone simulations. Two spacecraft on the same
radial line are therefore likely to meet the same part of the CME, and the one closer to the Sun meets it
first. CMEs can however be deflected by several tens of degrees. An alignment therefore indicates where
to look; it does not guarantee that the same CME was seen.

## How the alignment is computed

- **Positions:** heliocentric positions of JUICE and of the other spacecraft come from JPL Horizons,
  the same source Solar-MACH uses.
- **Coordinates:** they are converted to Stonyhurst heliographic coordinates.
  - Longitude is measured in the plane of the solar equator, with Earth always at 0°.
  - Latitude is measured from the solar equator.
  Since 17/12 the two tables are written by `python scripts/37_solar_mach_tables.py` (code in
  `src/radem_fd/solar_mach.py`, config `other_instruments.solar_mach`; needs internet): Horizons vectors in the
  IAU_SUN "body equator and node of date" frame, where the longitude difference of two bodies is their Stonyhurst
  longitude difference.
- **Check:** the values were compared with the Solar-MACH tables on 10/12/2024 and 17/05/2025 and are
  identical to 0.1°; the script reproduces the tables of 10/12 (same rows with the same catalogues) within 0.1° and
  0.01 AU.
- **Separation:** Δlon = longitude of the spacecraft − longitude of JUICE, taken between −180° and +180°.
  - Positive means the spacecraft is west of JUICE, i.e. further along the direction of solar rotation;
    negative means east.
  - Only the size |Δlon| is used for the alignment.
- **Classes:**
  - Aligned: |Δlon| ≤ 10°.
  - Weak alignment: 10° < |Δlon| ≤ 30°. The spacecraft may meet the same CME, but probably another part
    of it (e.g. its flank).
  - Spacecraft beyond 30° are not listed.
- **Latitude:** Δlat = latitude of the spacecraft − latitude of JUICE. It is only shown when |Δlat| > 5°,
  because a large Δlat can weaken an otherwise good longitude alignment.
- **Spacecraft checked:** only spacecraft available in Solar-MACH that were operating in the inner
  heliosphere in 2024–2026:
  - Earth/L1 (in Solar-MACH also as ACE, Wind, SOHO, L1)
  - STEREO-A, Solar Orbiter, Parker Solar Probe, BepiColombo
  - Mars (in Solar-MACH also as MAVEN, Mars Express, MSL)
  - Europa Clipper, Psyche
  - Juno (at Jupiter, about 5 AU) is in Solar-MACH but not checked.
- **Data:** which data of these spacecraft are usable is left to the tutors.

## Detectors and terms used below

| Term | Meaning |
|---|---|
| B1 | Threshold detector on the combined GCR channel. |
| B2 | Matched-filter detector. |
| M1 | Gradient-boosting detector, the final catalogue (`M1_m1_v4_n18_as_B2_gcr`, 18 FDs); until 17/12 `m1_v4_far1` (27 FDs). |
| FD onset | Start time of the decrease, as given by the detector. |
| NASA prediction | DONKI (WSA-ENLIL+Cone) predicted arrival time at JUICE, with its type: Impact, Minor Impact or Glancing Blow. |
| Gold set | Events labelled by the tutors in the blind quiz: certain / probable / uncertain. |

All times are UTC.

---

## File 1: `impact_predictions_without_fd.csv`

**Content.** One row per NASA **Impact** prediction for which none of the three detectors (B1, B2, M1)
finds an FD onset within ±24 h. There are 26 rows, out of 44 groups with an Impact prediction (25 with
`m1_v4_far1`: the group of 27/03/2026 was confirmed only by that M1 catalogue, with an onset on 29/03 00:00).

**How rows are built.**

- Predictions closer than 48 h to each other usually refer to the same event (several CME ids with
  almost the same arrival). They are merged into one row, as in our main NASA comparison.
- Predictions in periods without usable RADEM data are excluded (status `undeterminable` for any detector).
- The time of a row is the median of its predictions (for an even number, the earlier of the two middle ones).
- Rows are sorted by date.

**Columns**

| Column | Unit | Meaning | Example |
|---|---|---|---|
| `predicted_arrival_utc` | date, time (UTC) | Predicted arrival of the CME at JUICE. If several predictions were merged, this is their median time. All positions in the row are computed at this time. | `2024-12-10 00:00` |
| `fd_at_juice_within_72h` | hours | FDs that our detectors find within 72 h of the predicted arrival (see below). | `B1 -52 h; M1 -69 h` |
| `juice_distance_au` | AU | Distance of JUICE from the Sun at that time. Compare it with the spacecraft distances to see which one the CME reaches first (the closer to the Sun). | `0.68` |
| `aligned_0_10deg` | degrees, AU | Spacecraft with \|Δlon\| ≤ 10° (see below). `-` = none. | `Mars (+0.2°, 1.59 AU); BepiColombo (+0.8°, 0.31 AU)` |
| `weak_10_30deg` | degrees, AU | Same format as `aligned_0_10deg`, for spacecraft with 10° < \|Δlon\| ≤ 30°. `-` = none. | `STEREO-A (-17.2°, 0.97 AU)` |
| `solar_mach_link` | link | Opens Solar-MACH at the same date and time, in Stonyhurst coordinates, with JUICE and all the spacecraft checked here. The table under the plot gives the same longitudes as this file. | |
| `nasa_cme_ids` | text | DONKI activity ids of the CMEs behind the prediction. They start with the CME launch time. To look one up on DONKI, search for the id. | `2024-12-07T04:12:00-CME-001` |

**`fd_at_juice_within_72h` in detail.**

- `none`: no FD within 72 h of the predicted arrival. Either the CME missed JUICE, or it hit JUICE without
  producing a measurable FD.
- Otherwise, the column lists each FD as detector + time from the predicted arrival:
  - The number is the FD onset minus the predicted arrival.
  - Positive means the FD comes after the prediction (e.g. `B1 +49 h` = 49 h after); negative means it
    comes before.
- These FDs are 40–70 h away from the prediction. Such rows more likely mean that the CME arrived with a
  large timing error than that it missed JUICE.

**`aligned_0_10deg` and `weak_10_30deg` in detail.**

- Each entry has the form `name (Δlon, distance from the Sun)`.
- Δlat is added when it exceeds 5°.
- Entries are ordered from the best to the worst aligned.

---

## File 2: `fd_without_nasa_prediction.csv`

**Content.** FDs seen at JUICE with no NASA prediction of any type within ±24 h of their onset.

**How rows are selected.**

- Only reliable FDs are kept: found by at least 2 of the 3 detectors, or labelled certain or probable by
  the tutors in the gold set.
- FDs found by a single detector within 48 h of each other are merged into one event.
- An event is kept if its median onset has no prediction within ±24 h.
- There are 3 rows. All 3 have a NASA prediction 25–40 h away, outside the ±24 h tolerance.
- Updated 17/12 with the final M1 catalogue: the final M1 has no onset on 06/02/2025, so the FD of 05/02/2025 is
  found by B2 only (05/02 07:30, back to the onset of 06/12; gold label probable, Psyche +1.9°).
- Updated 10/12 with the catalogues and the gold set of 10/12 (positions recomputed from JPL Horizons, same method):
  the FD of 29/12/2024 15:00 (B1 + M1 in the table of 06/12) is gone: today M1 has an onset there but the nearest B1
  onset is 31/12 06:00, 2 h from a Glancing Blow prediction (31/12 04:00), so the merged event has a prediction within
  ±24 h. 05/02/2025: B2 05/02 07:30 + M1 06/02 06:00 → median onset 18:45 (was 07:30), gold label probable (was
  certain), Psyche +1.2° (was +1.9°).

**Columns**

| Column | Unit | Meaning | Example |
|---|---|---|---|
| `fd_onset_utc` | date, time (UTC) | FD onset; median over the detectors that find it. All positions in the row are computed at this time. | `2026-07-03 03:00` |
| `detectors` | text | Detectors that find this FD. | `B1, B2, M1` |
| `gold_set_label` | text | Tutors' label for this FD in the gold set: `certain` or `probable`. `-` = the FD is not in the gold set. | `probable` |
| `nearest_nasa_prediction_utc` | date, time (UTC) | The NASA prediction, of any type, closest in time to the FD. | `2026-07-01 18:00` |
| `nearest_nasa_type` | text | Type of that prediction: Impact, Minor Impact or Glancing Blow. | `Glancing Blow` |
| `fd_minus_prediction_h` | hours | FD onset minus that prediction. Positive means the FD comes after it, negative before. Always beyond ±24 h here. | `33` |
| `juice_distance_au` | AU | As in file 1, at the FD onset. | `1.46` |
| `aligned_0_10deg` | degrees, AU | As in file 1, at the FD onset. | `Parker Solar Probe (+4.9°, 0.64 AU)` |
| `weak_10_30deg` | degrees, AU | As in file 1, at the FD onset. | `Earth/L1 (-28.0°, 1.02 AU)` |
| `solar_mach_link` | link | As in file 1, at the FD onset. | |
| `nasa_cme_id` | text | DONKI activity id of the CME of the nearest prediction. | `2026-06-26T21:12:00-CME-001` |

---

## File 3: `aligned_spacecraft_check.csv` (data of the aligned spacecraft, 10/12/2026)

**Content.** What the aligned spacecraft saw. Made by `python scripts/31_other_instruments.py` (config
`other_instruments`, code in `src/radem_fd/insitu.py`), not by hand, except the columns `signature` and `note`
(read by eye from the figures, written in the config).

**Rows.** From files 1 and 2: every spacecraft within 10° of JUICE, plus STEREO-A, Solar Orbiter and Parker Solar
Probe within 30° (the spacecraft with data). 16 rows. Data used:

- STEREO-A (6 rows): magnetic field (IMPACT/MAG) and proton speed, density and temperature (PLASTIC) from the STEREO
  Science Center, as hourly means (an hour needs half of its samples). Level 2 merged data at 1 min where they exist
  (2024–2025); for 2026 the level 2 merged file ends on 30/04, so PLASTIC level 2 hourly + the beacon field
  (near-real-time stream, link from the tutors). Figures: `results/figures/other_instruments/<YYYYMMDD>_STEREO-A.png`.
- Solar Orbiter (2 rows) and Parker Solar Probe (6 rows): hourly magnetic field (RTN) and proton speed, density and
  temperature from NASA SPDF COHOWeb (built from Solar Orbiter MAG + SWA/PAS and Parker Solar Probe FIELDS + SWEAP
  level 2), one file per month. The Parker Solar Probe files of June–July 2026 have values only outside the expected
  window of 03/07/2026 (figure drawn, row not checked). Figures: `results/figures/other_instruments/<YYYYMMDD>_<spacecraft>.png`.
- Mars (1 row): the Mars Express summary plot sent by the tutors (counts only, no field or plasma moments). MAVEN,
  at the same longitude, was checked and cannot be used here: in the expected window (11–14/12/2024) its orbit stays
  inside the Martian bow shock, so it does not measure the upstream solar wind.
- BepiColombo (1 row): requested, the tutors will send the data.
- Psyche (1 row): no data.

**Expected arrival window at the spacecraft** (approximation, to know where to look):

- NASA prediction rows (file 1): every CME of the row keeps its mean speed from the Sun to JUICE (launch time from the
  DONKI id, predicted arrival at JUICE of that CME from our NASA table). The transit time then scales with the
  distance from the Sun: `t_spacecraft = launch + (t_JUICE − launch) × r_spacecraft / r_JUICE`. Window = earliest to
  latest estimate of the row, ± 24 h. The 24 h cover the NASA arrival errors at JUICE (SD 15–20 h) and the change of
  speed of a CME on the way (a fast CME slows down, a slow one speeds up).
- FD rows (file 2): there is no launch time behind the FD. The window is the radial transit between JUICE and the
  spacecraft at 300–800 km/s (slow solar wind to fast CME), starting at the FD onset at JUICE.

**What counts as a CME signature** (looked for by eye in the window):

- a shock: sudden jump of speed, field strength and density;
- the CME material behind it: strong and smooth field (slow rotation of the components) and/or a proton temperature
  lower than usual for that speed.

A compression followed by fast, hot wind is more likely a stream interaction (fast wind reaching slow wind) than a CME.

**Columns**

| Column | Unit | Meaning |
|---|---|---|
| `reference` | text | `NASA Impact prediction without FD` (file 1) or `FD without NASA prediction` (file 2). |
| `reference_time_utc` | date, time (UTC) | Predicted arrival at JUICE (file 1) or FD onset (file 2), as in those files. |
| `juice_distance_au` | AU | Distance of JUICE from the Sun. |
| `spacecraft`, `alignment` | text | Spacecraft and its class: `aligned` (\|Δlon\| ≤ 10°) or `weak` (10–30°). |
| `dlon_deg`, `dlat_deg`, `distance_au` | °, °, AU | As in files 1 and 2 (Δlat only when > 5°). |
| `speed_kms` | km/s | Mean speeds from the Sun to JUICE of the CMEs of the row (range); for FD rows, the assumed range 300–800. |
| `window_start_utc`, `window_end_utc` | date, time (UTC) | Expected arrival window at the spacecraft (see above). |
| `data_used` | text | Data set used, or `none`. |
| `max_B_nT`, `quiet_B_nT` | nT | STEREO-A only: highest hourly field strength in the window; median of the 3 days before it. |
| `max_V_kms`, `quiet_V_kms` | km/s | STEREO-A only: same for the proton speed. |
| `signature` | text | `yes` / `no` / `unclear` (CME signature in the window, by eye), `not checked` (no data). |
| `note` | text | What the figure shows, in one line. |

**Results** (by eye, figures in `results/figures/other_instruments/`):

| Date | Spacecraft | Signature | In short |
|---|---|---|---|
| 10/12/2024 | STEREO-A (+8.0°) | unclear | small compression (field 9 → 13 nT, speed 400 → 445 km/s), then faster and hotter wind: CME flank or stream interaction |
| 10/12/2024 | Mars (+0.2°) | unclear | counts only; nothing distinctive in the window; background ×10 on 18–20/12 together with an SEP at JUICE, 4–7 days later |
| 04/01/2025 | STEREO-A (−17.2°) | yes | shock on 03/01 21 h, then 1.5 days of cold, slowing plasma: a CME passed STEREO-A; at JUICE the FD comes 40–49 h after the prediction, ~2 days after STEREO-A although JUICE is closer to the Sun (0.64 vs 0.97 AU): possibly another of the 3 CMEs of the row |
| 24/05/2026 | STEREO-A (+10.0°) | no | tail of a fast stream, no shock, no field increase |
| 06/06/2026 | STEREO-A (+18.5°) | no | hot, moderately fast wind; a compression 1.4 days after the window looks like a stream interaction |
| 27/03/2026 | STEREO-A (−28.4°) | no | slow dense wind, then on 26/03 ~21 h a compression (field 29 nT, density 30 cm⁻³, speed 550 → 730 km/s) followed by days of hot fast wind: front of a fast stream, no cold ejecta (row added 17/12) |
| 10/12/2024 | Solar Orbiter (−27.2°) | no | trailing edge of a fast stream (speed 520 → 340 km/s, cold, weak smooth field) |
| 31/03/2025 | Solar Orbiter (−8.0°) | no | fast hot stream (650–770 km/s) through the window; field missing 29/03 17 h – 31/03 23 h |
| 31/03/2025 | Parker Solar Probe (+14.3°) | unclear | data gap over most of the window; fast hot wind before and after it |
| 19/04/2025 | Parker Solar Probe (+16.6°) | no | moderately fast, hot wind, no shock or cold ejecta |
| 24/04/2025 | Parker Solar Probe (+15.4°) | unclear | short shock-like jump on 24/04 06–08 h (speed 330 → 480 km/s, field 15 → 44 nT): CME flank or stream interaction |
| 17/05/2025 | Parker Solar Probe (+8.3°) | unclear | compression on 16/05 11–14 h (speed 375 → 455 km/s, density ×3.5, field ×2), then a data gap |
| 13/06/2025 | Parker Solar Probe (+17.4°) | unclear | near perihelion (0.27 AU): several compressions with data gaps |

The Solar Orbiter and Parker Solar Probe rows (10/12) and the STEREO-A row of 27/03/2026 (17/12) are a first
reading, to be checked by the team.

**Limits.** One spacecraft and one direction per row; the spacecraft are 5–28° from JUICE, so they can see another
part of the CME (or miss it while JUICE is hit, and vice versa). Solar Orbiter and Parker Solar Probe are often much
closer to the Sun than JUICE (0.27–0.70 AU), where the field and density are larger and change with distance. The windows assume a constant mean speed. The signature is
a reading by eye, not a detector.
