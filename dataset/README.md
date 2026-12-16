# Paired observation and study splits

## One decision in GH1

| Upper right camera | Lower front camera |
|:---:|:---:|
| ![Upper view of the canopy](example/upper.png) | ![Lower view of fruit bunches](example/lower.png) |

The images come from the same acquisition batch at **09:09:39 on 25 June 2024** in GH1, Laixi, China (UTC+8). Both were resized to 392 × 224 pixels and the timestamp and camera name were covered using the training masks. The reference stage is **4 · Berry enlargement** in the [nine-stage coding scheme](../configs/stages.json).

[observation.json](example/observation.json) contains the sample ID, decision time, end of the last completed hour, image positions, reference label and 340 environmental fields. The latest complete hour ended at 09:00. Its mean air temperature was 32.67 °C, relative humidity was 45.19%, CO₂ concentration was 445.78 ppm, illuminance was 25,564 lx and soil temperature was 21.18 °C. Longer histories end at the same cutoff.

The record belongs to the R0 training set. Load its fields in [schema order](../configs/environment.json), interpreting JSON `null` as missing. The [R0 scaler](../configs/r0_scaler.json) was fitted on the 9,609 normal training records in R0. Use `fit_scaler()` on the training portion of each new split.

## Seven evaluation protocols

Each [split directory](splits/) contains one sample ID per line in each role file. Join the IDs to the `sample_id` field of the study data. Each protocol assigns all 16,126 pairs exactly once. The protocols reuse the same cohort, so their test sets can overlap.

| Protocol | Train | Validation | Test | Purged | Other target stages |
|---|---:|---:|---:|---:|---:|
| [R0](splits/R0/) | 9,609 | 2,493 | 2,136 | 1,888 | 0 |
| [R1](splits/R1/) | 9,586 | 2,221 | 2,404 | 1,915 | 0 |
| [R2](splits/R2/) | 10,017 | 2,329 | 2,089 | 1,691 | 0 |
| [GH1 → GH2](splits/LOGO_GH1_to_GH2/) | 5,179 | 1,682 | 8,011 | 1,254 | 0 |
| [GH2 → GH1](splits/LOGO_GH2_to_GH1/) | 5,206 | 1,628 | 8,115 | 1,177 | 0 |
| [2024 → 2025](splits/LOYO_2024_to_2025/) | 4,658 | 1,395 | 5,218 | 2,411 | 2,444 |
| [2025 → 2024](splits/LOYO_2025_to_2024/) | 3,359 | 991 | 7,050 | 3,312 | 1,414 |

- **R0, R1 and R2** are internal splits by calendar date. Records from both shelters on a given date stay together within a split.
- **Cross-shelter and cross-year** names give the source first and the target second. Use `train.txt` for fitting, `val.txt` for model selection, and `test.txt` for scoring. Records in `purged.txt` are excluded from all three steps.
- **Cross-year scoring** uses the five stages common to both years (2, 3, 4, 5 and 8). The remaining target records are in `test_unseen.txt`. Keep the original nine codes when computing cyclic distances. The machine-readable totals are in [counts.csv](splits/counts.csv).

For paired internal comparisons, align the two prediction vectors by sample ID within a split. Pass the corresponding `sample_id`, `shelter`, `date`, `batch_id` and `stage` columns to `metrics.paired_bootstrap()`. Each shelter-day receives equal total weight. The function resamples two-day or seven-day blocks 2,000 times, retaining both shelters on each date. Multiply the returned gain and interval by 100 to report percentage points. With fewer than ten dates, only the point estimate is returned.

## Reconstructing environmental inputs

The example contains the processed history for one decision. To recompute a history or simulate an outage, supply the prior readings for **one shelter** as a pandas DataFrame with a timestamp index. Use local time in `Asia/Shanghai` or a timezone-aware index. Each variable has one column per monitoring point.

| Variable | Point 1 | Point 2 | Unit |
|---|---|---|---|
| Air temperature | `air_temp_p1` | `air_temp_p2` | °C |
| Relative humidity | `humidity_p1` | `humidity_p2` | % |
| Carbon dioxide | `co2_p1` | `co2_p2` | ppm |
| Illuminance | `illuminance_p1` | `illuminance_p2` | lx |
| Soil temperature | `soil_temp_p1` | `soil_temp_p2` | °C |

Include the measurement timeline through the final decision hour, preserving missing readings as NaN. Supply the full preceding history needed for calibration and seasonal accumulations. The [processing settings](../configs/processing.json) include site-specific fault intervals and location parameters for the two study shelters.

1. Pass the measurements, ordered decision times and shelter ID to `rfa.training_bank()`. The output has shape `[4, N, 340]` in the order normal, point 1 interrupted, point 2 interrupted, both points interrupted. Keep its sample order aligned with the image pairs.
2. Fit `inputs.fit_scaler()` using only normal training rows. Supply the relevant portion of the bank to `training.training_batch()`. Its `quality` and `rfa` switches independently control the two components.
3. To evaluate a seven-day interruption, use `rfa.replay()` with `state="both_points"` and `minutes=10080`. By default, the code uses the [study event end times](../configs/interruptions.json). For other data, supply the appropriate end times explicitly. Each event masks readings after the start and through the end of the interval.
4. Use `rfa.windows()` with the same event times and duration. The last completed hour determines membership. The first 24 hours after an interruption form the first recovery window, followed by hours 25–168 and 169–720. A new interruption takes priority over recovery.

The [tests](../tests/test_core.py) include a synthetic temperature change that demonstrates how an interruption can still affect the one-day mean after current readings resume.
