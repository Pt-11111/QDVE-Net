# QDVE-Net: Core Implementation

This repository contains selected core implementations from the paper **QDVE-Net: Single-time-point grapevine phenology recognition from dual-view images and environmental history under incomplete observations**. It provides the QDVE-Net model, grouped quality descriptors, raw-sensor fault augmentation (RFA), evaluation functions, dataset split lists, and one paired example of dual-view images and environmental history.

## Contents

| File or directory | Description |
|---|---|
| [`code/qdve_net.py`](code/qdve_net.py) | QDVE-Net architecture, shared image encoder, prediction heads and classification loss. |
| [`code/inputs.py`](code/inputs.py) | Image preprocessing, missingness indicators and grouped quality descriptors. |
| [`code/history.py`](code/history.py) | Sensor data cleaning, gap filling and calculation of hourly and longer-term environmental features. |
| [`code/rfa.py`](code/rfa.py) | Raw-sensor fault augmentation, recomputation of environmental history and assignment of recovery windows. |
| [`code/training.py`](code/training.py) | Training augmentation, ablation settings, learning rate schedule and optimization step. |
| [`code/metrics.py`](code/metrics.py) | Stage recognition metrics, cyclic distances and paired bootstrap analysis by date block. |
| [`code/example.py`](code/example.py) | Loading the paired observation and checking a forward pass through QDVE-Net. |
| [`configs/qdve_net.json`](configs/qdve_net.json) | Model configuration, training parameters and augmentation probabilities. |
| [`configs/environment.json`](configs/environment.json) | Environmental field order and the grouping of numerical and quality fields. |
| [`configs/processing.json`](configs/processing.json) | Sensor screening rules, hourly coverage threshold and historical windows. |
| [`configs/interruptions.json`](configs/interruptions.json) | End times of the simulated interruptions in each shelter. |
| [`configs/r0_scaler.json`](configs/r0_scaler.json) | Normalization statistics fitted on the R0 training set. |
| [`configs/stages.json`](configs/stages.json) | Codes and names of the nine grapevine phenological stages. |
| [`dataset/splits/`](dataset/splits/) | Sample lists for three internal, two cross-shelter and two cross-year splits. |
| [`dataset/example/`](dataset/example/) | One image pair with the corresponding environmental history and reference stage. |
| [`dataset/README.md`](dataset/README.md) | Sample fields, split definitions and the input format for sensor records. |
| [`docs/media/`](docs/media/) | GH1 time-lapse views with synchronized plots of five environmental variables. |
| [`index.html`](https://pt-11111.github.io/QDVE-Net/) | Interactive shelter layout, equipment positions and field photographs. |
| [`docs/shelter/`](docs/shelter/) | Diagrams and photographs of the observation system. |
| [`tests/test_core.py`](tests/test_core.py) | Tests for the core methods, the paired example and the split files. |
| [`requirements.txt`](requirements.txt) | Direct Python dependencies. |

## Vineyard observation system

The [interactive vineyard layout](https://pt-11111.github.io/QDVE-Net/) shows the two rain shelters, the positions of the cameras and sensors, and photographs of the installation.

| Overall deployment | Within-shelter installation |
|:---:|:---:|
| [![Overall deployment](docs/shelter/deployment.jpg)](https://pt-11111.github.io/QDVE-Net/) | [![Within-shelter installation](docs/shelter/installation.jpg)](https://pt-11111.github.io/QDVE-Net/) |

## Time-lapse examples

Each view follows its own capture times. The values at the tips of the colored curves are the means for the last complete hour before each image. Gray lines show later observations. A dash marks a missing hourly mean.

![GH1 · Upper front view with air temperature, relative humidity, CO₂, illuminance and soil temperature](docs/media/gh1-upper.gif)

![GH1 · Lower front view with air temperature, relative humidity, CO₂, illuminance and soil temperature](docs/media/gh1-lower.gif)

## Integration and environment

The core modules use Python, PyTorch, torchvision, NumPy, pandas and Pillow. Run the following commands from the repository root in a Python 3.10 or later environment.

```bash
python -m pip install -r requirements.txt
python code/example.py
python code/example.py --forward
python -m unittest discover -s tests -v
```

The optional `--forward` flag runs a forward pass with randomly initialized weights.

## Dataset splits

Each protocol partitions the same 16,126 image pairs. R0–R2 separate records by calendar date. The arrows indicate the direction of transfer between shelters or years.

| Protocol | Training | Validation | Test | Purged | Samples from unseen stages |
|---|---:|---:|---:|---:|---:|
| [R0](dataset/splits/R0/) | 9,609 | 2,493 | 2,136 | 1,888 | 0 |
| [R1](dataset/splits/R1/) | 9,586 | 2,221 | 2,404 | 1,915 | 0 |
| [R2](dataset/splits/R2/) | 10,017 | 2,329 | 2,089 | 1,691 | 0 |
| [GH1 → GH2](dataset/splits/LOGO_GH1_to_GH2/) | 5,179 | 1,682 | 8,011 | 1,254 | 0 |
| [GH2 → GH1](dataset/splits/LOGO_GH2_to_GH1/) | 5,206 | 1,628 | 8,115 | 1,177 | 0 |
| [2024 → 2025](dataset/splits/LOYO_2024_to_2025/) | 4,658 | 1,395 | 5,218 | 2,411 | 2,444 |
| [2025 → 2024](dataset/splits/LOYO_2025_to_2024/) | 3,359 | 991 | 7,050 | 3,312 | 1,414 |

The files `train.txt`, `val.txt` and `test.txt` contain one sample ID per line. Records in `purged.txt` are excluded from training, validation and testing. Cross-year evaluation covers the five stages observed in both years. The remaining target-year records are listed in `test_unseen.txt`.

## Paired example

This [example from the R0 training set](dataset/README.md) pairs the upper right and lower front views from the same acquisition batch in GH1. The reference stage is **berry enlargement**. For the decision at 09:09:39 on 25 June 2024 (UTC+8), the [environmental history](dataset/example/observation.json) includes observations through the last complete hour, which ended at 09:00.

| GH1 · Upper right view | GH1 · Lower front view |
|:---:|:---:|
| ![GH1 · Upper right view](dataset/example/upper.png) | ![GH1 · Lower front view](dataset/example/lower.png) |

## Data availability

**Data availability:** The self-collected data may be made available upon reasonable request after publication, subject to institutional approval.

**Reason:** Institutional restrictions and research group policies prohibit the public release of the self-collected data before publication.

**Comments:**

After publication, requests for access to the self-collected data should be submitted to the corresponding author. A formal application bearing the official stamp of the applicant’s institution and the signature of the responsible project leader or authorized institutional representative is required. The application should include:

1. The applicant’s full name, position, institutional affiliation, and institutional email address, together with the name and contact details of the responsible person.
2. A description of the research project, the intended use of the data, and the specific data requested, including any required annotations or dataset split files.
3. The proposed duration of data use and the individuals who will have access.
4. A commitment to use the data only for the approved research purpose, store them securely, refrain from redistribution or transfer to third parties without prior written permission, and appropriately acknowledge the data source in resulting publications.

Requests will be assessed against the stated research purpose and applicable institutional requirements. Data access will be subject to approval and agreement on the scope and conditions of use.
