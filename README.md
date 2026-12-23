# Sum-OvR: long-tailed mineral photograph open-set recognition

[中文说明](README_zh.md) · [Reviewer guide](docs/REVIEWER_GUIDE.md) · [Method](docs/METHOD.md) · [Data protocol](docs/DATA.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

Input: a macroscopic RGB mineral photograph. Output: one of **36 known catalog labels**, or **unknown**. Sum-OvR separates candidate naming from known-class support: a frozen last-layer Teacher names a candidate, while a multi-layer category-support head decides whether to accept it.

This public research artifact contains code, project-trained weights and numerical evidence, not the original photographs. It does not imply paper acceptance or a license grant. See [licensing](LICENSE_STATUS.md).

**December 2026 update:** [experiment map](docs/EXPERIMENTS.md) · [development tables](results/development/) · [20 comparison heads](checkpoints/controls_index.json) · [training and evaluation sources](reference/original/). The original formal scores, thresholds and two main adapters are unchanged.

**Paper replay:** [Tables 1–6, diagnostics and plotting instructions](results/paper/README.md). Run `python scripts/paper_tables.py --check` to reconstruct the tables from this checkout without photographs or a GPU.

## Main results

Original v23 cohort; mean across two existing DINOv2/LoRA Teacher seeds. All values below are percentages. Fixed thresholds are fitted on Threshold-ID, not optimized using test OOD.

|Detector|Macro FAR ↓|Macro AUROC ↑|FPR95 ↓|K+1 macro F1 ↑|OSCR ↑|
|---|---:|---:|---:|---:|---:|
|Matched OE-MSP|60.46|85.85|52.71|50.99|74.76|
|BinDisc, frozen features|25.97|92.55|43.84|60.56|78.84|
|Capacity-matched MLP-BinDisc|25.87|92.71|37.05|61.29|79.68|
|Energy-bounded, frozen features|26.36|93.63|34.65|61.80|80.31|
|ImOOD, frozen-feature adaptation|25.63|92.56|44.09|60.64|78.82|
|**Sum-OvR**|**18.92**|**95.53**|**30.66**|**65.56**|**81.24**|

FPR95 is **ID false rejection at 95% OOD detection**, not fixed-threshold FAR. Mean ID acceptance is 94.69% for Sum-OvR. Tail correct-and-accepted is 74.37%, versus 74.76% for Energy-bounded: the improvement is not cost-free on every long-tail measure. Full methods, seeds, SD, strict-cohort checks and prior-normalization variants are preserved in `results/`.

## Architecture

```mermaid
flowchart LR
  X[RGB mineral photograph] --> B[DINOv2-B/14 + Q/V LoRA]
  B --> L[Last-layer CLS]
  L --> T[Frozen Teacher: candidate label]
  B --> M[12 normalized CLS vectors: equal-weight mix]
  M --> O[36 category-support logits]
  O --> S[Maximum sigmoid support]
  S --> G{Support >= fixed ID threshold?}
  T --> Y[Accepted: report Teacher label]
  G -->|yes| Y
  G -->|no| U[Unknown]
```

The maximum-support expert does **not** replace the Teacher's candidate. The support score is not a calibrated mineral-membership probability. Layer contributions explain the score arithmetic, not chemical/physical causes.

## Quick start: review without images or pretrained weights

Use Python 3.11+; Python 3.12 is the tested research version. Install an appropriate PyTorch/torchvision build for your hardware first, then:

```bash
python -m pip install -e '.[dev]'
python scripts/check_release.py
python scripts/audit_dataset.py
python -m pytest -q
python scripts/replay_results.py --output outputs/replay_audit.json
```

The replay recomputes **156 locked evaluation conditions** and checks **87 method/scenario summaries** using the included per-image scores and fixed thresholds. It does not load a model, open photos, retrain or alter thresholds. Replaying historically consumed scores is not new independent validation.

## Single-image inference

The package includes lightweight project-trained LoRA/Teacher/OvR adapters, but **not** the large third-party DINOv2 pretrained backbone. Obtain the original backbone separately, check the SHA in `checkpoints/weights_index.json`, and run:

```bash
python scripts/predict.py \
  --adapter checkpoints/adapters/seed2027.pt \
  --backbone-weights /path/to/dinov2_vitb14_pretrain.pth \
  --image /path/to/your_image.jpg --device cuda
```

Use `--synthetic` instead of `--image ...` for an offline execution check. That check is not a performance experiment. There is no implicit model download.

## Layout

```text
configs/           Frozen method, classes and evaluation specification
src/sumovr/        Portable method, LoRA, feature readout and metrics
scripts/           Release audit, dataset audit, score replay, inference, stage-B training
tests/             Synthetic correctness and artifact consistency checks
data/manifests/    Locked split metadata and image SHA-256, compressed; no photos
data/audit/        Frozen strict-cohort membership and quality summaries
checkpoints/       Small trained adapters and weight metadata; no base DINO weights
results/metrics/   All original and appended metric records
results/tables/    Manuscript-ready tables, development and budget results
results/scores/    Numeric per-image score evidence; not feature caches
docs/              Reviewer guide, method, protocol, limitations, publication checklist
reference/         Historical research code, protocols and analysis snapshots
release/           Source provenance and package checksums
```

## What is and is not reproducible here

1. **Metric-level replay:** included scores and thresholds support all 156 saved conditions, including single-seed domain-system results.
2. **Frozen-model inference:** small adapters are included; the external base weights and a caller-supplied image are required.
3. **Stage-B retraining:** a portable training driver is included for the published Train-ID/Train-Aux order. It requires the original images and separately extracted frozen features. It does not automatically evaluate formal test sets.
4. **Stage-A from-scratch retraining:** original source snapshots and hyperparameters are documented, but the full historical workflow is not yet packaged as a newly verified one-command portable trainer. Do not claim otherwise.

Photos are not redistributed. All image roles were confirmed by the project owner as cleaned Mindat downloads; missing source/permission/specimen metadata remain disclosed. Historical test access and the distinction between catalog labels and mineral species are documented in [limitations](docs/LIMITATIONS.md).

## References and citation

Method sources and adaptation boundaries are listed in [references](docs/REFERENCES.md). `CITATION.cff` identifies this software artifact only; the manuscript author list, journal and DOI are not invented. Code licensing and model/data redistribution rights must be finalized before a public release.
