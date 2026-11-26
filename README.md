# DermaSense

Skin lesion classification from clinical photographs and structured patient information, built with PyTorch.

DermaSense predicts **squamous cell carcinoma (SCC)**, **seborrheic keratosis (SEK)** or **nevus (NEV)**. A clinical network weights three visual feature branches, then fuses their output with a pretrained ResNet50 image representation.

The repository includes dataset acquisition, preprocessing, training, checkpoint selection, inference and aggregate benchmark results. Model weights and patient-level data are downloaded or generated locally.

## Capabilities

- Selective PAD-UFES-20 image download with checksum verification.
- Patient-grouped partitions with lesion and exact-image overlap checks.
- Clinical preprocessing with saved missing-value and categorical encodings.
- Multiscale image features with clinical routing and ResNet50 fusion.
- CUDA training, checkpoint-based inference and reproducible metric calculation.

## Installation

The recorded environment uses Windows, Python 3.12, PyTorch 2.11.0 and torchvision 0.26.0 with CUDA 12.8. The pinned requirements target that CUDA build.

```powershell
git clone https://github.com/Zenitsu272/DermaSense.git
cd DermaSense
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_install.py --device cuda
```

The implementation check uses synthetic tensors and requires no dataset. Pass `--device cpu` to check model operations without CUDA. The revised training and inference scripts require CUDA.

## Inference

Use a compatible trained checkpoint and a clinical JSON file:

```powershell
.\.venv\Scripts\python.exe predict_refit.py --checkpoint outputs/improvement_01/refit/best_system.pt --image lesion.png --clinical-json examples/clinical.json
```

The response includes the predicted class and probabilities for all three labels. The [example clinical input](examples/clinical.json) is synthetic. Preserve the field names and category spelling. Missing or unknown values use the checkpoint's saved encoder.

**Trained DermaSense checkpoints are not bundled with the repository.** Generate them with the training pipeline below, or provide an existing compatible checkpoint. `download_weights.py` retrieves ImageNet initialization weights, not a trained lesion classifier. Load checkpoint packages only from trusted sources.

## Architecture

```mermaid
flowchart LR
    I[Clinical photograph] --> U[U-Net-style encoder]
    U --> E[Three dilated feature branches]
    C[Clinical inputs] --> R[Clinical router]
    R --> W[Weighted feature sum]
    E --> W
    I --> B[ResNet50 stem and stages 1–2]
    W --> F[Feature addition]
    B --> F
    F --> H[ResNet50 stages 3–4 and classifier]
    H --> O[SCC / SEK / NEV]
```

The custom encoder has four double-convolution blocks. Three branches use dilation rates 1, 2 and 3, and a clinical MLP produces their weights. Fusion occurs at a `512 × 28 × 28` feature map for a 224-pixel input. The encoder has no segmentation decoder or mask output. Branches are not assigned to disease labels.

See [architecture details](docs/architecture.md) for layers, tensor shapes and the original baseline implementation.

## Dataset

The pipeline uses a three-class subset of [PAD-UFES-20 v1](https://data.mendeley.com/datasets/zr7vgbcyr2/1), consisting of smartphone clinical photographs with clinical metadata.

| Class | Category | Images |
|---|---|---:|
| SCC | Squamous cell carcinoma | 192 |
| SEK | Seborrheic keratosis | 235 |
| NEV | Nevus | 244 |
| **Total** | **482 patients** | **671** |

Clinical inputs are `age`, `region`, `itch`, `hurt`, `bleed` and `elevation`. Diagnosis, patient identifiers and biopsy status are excluded from predictors.

The original partition contains 479 training, 96 validation and 96 test images. The final refit uses the 575 training-plus-validation images, with test patients excluded. See [data preparation and split checks](docs/data.md).

## Training

Run the commands from the repository root. The `run_01` baseline creates the fixed partition required by the subsequent stages.

```powershell
.\.venv\Scripts\python.exe download_subset.py
.\.venv\Scripts\python.exe download_weights.py
.\.venv\Scripts\python.exe train.py --run run_01 --epochs 35 --batch-size 8
.\.venv\Scripts\python.exe improve.py
.\.venv\Scripts\python.exe finalize_improvement.py
.\.venv\Scripts\python.exe refit.py
.\.venv\Scripts\python.exe evaluate_refit.py
```

The refit reproduces a recorded selection protocol and intentionally stops if a new search selects a different configuration. Completed runs are protected against overwrite. Refer to [training and reproduction](docs/training.md) for prerequisites, optimization settings, smoke checks and progressive-resolution commands.

## Benchmark results

All rows use the same 96-image test partition from 68 patients.

| Configuration | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| Original architecture | 79.17% | 0.7907 | 0.9110 |
| Revised 224px refit | **87.50%** | **0.8758** | **0.9735** |
| Progressive 320px refit | 87.50% | 0.8758 | 0.9613 |
| Clinical late-fusion follow-up | 86.46% | 0.8639 | 0.9680 |

The 224px refit classifies **84 of 96** images correctly. Its largest error group consists of six SEK images predicted as NEV. The 320px refit produces the same hard predictions with different probabilities. The later fusion experiment does not improve test accuracy.

[Metric and training snapshots](results/README.md) retain the measured results. [Additional experiments](docs/experiments.md) describe the clinical-fusion and mixup comparisons.

**Evaluation scope:** the test partition was reused during development, so these are exploratory benchmark results rather than independent external validation. Validation scores belong to model selection and are not interchangeable with test accuracy. No separately trained image-only ablation establishes the isolated benefit of clinical routing.

## Repository layout

| Location | Purpose |
|---|---|
| `model.py`, `improved_model.py` | Baseline and revised model definitions |
| `train.py` | Clinical encoding, splits, training and metrics |
| `download_*.py`, `prepare_data.py` | Data and pretrained-weight acquisition |
| `improve.py`, `refit.py`, `evaluate_refit.py` | Model selection and final refit |
| `high_resolution.py`, `clinical_fusion.py`, `robust_finetune.py`, `ensemble_followup.py` | Additional configurations |
| `predict*.py` | Checkpoint-specific inference entry points |
| `verify_install.py`, `audit_results.py` | Model and evaluation checks |
| `docs/` | Architecture, data, training and experiment documentation |
| `examples/` | Synthetic input examples |
| `results/` | Aggregate metrics, protocols and training curves |
| `data/`, `pretrained/`, `outputs/` | Local artifacts excluded from Git |

## Limitations

The classifier recognizes three categories from a single dataset. It has no unknown-class rejection, independently established probability calibration or externally validated clinical explanations. Dataset size, acquisition bias and repeated test inspection limit generalization claims. It is not a clinically validated diagnostic system.

## Attribution

PAD-UFES-20 is distributed under CC BY 4.0. U-Net and ResNet are established architectures. See [NOTICE.md](NOTICE.md) for dataset and model references and licensing boundaries. No separate source-code license is currently declared.
