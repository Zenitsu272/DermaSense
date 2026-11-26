# DermaSense

### Clinically guided skin lesion classification

DermaSense combines **clinical photographs and patient information** to classify skin lesions as **squamous cell carcinoma (SCC)**, **seborrheic keratosis (SEK)** or **nevus (NEV)**. A compact U-Net-style encoder extracts visual features at three spatial scales. A clinical router weights these features before they are fused with an ImageNet-pretrained ResNet50.

| Dataset | Inputs | Model | Recorded test accuracy |
|---|---|---|---|
| 671 images · 482 patients | RGB photograph + 6 clinical fields | U-Net-style encoder + clinical routing + ResNet50 | **87.50% — 84/96 images** |

[Architecture](#architecture) · [Dataset](#dataset) · [Results](#results) · [Getting started](#getting-started) · [Training](#training-and-evaluation) · [Documentation](#repository-and-documentation)

## Overview

Skin lesions can share similar colours, textures and shapes. A photograph supplies visual evidence, while age, anatomical location and symptoms provide additional context. DermaSense investigates whether that context can guide the visual features used for classification.

The image passes through two parallel paths: a small encoder with three dilated feature branches, and a pretrained ResNet50 backbone. Clinical information determines how strongly each feature branch contributes. The combined representation produces three class scores, which are converted into probabilities.

The repository provides the complete workflow:

- Selectively download the three-class PAD-UFES-20 subset and verify image integrity.
- Prepare clinical inputs and construct patient-disjoint partitions.
- Train, select and refit the classifier on a local CUDA GPU.
- Run checkpoint-based inference on a photograph and clinical JSON input.
- Inspect aggregate metrics, classwise errors and recorded experiment protocols.

**Scope:** image-level classification into three categories. The model does not generate segmentation masks or identify every possible skin condition.

## Architecture

The diagram describes the revised model implemented in [`improved_model.py`](improved_model.py), which produced the 224px refit results below.

```mermaid
flowchart TD
    IMG["Clinical photograph · 224 × 224 RGB"]
    CLIN["Age · location · itch · hurt · bleed · elevation"]

    IMG --> ENC["U-Net-style encoder<br/>Shared visual features"]
    ENC --> E1["Branch 1 · dilation 1<br/>Local spatial context"]
    ENC --> E2["Branch 2 · dilation 2<br/>Intermediate spatial context"]
    ENC --> E3["Branch 3 · dilation 3<br/>Wider spatial context"]
    CLIN --> PRE["Saved clinical preprocessing"]
    PRE --> ROUTER["Clinical MLP + softmax<br/>Three branch weights"]

    E1 --> MIX["Weighted feature sum"]
    E2 --> MIX
    E3 --> MIX
    ROUTER --> MIX
    IMG --> RES["ResNet50 stem + stages 1–2"]
    RES --> FUSE["Feature addition<br/>512 × 28 × 28"]
    MIX --> FUSE
    FUSE --> TAIL["ResNet50 stages 3–4"]
    TAIL --> HEAD["Global average pooling<br/>Dropout + linear classifier"]
    HEAD --> OUT["SCC · SEK · NEV probabilities"]
```

### Three feature branches

All branches receive the same encoder feature map. Each applies a learned **3 × 3 dilated convolution**, followed by batch normalization, ReLU and a **1 × 1 channel projection**.

| Branch | Dilation | Sampling span on the encoder feature map | Intended spatial coverage |
|---|---:|---|---|
| 1 | 1 | 3 × 3 | Nearby texture and local variations |
| 2 | 2 | 5 × 5 | Intermediate spatial patterns |
| 3 | 3 | 7 × 7 | Wider structure and surrounding context |

Dilation increases the spacing between the nine sampled positions of a 3 × 3 kernel. The spans above refer to the encoder feature map, not the complete receptive field in the original photograph. Padding preserves the spatial dimensions so that branch outputs can be combined.

These are **learned convolutional branches**, not morphological dilation operations or handcrafted texture, edge or shape detectors. Their scales describe how they sample features; they do not prove that a branch has learned a specific clinical concept. Branches are also not assigned to disease classes.

### Clinical routing and feature fusion

The six clinical fields are encoded into a vector. A small multilayer perceptron maps that vector to three values, and softmax turns them into nonnegative weights that sum to one. The same case-specific weights are applied across the spatial positions of each branch output.

```text
F = Encoder(image)
α = softmax(ClinicalMLP(encoded_clinical_inputs))
G = α₁ × Branch₁(F) + α₂ × Branch₂(F) + α₃ × Branch₃(F)
H = ResNet50_stem_and_stages_1_2(image) + G
prediction = softmax(Classifier(ResNet50_stages_3_4(H)))
```

The design contribution is **clinical control over multiscale visual features**, combined with feature addition that preserves the pretrained ResNet50 image pathway. Clinical values influence the intermediate visual representation rather than being appended directly to the final classifier vector.

U-Net and ResNet are established architectures. Routing weights expose internal branch weighting, but they are not validated explanations of a diagnosis. Controlled ablations are needed to establish how much routing itself contributes to performance.

### U-Net-style encoder layers

Each double-convolution block contains two repetitions of `3 × 3 convolution → batch normalization → ReLU`. Three `2 × 2` max-pooling operations reduce spatial resolution.

| Stage | Channels | Output shape at 224px input |
|---|---|---|
| RGB input | 3 | 3 × 224 × 224 |
| Double-convolution block 1 | 3 → 16 | 16 × 224 × 224 |
| Max pool + block 2 | 16 → 32 | 32 × 112 × 112 |
| Max pool + block 3 | 32 → 64 | 64 × 56 × 56 |
| Max pool + block 4 | 64 → 128 | 128 × 28 × 28 |
| Each dilated branch | 128 → 64 | 64 × 28 × 28 |
| Each 1 × 1 projection | 64 → 512 | 512 × 28 × 28 |
| Clinically weighted sum | 512 | 512 × 28 × 28 |

This is a **contracting-path encoder inspired by U-Net**. There is no decoder, upsampling path or segmentation supervision.

### ResNet50 and classifier layers

ResNet50 uses bottleneck residual blocks with shortcut connections. Each bottleneck contains `1 × 1 → 3 × 3 → 1 × 1` convolutions. The revised model retains its pretrained RGB stem and all four residual stages.

| Component | Operation | Output shape at 224px input |
|---|---|---|
| Stem | 7 × 7 convolution, batch normalization, ReLU, max pool | 64 × 56 × 56 |
| Residual stage 1 | 3 bottleneck blocks | 256 × 56 × 56 |
| Residual stage 2 | 4 bottleneck blocks | 512 × 28 × 28 |
| Guided feature fusion | Elementwise addition of the weighted branch output | 512 × 28 × 28 |
| Residual stage 3 | 6 bottleneck blocks | 1024 × 14 × 14 |
| Residual stage 4 | 3 bottleneck blocks | 2048 × 7 × 7 |
| Classification head | Global average pooling, dropout 0.3, linear 2048 → 3 | 3 logits |

The clinical router uses `encoded input dimension → 32 → 3`, with ReLU and dropout 0.1 before the final linear layer. Its input dimension comes from the saved clinical encoder. Batch dimensions are omitted from the tables.

See [architecture details](docs/architecture.md) for the original baseline design and the 320px configuration.

## Dataset

DermaSense uses a three-class subset of **[PAD-UFES-20 v1](https://data.mendeley.com/datasets/zr7vgbcyr2/1)**: smartphone clinical photographs paired with patient and lesion metadata. These are clinical photographs, not dermoscopy images.

| Class | Label | Images | Share of subset |
|---|---|---:|---:|
| Squamous cell carcinoma | SCC | 192 | 28.61% |
| Seborrheic keratosis | SEK | 235 | 35.02% |
| Nevus | NEV | 244 | 36.36% |
| **Total** | **3 classes** | **671** | **100%** |

The subset contains **482 patients**. Percentages are rounded. Images and patient-level records are downloaded separately and are not stored in this repository.

### Patient-disjoint partitions

| Partition | Images | Patients | SCC | SEK | NEV |
|---|---:|---:|---:|---:|---:|
| Training | 479 | 346 | 137 | 168 | 174 |
| Validation | 96 | 68 | 28 | 33 | 35 |
| Test | 96 | 68 | 27 | 34 | 35 |
| Final refit: training + validation | 575 | 414 | 165 | 201 | 209 |

The refit row combines the first two partitions; it is not an additional dataset. Split construction groups related records and checks for overlap in patient IDs, bare lesion IDs and exact image hashes. This prevents related images from crossing the development/test boundary. [Split counts](results/run_01/split_summary.json) are retained for verification.

### Clinical inputs and preprocessing

| Field | Meaning | Encoding |
|---|---|---|
| `age` | Patient age | Median imputation, standardization, missing-value indicator |
| `region` | Anatomical location | One-hot categorical encoding |
| `itch` | Itching | One-hot categorical encoding |
| `hurt` | Pain | One-hot categorical encoding |
| `bleed` | Bleeding | One-hot categorical encoding |
| `elevation` | Raised lesion | One-hot categorical encoding |

Categorical encodings include missing and unknown values. Preprocessing is fitted on the training partition, or on the combined development partition during refit, and saved with the checkpoint. Diagnosis, patient identifiers and biopsy status are excluded from predictors.

Images are converted to RGB, padded to a square with gray fill, resized and normalized with ImageNet statistics. Training adds random crops, flips, rotations and mild colour jitter. Inference uses deterministic preprocessing and the selected four-view averaging procedure.

See [data preparation](docs/data.md) for download integrity checks, metadata selection and grouping details.

## Results

The main result is the **224px revised model refitted on 575 development images**, evaluated on **96 test images from 68 patients**. Four-view inference averages probabilities from the original image, horizontal flip, vertical flip and both flips before selecting a class.

### Overall performance

| Metric | Recorded result |
|---|---:|
| Accuracy | **87.50%** |
| Correct predictions | **84 / 96** |
| Macro precision | 88.71% |
| Macro recall | 87.50% |
| Macro F1 | 87.58% |
| Macro ROC-AUC, one-vs-rest | 0.9735 |
| Original model accuracy | 79.17% |
| Absolute accuracy improvement | **+8.33 percentage points** |

Macro metrics give each class equal weight. ROC-AUC uses prediction probabilities; it cannot be reconstructed from the confusion matrix alone. The recorded patient-cluster bootstrap 95% interval for accuracy is **78.49%–95.56%**, reflecting uncertainty in this small benchmark.

### Classwise performance

| Class | Test images | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|
| SCC | 27 | 92.31% | 88.89% | 90.57% | 97.10% |
| SEK | 34 | 92.86% | 76.47% | 83.87% | 96.77% |
| NEV | 35 | 80.95% | 97.14% | 88.31% | 86.89% |

### Confusion matrix

Rows are actual labels; columns are predictions. Diagonal entries are correct classifications.

| Actual ↓ / Predicted → | SCC | SEK | NEV |
|---|---:|---:|---:|
| **SCC** | **24** | 1 | 2 |
| **SEK** | 2 | **26** | 6 |
| **NEV** | 0 | 1 | **34** |

- **SCC:** 24 of 27 images are recognized. Three are missed: one predicted as SEK and two as NEV.
- **SEK:** recall is the lowest at 76.47%. Six SEK-to-NEV errors account for half of all twelve mistakes.
- **NEV:** recall is highest at 97.14%, but eight of the 42 NEV predictions belong to other classes, reducing precision to 80.95%.

The matrix identifies which errors to investigate; it does not establish their visual or clinical cause. [Full metrics](results/improvement_01/refit/metrics.json) include classwise counts, probability-based scores and uncertainty estimates.

### Additional configurations

| Configuration | Test accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| Original architecture | 79.17% | 0.7907 | 0.9110 |
| Revised 224px refit | **87.50%** | **0.8758** | **0.9735** |
| Progressive 320px refit | 87.50% | 0.8758 | 0.9613 |
| Clinical late-fusion follow-up | 86.46% | 0.8639 | 0.9680 |

The 320px refit produces the same hard predictions as the 224px model, with different probabilities. The clinical late-fusion follow-up does not improve test accuracy. The experiment records remain available in [results](results/README.md) and [additional experiments](docs/experiments.md).

**Evaluation scope:** this test partition was reused during development. These are exploratory benchmark results, not independent external validation. The final refit has no separate validation score because its training data includes the former validation partition. The improvement over the original architecture does not isolate the benefit of clinical routing.

## Getting started

### Requirements

The recorded environment is Windows with **Python 3.12**, **PyTorch 2.11.0**, **torchvision 0.26.0**, **CUDA 12.8** and an **NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM**. [Pinned dependencies](requirements.txt) target that CUDA build. Revised training and inference require CUDA; the model implementation check also supports CPU.

```powershell
git clone https://github.com/Zenitsu272/DermaSense.git
cd DermaSense
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_install.py --device cuda
```

`verify_install.py` checks model shapes, routing normalization and gradient flow using synthetic tensors. It does not require the dataset. Use `--device cpu` for this implementation check without CUDA.

### Predict a class

**Trained DermaSense checkpoints are not bundled.** Train a compatible checkpoint using the pipeline below, or supply an existing one. `download_weights.py` retrieves ImageNet initialization weights, not a trained skin lesion classifier.

Supply an image and clinical JSON. The included [`examples/clinical.json`](examples/clinical.json) is synthetic:

```json
{
  "age": 55,
  "region": "ARM",
  "itch": false,
  "hurt": false,
  "bleed": false,
  "elevation": true
}
```

```powershell
.\.venv\Scripts\python.exe predict_refit.py --checkpoint outputs/improvement_01/refit/best_system.pt --image lesion.png --clinical-json examples/clinical.json --output prediction.json
```

The command prints and saves `predicted_class`, probabilities for `SCC`, `SEK` and `NEV`, and the checkpoint configuration. Preserve field names and category spelling; missing or unfamiliar values use the checkpoint's saved encoder. Only load checkpoint packages from trusted sources.

## Training and evaluation

Run these commands from the repository root. The `run_01` baseline creates the fixed partition required by the subsequent stages.

```powershell
# Retrieve the selected dataset and ImageNet initialization
.\.venv\Scripts\python.exe download_subset.py
.\.venv\Scripts\python.exe download_weights.py

# Train the original architecture and establish the fixed split
.\.venv\Scripts\python.exe train.py --run run_01 --epochs 35 --batch-size 8

# Search revised configurations and lock the validation selection
.\.venv\Scripts\python.exe improve.py
.\.venv\Scripts\python.exe finalize_improvement.py

# Refit on development data, then evaluate on the test partition
.\.venv\Scripts\python.exe refit.py
.\.venv\Scripts\python.exe evaluate_refit.py
```

The recorded revised-model search compares three seeds. The selected configuration uses **seed 1337**, **27 refit epochs**, **batch size 16** and four-view inference. Training uses AdamW, class-weighted cross-entropy with label smoothing, mixed precision and gradient clipping. The refit replays the selected learning-rate schedule without a new validation-based stopping rule.

The scripts preserve completed runs against overwrite. The recorded refit protocol intentionally stops if a new search selects a different configuration; it does not silently substitute another experiment. Fixed seeds reduce variation but do not guarantee identical scores across software and hardware environments.

See [training and reproduction](docs/training.md) for learning rates, augmentation settings, smoke checks, progressive-resolution commands and output locations.

## Repository and documentation

| Location | Purpose |
|---|---|
| [`improved_model.py`](improved_model.py), [`model.py`](model.py) | Revised and original model definitions |
| [`train.py`](train.py) | Clinical encoding, partition construction, baseline training and metrics |
| [`download_subset.py`](download_subset.py), [`download_weights.py`](download_weights.py) | Dataset and pretrained-weight acquisition |
| [`improve.py`](improve.py), [`refit.py`](refit.py), [`evaluate_refit.py`](evaluate_refit.py) | Model selection, development refit and evaluation |
| [`predict_refit.py`](predict_refit.py) | Inference with the 224px refit checkpoint |
| [`verify_install.py`](verify_install.py), [`audit_results.py`](audit_results.py) | Implementation and evaluation integrity checks |
| [`docs/architecture.md`](docs/architecture.md) | Network computation and implementation details |
| [`docs/data.md`](docs/data.md) | Dataset preparation, clinical features and split checks |
| [`docs/training.md`](docs/training.md) | Environment, optimization and reproduction guide |
| [`docs/experiments.md`](docs/experiments.md) | Clinical fusion and regularized fine-tuning experiments |
| [`examples/`](examples/) | Synthetic clinical input |
| [`results/`](results/) | Aggregate metrics, protocols and training curves |
| `data/`, `pretrained/`, `outputs/` | Local data, weights and generated outputs; excluded from Git |

## Limitations and next steps

The current model covers three labels from one dataset. It has no unknown-class rejection, independently established probability calibration or external clinical validation. Acquisition bias, a small test partition and repeated test inspection limit generalization claims. It is not a clinically validated diagnostic system.

The next useful checks are an untouched patient cohort and controlled comparisons of image-only ResNet50, equal versus clinical branch weights, one versus three dilation rates, and single-view versus four-view inference. Reviewing the SEK-to-NEV errors and missed SCC cases would help target improvements. These are proposed comparisons, not completed evidence of an isolated component benefit.

## Attribution and licensing

- **PAD-UFES-20:** Pacheco et al., [dataset publication](https://doi.org/10.1016/j.dib.2020.106221) and [version 1 release](https://doi.org/10.17632/zr7vgbcyr2.1), distributed under **CC BY 4.0**.
- **U-Net:** Ronneberger, Fischer and Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). DermaSense uses a custom contracting-path encoder.
- **ResNet:** He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). ResNet50 initialization comes from torchvision's ImageNet1K V2 weights.

Third-party data, libraries and weights retain their own terms. The dataset license does not license this repository's source code; no separate source-code license is currently declared. See [NOTICE.md](NOTICE.md).
