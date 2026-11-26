# Training and reproduction

Images are converted to RGB and padded to square canvases with gray fill. The 224px pipeline caches 256px canvases; the 320px pipeline caches 366px canvases. Training uses random resized crops with scale 0.85–1.0 and aspect ratio 0.9–1.1, horizontal/vertical flips, rotations up to 20 degrees and mild color jitter. Evaluation uses deterministic resizing. All inputs use ImageNet mean/std normalization.

| Setting | Original model | Revised architecture search | Progressive 320px fine-tuning |
|---|---|---|---|
| Initialization | ImageNet1K V2 residual blocks | Complete ImageNet1K V2 RGB path | Selected 224px checkpoint |
| Batch size | 8 | 16 | 8 |
| Maximum epochs | 35 | 45 per seed | 20 |
| Seeds | 42 | 42, 1337, 2026 | 1337 |
| New-layer learning rate | 3e-4 | 5e-4 | 1e-4 |
| Pretrained-layer learning rate | 2e-5 | 3e-5 | 1e-5 |
| Weight decay | 1e-4 | 1e-3 | 1e-3 |
| Label smoothing | None | 0.03 | 0.03 |
| Frozen-backbone warmup | 4 epochs | 3 epochs | None |
| Scheduler | Plateau on validation macro F1 | Plateau on validation accuracy | Fixed 20-epoch cosine schedule |
| Checkpoint criterion | Macro F1, then lower log loss | Accuracy, then macro F1, then lower log loss | Accuracy, then macro F1, then lower log loss |

All stages use AdamW, inverse-frequency class weights, mixed precision, gradient scaling and gradient clipping at norm 5. Pretrained ResNet batch-normalization running statistics remain fixed during training; its affine parameters can still train when the backbone is unfrozen. New U-Net/expert batch-normalization layers train normally.

The experiment sequence was:

1. Train the original model on 479 images and select its checkpoint with 96 validation images.
2. Search three revised-model seeds on the same split. Compare each seed and their equal-probability ensemble, with and without four-view averaging: eight validation candidates. Seed 1337 with four-view averaging wins at **92.71% validation accuracy**.
3. Refit the selected configuration from ImageNet initialization on all 575 development images. Use the previously selected **27 epochs** and replay the learning-rate schedule from the selection run; there is no new validation-based stopping during refit.
4. Fine-tune the selected 479-image model at 320px. Compare its single-view and four-view predictions with the 224px four-view model and an equal multiresolution average. The **320px four-view** model wins at **93.75% validation accuracy**, using the checkpoint from fine-tuning epoch 3.
5. Apply those **three fine-tuning epochs** to the 575-image refit, then evaluate the selected configuration on the original test partition.

Four-view inference averages class probabilities from the original image, horizontal flip, vertical flip and both flips. It does not average class labels. The final selected systems use one model each; an ensemble was considered but did not win selection.

The refits have **no independent validation score** because their training data includes the former validation set. Earlier aggregate test results motivated subsequent experiments, so the repeatedly inspected test partition is a development benchmark rather than an untouched final generalization estimate.

## Reproduction

### Environment

The completed experiments used Windows, Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and an NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM. The exact direct dependencies are pinned in [`requirements.txt`](../requirements.txt). CUDA training is required by the training scripts. A clean virtual environment avoids unrelated global packages.

```powershell
git clone https://github.com/Zenitsu272/DermaSense.git
cd DermaSense
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The supplied requirements target the tested CUDA 12.8 PyTorch build. The GPU driver must support that build. Other operating systems, dependency versions and GPU configurations have not been validated for this implementation.

### 1. Check the model implementation

```powershell
.\.venv\Scripts\python.exe verify_install.py --device cuda
```

This runs forward/backward checks for the original 224px architecture and revised 224/320px architectures, including routing normalization and gradient flow through every branch. It uses synthetic inputs and uninitialized weights; it verifies implementation contracts, not prediction quality. `--device cpu` is also supported for this check.

### 2. Download and verify data and pretrained weights

```powershell
.\.venv\Scripts\python.exe download_subset.py
.\.venv\Scripts\python.exe download_weights.py
```

The data downloader creates `data/images/`, `data/metadata.csv`, `data/manifest.json` and `data/provenance.json`. The weight downloader retrieves the official torchvision ResNet50 ImageNet1K V2 file and checks its size and published SHA-256 prefix. Expected full hash in the recorded experiment:

```text
11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca
```

HTTP range support is required for the selective downloader. If the publisher stops honoring range requests, use `prepare_data.py` as the full-archive fallback. This requires substantially more temporary disk space.

### 3. Reproduce the original run

```powershell
.\.venv\Scripts\python.exe train.py --smoke --run smoke
.\.venv\Scripts\python.exe train.py --run run_01 --epochs 35 --batch-size 8
```

Alternatively, `./run_training.ps1` downloads missing prerequisites, runs the smoke check and starts this original training run. It resolves the project directory relative to itself rather than requiring an E: drive.

The smoke run checks a real training batch and writes its own split/preprocessing files. `run_01` creates the fixed split files required by the improvement scripts. Do not rename that prerequisite run when reproducing the complete sequence. A completed run is protected from accidental training overwrite; use a different `--run` for independent baseline experiments.

### 4. Reproduce architecture selection and refit

```powershell
.\.venv\Scripts\python.exe improve.py
.\.venv\Scripts\python.exe finalize_improvement.py
.\.venv\Scripts\python.exe refit.py
.\.venv\Scripts\python.exe evaluate_refit.py
```

`improve.py` reads training and validation data only. `finalize_improvement.py` locks the selected candidate before evaluation. The recorded `refit.py` protocol intentionally expects seed 1337 to win; it stops if a rerun produces a different winner. The script reconstructs the recorded experiment rather than silently changing its protocol. Source/checkpoint/split hashes are saved with evaluation artifacts.

### 5. Reproduce the progressive-resolution experiment

```powershell
.\.venv\Scripts\python.exe high_resolution.py search
.\.venv\Scripts\python.exe high_resolution.py refit
.\.venv\Scripts\python.exe high_resolution.py evaluate
.\.venv\Scripts\python.exe audit_results.py outputs/high_resolution_01/refit
.\.venv\Scripts\python.exe summarize_improvements.py
```

The high-resolution refit deliberately stops if the low-resolution candidate wins a new validation search. Completed searches, refits and evaluations are preserved against overwrite. The summary is generated as `outputs/improvement_report.html`; new run outputs are local and ignored by Git.

Fixed seeds and deterministic cuDNN settings reduce variation but do not promise bitwise-identical results on different software/hardware. Archived values in `results/` describe the completed experiment, not a guaranteed score from every rerun.
