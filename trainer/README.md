# Trainer — YOLOv8 Fine-Tuning Pipeline

> Data preparation + model fine-tuning pipeline for the level crossing safety project. Produces `best_rail.pt` for use by the PoC inference system.

## Folder Structure

```
trainer/
├── src/
│   ├── dataset_preparer.py    Parse VOC/COCO/YOLO labels, train/val split, Albumentations augmentation
│   └── model_trainer.py        YOLOv8 fine-tuning wrapper with freeze backbone + cosine LR + early stopping
├── scripts/
│   ├── merge_datasets.py       Merge multiple Roboflow datasets with class remapping
│   ├── capture_cctv.py         Automated CCTV frame capture (3-tier: YOLO priority + multi-class + periodic)
│   └── launch_phase2.ps1       (Optional) Windows scheduled task wrapper for capture script
├── train_main.py               Orchestrator: parse config → DatasetPreparer → CustomTrainer
├── config.yaml                 Training hyperparameters
├── environment.yml             Conda env definition (rail_train)
└── activate.ps1                PowerShell dot-source activator (Windows)
```

Data and outputs are not in version control:

```
data/raw/         <- you place raw annotated data here (YOLO format preferred)
data/processed/   <- DatasetPreparer auto-generated
models/           <- yolov8m.pt + best_rail.pt
runs/             <- Ultralytics training output (loss curves, weights, etc.)
```

---

## Setup

### 1. Create conda environment

```bash
conda env create -f environment.yml
conda activate rail_train
```

(On Windows with Controlled Folder Access blocking `conda init`, source `activate.ps1` instead:)

```powershell
. .\activate.ps1
```

### 2. Place training data

Drop your annotated data into `data/raw/`. Supported formats:

- **YOLO** (recommended): each `.jpg` paired with same-stem `.txt`, each line `class_id x_center y_center width height` (all 0-1 normalized)
- **Pascal VOC**: each `.xml` per image (auto-detected if no `.txt` present)
- **COCO**: single `.json` per dataset (auto-detected)

DatasetPreparer auto-detects format and validates bboxes. Six target classes:

| ID | Class |
|---|---|
| 0 | Train |
| 1 | Person |
| 2 | Motorcycle |
| 3 | Car |
| 4 | Truck (includes buses) |
| 5 | Bicycle |

#### Merging multiple datasets

If using public datasets like Roboflow Universe, place each extracted folder somewhere outside `data/raw/` and run:

```bash
python scripts/merge_datasets.py --source <tempdata_dir> --dest data/raw --clear-dest
```

The script reads each `data.yaml`, semantically maps class names (e.g., `motorbike` / `scooter` → `Motorcycle`, `bus` → `Truck`), filters out irrelevant classes, and copies to `data/raw/` with source prefixes to avoid filename collisions.

Add `--dry-run` first to preview the mapping.

### 3. Download pretrained weights

YOLOv8m base weights auto-download on first run, or place manually:

```bash
mkdir -p models/pretrained
# Download from: https://github.com/ultralytics/assets/releases
# Place as: models/pretrained/yolov8m.pt
```

---

## Train

```bash
python train_main.py
```

CLI options:

| Flag | Description |
|---|---|
| `--config <path>` | Use a non-default config file |
| `--skip-prep` | Skip dataset preparation (use existing `data/processed/`) |
| `--resume` | Resume from previous interrupted run |
| `--epochs N` | Override config epochs |
| `--batch N` | Override batch size |
| `--dry-run` | Run data preparation only, skip training |

Recommended hardware: NVIDIA GPU with **8 GB+ VRAM** (RTX 3060 12GB validated, batch=24, AMP enabled).

Expected runtime:
- Data preparation (parse + convert + 3x augmentation): 1.5-3 hours for 20K images
- Training: 8-25 hours depending on early-stopping convergence (patience=50)

Output: `models/best_rail.pt` (~50 MB)

---

## CCTV Frame Capture Tool

`scripts/capture_cctv.py` automates frame collection from a CCTV stream with intelligent selection:

```bash
python scripts/capture_cctv.py --stream-url <URL> --max-captures 200
```

Three-tier capture strategy:

1. **YOLO priority** — Frames containing trains/key objects saved immediately
2. **Multi-class** — Frames with 3+ different object classes (high-value training data)
3. **Periodic** — Time-based fallback to ensure coverage

Useful CLI flags:

| Flag | Description |
|---|---|
| `--train-only` | Only save frames where a `train` class is detected (no periodic, no other classes) |
| `--duration-minutes N` | Auto-stop after N minutes |
| `--detection-interval-frames N` | YOLO inference frequency (default 30 = ~1 sec @ 30fps) |
| `--confidence X` | Detection confidence threshold (default 0.35) |
| `--filename-prefix STR` | Custom filename prefix |

Resume support: if you stop and restart with the same `--max-captures` value, the tool counts existing files and continues.

---

## Configuration Reference

See `config.yaml` for all tunable parameters. Key sections:

### `dataset`
```yaml
raw_dir: data/raw                            # Place your data here
processed_dir: data/processed                # Auto-generated
val_ratio: 0.2                               # Train/val split
augmentation_multiplier: 3                   # 3x augmented variants per training image
```

### `trainer`
```yaml
pretrained_weights: models/pretrained/yolov8m.pt
batch_size: 24                               # Adjust to your VRAM
freeze_layers: 10                            # Freeze first N backbone layers
cos_lr: true                                 # Cosine annealing LR
amp: true                                    # Mixed precision (saves VRAM, faster)
early_stopping_patience: 50                  # Stop if no improvement for N epochs
epochs: 200
```

For low-VRAM GPUs (6-8GB), try `batch_size: 16` or `batch_size: 8`.

---

## Output and Artifacts

After training completes:

| Artifact | Location |
|---|---|
| Best weights | `models/best_rail.pt` |
| Training run details | `runs/<run_name>/` (Ultralytics standard output) |
| Loss curves & metrics | `runs/<run_name>/results.png` |
| Confusion matrix | `runs/<run_name>/confusion_matrix.png` |
| Predictions on val set | `runs/<run_name>/val_batch*_pred.jpg` |
| `dataset.yaml` (Ultralytics manifest) | `data/processed/dataset.yaml` |

See [`docs/training_report.md`](../docs/training_report.md) for an example run with full metrics analysis.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `LibMambaUnsatisfiableError: opencv requires libopencv...` | OpenCV is intentionally in the pip section to avoid ffmpeg version conflicts. Don't add `opencv` to the conda section. |
| `Albumentations: Expected x_min ... to be in range [0.0, 1.0]` | Bbox coordinates have floating-point precision issues (e.g., -5e-7). DatasetPreparer logs but doesn't crash; affected augmentations are skipped. |
| OOM during training | Reduce `batch_size` (try 16 or 8) or set `imgsz: 480` |
| Training stops too early | Increase `early_stopping_patience` to 100+ |
| Very slow data preparation | Check that `data/raw/` and `data/processed/` are on an SSD, not a cloud-synced folder |
