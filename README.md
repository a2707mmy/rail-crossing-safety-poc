# Rail Crossing Safety Visual Monitoring System (PoC)

> Computer-vision Proof-of-Concept for railway level crossing safety monitoring.
> Detects vehicles, pedestrians, and trains in real-time CCTV streams; triggers alerts when objects remain in the safety zone beyond a configurable threshold.

![Alert demo](assets/inference/alert_demo.jpg)

*Live ALERT state: `Car #264` flagged after 5 seconds in the safety zone. Other vehicles tracked in real-time, ROI flashing red.*

---

## Key Results

| Metric | Value |
|---|---|
| Model architecture | YOLOv8m + ByteTrack + custom safety zone analyzer |
| Training data | 22,295 images (Roboflow merged + manual Taiwan CCTV labels) |
| **mAP@50 (overall)** | **0.767** |
| **Train class mAP@50** | **0.873** (with only 22 manually-labeled train bboxes + COCO pretraining) |
| Inference throughput | **64 FPS** on RTX 3060 12GB |
| Live test (2 min real CCTV) | **5 alerts triggered, 5 clips recorded, 100% events linked to DB** |
| Unit test coverage | 43/43 tests passing across 7 test suites |

![Training curves](assets/training/training_curves.png)

*Training curves: box/cls/dfl loss decrease + mAP@50 climb over 82 epochs. Early stopping triggered at epoch 32 best.*

---

## Architecture

Producer-consumer pattern with asynchronous frame queue:

```
RTSP/MP4 ──► VideoReader (Thread, Producer)
              └─► frame_queue (maxsize=10, drop oldest on full)
                         ↓
                    Main Loop (Consumer)
                         ↓
                    Detector (YOLO + ByteTrack)
                         ↓
                 SafetyZoneAnalyzer (ROI + state machine)
                         ↓
                    AlertManager ──┬─► cv2.imshow (rendered)
                                   ├─► EventStore (SQLite)
                                   ├─► ClipRecorder (event clips)
                                   └─► WebDashboard (live + REST)
```

**Six core modules** + **three extension modules** (event store, clip recorder, web dashboard). All extensions implement the `BaseNotifier` Observer interface — adding new subscribers (e.g., webhook, MQTT, line notify) is trivial.

See [`docs/project_design.md`](docs/project_design.md) for the full design document.

---

## Repository Structure

```
.
├── README.md                       This file
├── docs/                           Design + reports
│   ├── project_design.md           Consolidated design specification
│   ├── training_report.md          Training pipeline build report (Sprint 1-2)
│   └── poc_inference_report.md     Inference system build report (Sprint 3)
│
├── trainer/                        Training pipeline
│   ├── src/
│   │   ├── dataset_preparer.py    Albumentations augmentation + format conversion
│   │   └── model_trainer.py       YOLOv8 fine-tuning wrapper
│   ├── scripts/
│   │   ├── merge_datasets.py      Multi-source Roboflow dataset merger
│   │   └── capture_cctv.py        Automated CCTV frame capture tool
│   ├── train_main.py               Training entry point
│   ├── config.yaml                 Training configuration
│   ├── environment.yml             Conda environment definition
│   └── README.md                   Trainer usage guide
│
├── poc/                            Inference system
│   ├── src/
│   │   ├── video_reader.py        Threaded stream reader with reconnect
│   │   ├── detector.py            YOLO + ByteTrack inference engine
│   │   ├── safety_analyzer.py     ROI + presence timer state machine
│   │   ├── alert_manager.py       Rendering + Observer pattern dispatcher
│   │   ├── event_store.py         SQLite event persistence
│   │   ├── clip_recorder.py       Circular-buffer event recording
│   │   ├── web_dashboard.py       FastAPI + MJPEG live monitor
│   │   ├── draw_roi.py            Interactive ROI drawing tool
│   │   ├── main.py                 Inference entry point
│   │   └── models.py               Shared Pydantic data models
│   ├── tests/                      7 test suites, 43 tests total
│   ├── config/
│   │   ├── app_config.yaml         Inference configuration
│   │   └── roi_config.json         Example ROI polygon
│   ├── environment.yml             Conda environment definition
│   └── README.md                   PoC usage guide
│
└── assets/                         Demo material for documentation
    ├── training/                   Training visualizations
    └── inference/                  Live-system screenshots
```

---

## Quick Start

### Prerequisites

- Python 3.10+ (via Miniforge/Conda recommended)
- NVIDIA GPU with **8 GB+ VRAM** (CUDA 12.1 compatible)
- Windows 10/11 or Linux

### 1. Training Pipeline

```bash
cd trainer

# Build env (one-time)
conda env create -f environment.yml
conda activate rail_train

# Prepare your data in data/raw/ (Roboflow YOLO format or VOC/COCO)
# See trainer/README.md for data acquisition guide

# Download YOLOv8m pretrained weights
mkdir -p models/pretrained
# Place yolov8m.pt at models/pretrained/yolov8m.pt
# (auto-downloaded by Ultralytics on first run if missing)

python train_main.py
```

Expected output: `models/best_rail.pt` after training completes (10-30 hours on RTX 3060).

### 2. Inference (PoC)

```bash
cd poc

# Build env (one-time)
conda env create -f environment.yml
conda activate rail_poc

# Get the trained model (from trainer/ or pre-built release)
mkdir -p models
cp ../trainer/models/best_rail.pt models/
# OR download from GitHub Releases (see "Pretrained Model" section below)

# Update config/app_config.yaml -> camera.source to your CCTV URL
# Draw the safety zone polygon on your camera view:
python src/draw_roi.py --source <your_camera_url>

# Run the live monitoring system
python src/main.py
```

Open `http://127.0.0.1:8000` for the web dashboard. Press `q` in the cv2 window to exit.

---

## Pretrained Model

The trained model `best_rail.pt` (49.6 MB) is **not included** in this repository. Download options:

1. **GitHub Releases** — Released alongside repository tags (recommended; see [Releases](../../releases))
2. **Train your own** — Follow the trainer/README.md guide to train from scratch

Model details (v1.0):
- 6 classes: Train, Person, Motorcycle, Car, Truck, Bicycle
- Trained on 22,295 images, 82 epochs (early stopped at epoch 32 best)
- Per-class performance: see [`docs/training_report.md`](docs/training_report.md)

---

## Acceptance Criteria — Status

| Criterion | Status |
|---|---|
| Interactive ROI drawing tool | ✅ `draw_roi.py` |
| Object dwelling ≥ 5s triggers alert within 1s | ✅ Verified in live test |
| 100% alert events persisted to database | ✅ EventStore (SQLite WAL) |
| 100% alerts produce recorded clip | ✅ ClipRecorder + LIFO shutdown fix |
| Continuous operation with auto-reconnect | ✅ VideoReader stream recovery |
| ≥ 25 FPS inference throughput | ✅ Measured 64 FPS on RTX 3060 |

---

## Documentation

| Document | Description |
|---|---|
| [`docs/project_design.md`](docs/project_design.md) | Full design specification (architecture, data strategy, training approach, extensibility) |
| [`docs/training_report.md`](docs/training_report.md) | Training pipeline build report with per-class metrics, epoch curves, and lessons learned |
| [`docs/poc_inference_report.md`](docs/poc_inference_report.md) | Inference system build report with module specs, 43-test suite results, and live test outcomes |
| [`trainer/README.md`](trainer/README.md) | Trainer usage guide |
| [`poc/README.md`](poc/README.md) | PoC usage guide |
| [`docs/original_plans/`](docs/original_plans/) | Original planning materials (one annotation guide retained as reference) |

---

## Inference Demo Stills

| Normal state | Alert state | User-drawn ROI overlay |
|---|---|---|
| ![Normal](assets/inference/normal_state_with_tracking.jpg) | ![Alert](assets/inference/alert_demo.jpg) | ![ROI](assets/inference/roi_overlay.jpg) |
| Multiple objects tracked, `[IN]` marker for objects inside ROI that haven't yet exceeded threshold. | Red flashing ROI, `!! DANGER` thick red box on the alerted object, top status bar shows alert state. | Trapezoid covers the no-stopping yellow grid and central barrier island. |

## Training Visualizations

| Metric curves | Normalized confusion matrix | Precision-Recall curve |
|---|---|---|
| ![Curves](assets/training/training_curves.png) | ![Matrix](assets/training/confusion_matrix.png) | ![PR](assets/training/precision_recall_curve.png) |

---

## Technology Stack

| Layer | Choice | Reason |
|---|---|---|
| Object detection | YOLOv8m (Ultralytics) | Real-time, anchor-free, transfer-learning friendly |
| Multi-object tracking | ByteTrack | Handles occlusion via two-stage matching, cross-frame ID consistency |
| Augmentation | Albumentations | Rich lighting/weather transforms, bbox-aware |
| Image I/O | OpenCV | Stream support, `pointPolygonTest` for ROI |
| Data validation | Pydantic v2 | Cross-module type safety |
| Web API | FastAPI + Uvicorn | Async-friendly, MJPEG streaming compatible |
| Storage | SQLite (WAL mode) | Zero-config, thread-safe with WAL |
| Env management | Conda (Miniforge) | conda-forge default channel (no Anaconda commercial TOS) |

---

## Roadmap

### Short-term (v1.x)
- Refine bbox edge clamping in DatasetPreparer (Albumentations strict validation issues)
- Web Dashboard WebSocket push for instant event notifications
- Clip retention policy (auto-cleanup of clips older than N days)

### Mid-term (v2)
- Multi-camera fusion (3D scene understanding from multiple viewpoints)
- Larger model (YOLOv8l or v8x for improved small-object detection)
- Bus as separate class (currently merged into Truck)

### Long-term (production)
- TensorRT engine export for edge deployment (Jetson Orin)
- Hardware integration (relay control of physical warning lights)
- Continuous online learning from deployment feedback

---

## License

This work is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](LICENSE).

- **Share / Adapt** allowed with appropriate attribution
- **Non-commercial use only**
- **ShareAlike**: derivatives must use the same license

See [`LICENSE`](LICENSE) for full terms.

---

## Acknowledgments

This PoC builds on the work of:

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Object detection framework
- [ByteTrack](https://github.com/ifzhang/ByteTrack) — Multi-object tracking
- [Albumentations](https://albumentations.ai/) — Image augmentation
- [Roboflow Universe](https://universe.roboflow.com/) — Open dataset sourcing
- [MakeSense.ai](https://www.makesense.ai/) — Browser-based annotation tool
