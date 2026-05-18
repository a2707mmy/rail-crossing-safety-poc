# PoC — Inference System

> Real-time inference system that detects safety violations at railway level crossings. Connects to a CCTV stream, runs YOLO + ByteTrack inference, evaluates ROI dwell times, and dispatches alerts.

## Folder Structure

```
poc/
├── src/
│   ├── models.py              Shared Pydantic data models
│   ├── video_reader.py         Threaded stream reader with auto-reconnect
│   ├── detector.py             YOLO + ByteTrack inference engine
│   ├── safety_analyzer.py      ROI + presence timer + state machine
│   ├── alert_manager.py        Visual renderer + Observer dispatcher
│   ├── event_store.py          SQLite event persistence (extension)
│   ├── clip_recorder.py        Circular-buffer event recording (extension)
│   ├── web_dashboard.py        FastAPI + MJPEG live monitor (extension)
│   ├── draw_roi.py             Interactive ROI drawing tool
│   └── main.py                 Inference orchestrator
├── tests/                      7 test suites, 43 tests total
│   ├── test_video_reader.py
│   ├── test_detector.py
│   ├── test_safety_analyzer.py
│   ├── test_alert_manager.py
│   ├── test_event_store.py
│   ├── test_clip_recorder.py
│   └── test_web_dashboard.py
├── config/
│   ├── app_config.yaml         Main configuration
│   └── roi_config.json         Example ROI polygon
├── environment.yml             Conda env definition (rail_poc)
└── activate.ps1                PowerShell dot-source activator (Windows)
```

Runtime outputs are not in version control:

```
models/                       <- best_rail.pt from trainer/, or downloaded from Releases
records/clips/                <- ClipRecorder outputs
records/events.db             <- SQLite event database
logs/                         <- Application logs
```

---

## Setup

### 1. Create conda environment

```bash
conda env create -f environment.yml
conda activate rail_poc
```

On Windows with Controlled Folder Access blocking `conda init`:

```powershell
. .\activate.ps1
```

### 2. Provide the trained model

Either:

```bash
# Option A: copy from the trainer/ output
mkdir -p models
cp ../trainer/models/best_rail.pt models/

# Option B: download from GitHub Releases
# (See repo README for download link)
```

### 3. Edit `config/app_config.yaml`

Update at minimum:

```yaml
camera:
  source: "<your_cctv_url>"      # e.g. "rtsp://192.168.1.10:554/stream1"
                                  # or "https://traffic-domain/cctv.m3u8"
                                  # or "test_video.mp4" (local file)
```

### 4. Draw the safety zone polygon

The system needs to know which area on the camera view is the "danger zone" (where vehicles must not stop). Use the interactive tool:

```bash
python src/draw_roi.py --source <your_camera_url>
```

A window appears with the first captured frame. Left-click vertices clockwise (or counter-clockwise, it doesn't matter) tracing the no-stopping zone. Right-click or press Enter to finish. The polygon is saved to `config/roi_config.json`.

Controls:
- **Left-click** — add vertex
- **Right-click / Enter** — finish (requires ≥ 3 vertices)
- **`r`** — reset all vertices
- **`q`** — cancel without saving

---

## Run

```bash
python src/main.py
```

Once running:
- A cv2 window titled "RailCrossing PoC" displays the live annotated stream
- The web dashboard is available at `http://127.0.0.1:8000`
- Press **`q`** in the cv2 window for graceful shutdown
- Or Ctrl+C in the terminal

CLI options:

| Flag | Description |
|---|---|
| `--config <path>` | Use non-default config |
| `--source <URL>` | Override `camera.source` |
| `--headless` | Skip cv2.imshow window (server mode) |
| `--duration <sec>` | Auto-stop after N seconds (testing) |
| `--save-output <path>` | Save rendered frames to mp4 |

---

## Visual Rendering Legend

The cv2 window and `/stream` endpoint show:

| Element | Meaning |
|---|---|
| **Green semi-transparent ROI** | NORMAL state, no objects exceeding dwell threshold |
| **Red flashing ROI** | ALERT state, at least one object exceeded threshold |
| **Green thin bbox** | Object detected outside the ROI |
| **Yellow bbox + `[IN]` label** | Object inside ROI, still under threshold (timing) |
| **Red thick bbox + `!! DANGER` label** | Object exceeded threshold, alert fired |
| **Top status bar** | NORMAL/ALERT + inside/outside counts + timestamp |

Track IDs (`#nn`) and confidence scores (`0.xx`) appear next to class labels.

---

## Extensions Architecture

The inference loop publishes events and frames to subscribers via the `BaseNotifier` Observer interface. Three built-in subscribers are bundled:

### EventStore (`src/event_store.py`)
- SQLite with WAL mode
- One row per alert (timestamp, track_id, class, duration, bbox, clip_path)
- Queryable via `/api/events` or directly via sqlite3
- Crash-safe single-writer architecture

### ClipRecorder (`src/clip_recorder.py`)
- `collections.deque` ring buffer holds `pre_event_seconds * fps` frames
- On alert: writes ring buffer + continues for `post_event_seconds`
- Output: `records/clips/YYYY-MM-DD/HHMMSS_<class>_id<N>.mp4`
- Same-track deduplication (no overlapping clips)
- Optional `on_clip_done` callback links the clip path back to the database row

### WebDashboard (`src/web_dashboard.py`)
- FastAPI server in its own thread
- Endpoints:
  - `GET /` — HTML monitor page (polls events every 3s)
  - `GET /stream` — MJPEG live feed (works in `<img>` tag)
  - `GET /api/events?limit=N` — Recent events JSON
  - `GET /api/events/{id}/clip` — Stream the associated clip
  - `GET /api/health` — Health check
- No WebSocket; MJPEG over HTTP for browser compatibility

### Adding your own subscriber

Implement `BaseNotifier`:

```python
from src.alert_manager import BaseNotifier
from src.models import AlertEvent, AnalyzedState

class MyNotifier(BaseNotifier):
    def on_alert(self, event: AlertEvent) -> None:
        # Send to Slack, MQTT, webhook, line, ...
        ...
    def on_frame(self, frame, state: AnalyzedState) -> None:
        # Per-frame processing (optional, default no-op)
        ...
    def close(self) -> None:
        # Cleanup resources
        ...
```

Register in `main.py`:

```python
my_notifier = MyNotifier()
self.alert_manager.subscribe(my_notifier)
```

A skeleton `WebhookNotifier` is already provided in `alert_manager.py` as a starting point for HTTP webhook integration.

---

## Testing

Run the full test suite:

```bash
# All tests
for test in tests/test_*.py; do python "$test"; done

# Or individual
python tests/test_video_reader.py
python tests/test_detector.py
python tests/test_safety_analyzer.py
python tests/test_alert_manager.py
python tests/test_event_store.py
python tests/test_clip_recorder.py
python tests/test_web_dashboard.py
```

Tests are intentionally written as standalone scripts (not pytest) for direct invocation. Each test prints `[PASS] ...` lines and ends with `All <Module> tests PASSED`.

Some tests hit the real CCTV stream from the source documents (`test_video_reader.py`, `test_detector.py`) — if the URL is no longer live, expect those specific tests to fail; others will still pass.

---

## Configuration Reference

See `config/app_config.yaml`. Key sections:

### `safety`
```yaml
roi_path: config/roi_config.json
warning_threshold_seconds: 5.0       # Dwell time threshold
cleanup_threshold_seconds: 3.0       # OOM protection: drop stale tracks
```

### `recording`
```yaml
enabled: true
pre_event_seconds: 5                 # Buffer size for pre-event capture
post_event_seconds: 10               # Post-event recording duration
output_dir: records/clips
codec: mp4v
```

### `dashboard`
```yaml
enabled: true
host: 127.0.0.1                      # Set to 0.0.0.0 to expose on LAN
port: 8000
frame_jpeg_quality: 70
```

To disable any extension, set its `enabled: false`. The main loop continues without it.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `RegionOfInterest must have at least 3 vertices` | Run `python src/draw_roi.py` to create `roi_config.json` |
| `Pretrained weights not found` | Place `best_rail.pt` at the path in `config.app_config.yaml` `model.weights` |
| cv2 window doesn't show | Check `display.show_preview: true` and run without `--headless` |
| WebDashboard port already in use | Change `dashboard.port` in config |
| Lots of false-positive train detections on barriers | Use `draw_roi.py` to ensure the ROI does NOT include the central crossing barrier structure; train your model with more Taiwan/Asian rail crossing data |
| Stream disconnects, doesn't reconnect | Check `VideoReader.max_reconnect_attempts` in source (default 10000 = effectively unlimited) |

---

## Live Test Reference

A live test recorded in [`../docs/poc_inference_report.md`](../docs/poc_inference_report.md):

- 2 minutes of real CCTV input
- 1,096 frames processed, 4,537 detections
- 5 alerts triggered, 5 clips saved, 100% events linked to DB
- See sample renders in [`../assets/inference/`](../assets/inference/)
