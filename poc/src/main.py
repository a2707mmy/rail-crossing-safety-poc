"""main.py - RailCrossing_PoC 推論主程式

依規劃文件 §5.5 設計:
1. 讀取 app_config.yaml
2. 實例化 VideoReader (Producer Thread) + Detector + SafetyZoneAnalyzer + AlertManager
3. 啟動 Producer Thread, 主 Thread 為 Consumer
4. 主迴圈: 取幀 -> 推論 -> 分析 -> 渲染 -> 顯示/派發
5. 優雅關閉: Ctrl+C 或 'q' -> 停 Producer -> 清空 queue -> 關閉視窗

擴充模組 (ClipRecorder/EventStore/WebDashboard) 在後續迭代中加入,
透過 AlertManager.subscribe() 接入.

用法:
    python src/main.py
    python src/main.py --config config/app_config.yaml
    python src/main.py --source <URL>                       # 覆寫 config 中的串流
    python src/main.py --headless                           # 不開 cv2 視窗
    python src/main.py --duration 60                        # 運行 60 秒自動結束 (測試用)
    python src/main.py --save-output runs/output.mp4        # 將渲染結果寫成 mp4
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

# 讓 `python src/main.py` 也能找到 src package (專案根加入 sys.path)
_THIS_DIR = Path(__file__).parent.resolve()
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import yaml

from src.alert_manager import AlertManager
from src.clip_recorder import ClipRecorder
from src.detector import InferenceEngine
from src.event_store import EventStore
from src.models import AnalyzedState
from src.safety_analyzer import RegionOfInterest, SafetyZoneAnalyzer
from src.video_reader import StreamManager
from src.web_dashboard import WebDashboard


PROJECT_ROOT = Path(__file__).parent.parent.resolve()
logger = logging.getLogger("main")


# ====================================================================== #
# Configuration loading
# ====================================================================== #

def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_path(value: str | Path) -> Path:
    """相對路徑相對 PROJECT_ROOT 解析, 絕對路徑直接用."""
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def setup_logging(level: str, log_file: Path | None, rotation_mb: int = 50, backup: int = 5) -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            log_file, maxBytes=rotation_mb * 1024 * 1024, backupCount=backup, encoding="utf-8",
        ))
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


# ====================================================================== #
# Cross-platform JPEG write (Windows ANSI fopen 對中文路徑問題的繞道)
# ====================================================================== #

def safe_imwrite_jpeg(path: Path, img: np.ndarray, quality: int = 90) -> bool:
    """cv2.imwrite 對非 ASCII 路徑有問題, 用 imencode + write_bytes 繞過."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return True


# ====================================================================== #
# Main orchestration
# ====================================================================== #

class PoCRunner:
    """整合所有模組的主控制器."""

    def __init__(self, config: dict[str, Any], overrides: dict[str, Any]) -> None:
        self.config = config
        self.overrides = overrides
        self._stop = False

        self.stream: StreamManager | None = None
        self.detector: InferenceEngine | None = None
        self.analyzer: SafetyZoneAnalyzer | None = None
        self.alert_manager: AlertManager | None = None
        self.video_writer: cv2.VideoWriter | None = None
        # 延伸功能訂閱者 (可選)
        self.event_store: EventStore | None = None
        self.clip_recorder: ClipRecorder | None = None
        self.web_dashboard: WebDashboard | None = None

        # 統計
        self.frames_processed = 0
        self.detections_total = 0
        self.alerts_emitted = 0

    def request_stop(self) -> None:
        self._stop = True
        logger.info("Stop requested")

    def setup(self) -> None:
        """初始化所有模組."""
        cam_cfg = self.config["camera"]
        model_cfg = self.config["model"]
        safety_cfg = self.config["safety"]

        # CLI 覆寫
        source = self.overrides.get("source") or cam_cfg["source"]
        camera_id = cam_cfg.get("camera_id", "default")

        # 1. VideoReader
        max_queue = self.config.get("queue", {}).get("max_frames", 10)
        self.stream = StreamManager(
            source=source,
            max_queue_size=max_queue,
            max_consecutive_failures=5,
            reconnect_delay_seconds=3.0,
        )
        logger.info("VideoReader configured for: %s", source)

        # 2. Detector
        weights_path = resolve_path(model_cfg["weights"])
        self.detector = InferenceEngine(
            weights_path=weights_path,
            device=model_cfg.get("device", "cuda"),
            conf_threshold=model_cfg.get("conf_threshold", 0.25),
            iou_threshold=model_cfg.get("iou_threshold", 0.45),
            imgsz=model_cfg.get("imgsz", 640),
        )
        logger.info("Detector loaded weights: %s", weights_path)

        # 3. ROI + SafetyZoneAnalyzer
        roi_path = resolve_path(safety_cfg["roi_path"])
        if not roi_path.exists():
            raise FileNotFoundError(
                f"ROI config not found: {roi_path}\n"
                f"Run: python src/draw_roi.py --source <URL> first"
            )
        roi = RegionOfInterest.from_json(roi_path)
        logger.info("ROI loaded: %s", roi)

        self.analyzer = SafetyZoneAnalyzer(
            roi=roi,
            warning_threshold_seconds=safety_cfg.get("warning_threshold_seconds", 5.0),
            cleanup_threshold_seconds=safety_cfg.get("cleanup_threshold_seconds", 3.0),
            use_chassis_point=self.config.get("use_chassis_point", True),
        )

        # 4. AlertManager
        self.alert_manager = AlertManager()

        # 5. 延伸功能 (依 config 啟用; 透過 Observer 模式接入 AlertManager)
        self._setup_extensions(camera_id)

        # 6. 可選: 寫出影片 (供事後檢視)
        if self.overrides.get("save_output"):
            self._init_video_writer(self.overrides["save_output"])

    def _setup_extensions(self, camera_id: str) -> None:
        """依 config 旗標啟用延伸功能訂閱者."""
        assert self.alert_manager is not None

        # EventStore (SQLite 落地)
        ev_cfg = self.config.get("events", {})
        if ev_cfg.get("enabled", False):
            self.event_store = EventStore(
                db_path=resolve_path(ev_cfg["db_path"]),
                camera_id=camera_id,
            )
            self.alert_manager.subscribe(self.event_store)

        # ClipRecorder (事件前後片段)
        rec_cfg = self.config.get("recording", {})
        if rec_cfg.get("enabled", False):
            # 完成剪輯時自動更新 EventStore 的 clip_path
            def _on_clip_done(track_id: int, path: Path) -> None:
                if self.event_store is None:
                    return
                # 找最近一筆同 track 的 event 更新
                recent = self.event_store.query_recent(limit=20)
                for ev in recent:
                    if ev.track_id == track_id and ev.clip_path is None:
                        self.event_store.update_clip_path(ev.id, path)
                        logger.info("Linked clip to event %d: %s", ev.id, path.name)
                        break

            self.clip_recorder = ClipRecorder(
                output_dir=resolve_path(rec_cfg["output_dir"]),
                pre_event_seconds=rec_cfg.get("pre_event_seconds", 5.0),
                post_event_seconds=rec_cfg.get("post_event_seconds", 10.0),
                fps=self.config.get("camera", {}).get("fps_target", 10),
                codec=rec_cfg.get("codec", "mp4v"),
                on_clip_done=_on_clip_done if self.event_store else None,
            )
            self.alert_manager.subscribe(self.clip_recorder)

        # WebDashboard
        dash_cfg = self.config.get("dashboard", {})
        if dash_cfg.get("enabled", False):
            if self.event_store is None:
                logger.warning("WebDashboard enabled but EventStore not enabled - dashboard will be empty")
                # 建一個臨時記憶體 EventStore 給 dashboard 用
                temp_db = resolve_path("D:/rail_poc/records/temp_dashboard.db")
                self.event_store = EventStore(db_path=temp_db, camera_id=camera_id)
            self.web_dashboard = WebDashboard(
                event_store=self.event_store,
                host=dash_cfg.get("host", "127.0.0.1"),
                port=dash_cfg.get("port", 8000),
                jpeg_quality=dash_cfg.get("frame_jpeg_quality", 70),
            )
            self.web_dashboard.start()
            self.alert_manager.subscribe(self.web_dashboard)
            logger.info("Dashboard URL: http://%s:%d/", dash_cfg.get("host", "127.0.0.1"),
                        dash_cfg.get("port", 8000))

    def _init_video_writer(self, out_path_str: str) -> None:
        """延遲到第一幀才知道 frame size, 這裡只儲存路徑."""
        self._save_output_path = resolve_path(out_path_str)
        logger.info("Will save rendered output to: %s", self._save_output_path)

    def _open_video_writer_for_frame(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        out_path = self._save_output_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # 估算 FPS: 影片源不一定有 fps 屬性, 用 10 為合理預設 (CCTV 約 8 fps)
        fps = self.config["camera"].get("fps_target", 10)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        logger.info("VideoWriter opened: %s (size=%dx%d, fps=%d)", out_path, w, h, fps)

    def run(self) -> int:
        """主迴圈."""
        assert self.stream and self.detector and self.analyzer and self.alert_manager

        show_preview = (not self.overrides.get("headless", False)
                        and self.config.get("display", {}).get("show_preview", True))
        duration_limit = self.overrides.get("duration")  # None 或秒數

        self.stream.start()
        deadline = time.time() + duration_limit if duration_limit else None
        last_status_log = time.time()

        try:
            while not self._stop:
                if deadline and time.time() >= deadline:
                    logger.info("Duration limit reached, stopping")
                    break

                frame = self.stream.get_latest_frame(timeout=1.0)
                if frame is None:
                    continue

                # 推論
                detections = self.detector.process_frame(frame)
                self.detections_total += len(detections)

                # 分析
                state = self.analyzer.update(detections)

                # 渲染
                rendered = self.alert_manager.draw_overlay(frame, self.analyzer.roi, state)

                # 派發給訂閱者 (現階段無訂閱者)
                if state.new_alert_events:
                    self.alerts_emitted += len(state.new_alert_events)
                    self.alert_manager.publish_events(state.new_alert_events)
                self.alert_manager.publish_frame(rendered, state)

                # 可選: 寫入影片
                if self.video_writer is None and self.overrides.get("save_output"):
                    self._open_video_writer_for_frame(rendered)
                if self.video_writer is not None:
                    self.video_writer.write(rendered)

                # 可選: 顯示視窗
                if show_preview:
                    cv2.imshow("RailCrossing PoC", rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        self._stop = True

                self.frames_processed += 1

                # 每 30 秒印一次狀態
                if time.time() - last_status_log >= 30:
                    logger.info(
                        "Status: frames=%d, detections=%d, alerts=%d, queue=%d",
                        self.frames_processed, self.detections_total,
                        self.alerts_emitted, self.stream.queue_size(),
                    )
                    last_status_log = time.time()
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt - graceful shutdown")
        finally:
            self.shutdown()

        return 0

    def shutdown(self) -> None:
        """優雅關閉所有資源."""
        logger.info("Shutting down...")
        if self.stream:
            self.stream.stop()
        if self.alert_manager:
            self.alert_manager.shutdown()
        if self.video_writer:
            self.video_writer.release()
            logger.info("Video writer closed")
        cv2.destroyAllWindows()
        logger.info(
            "Final stats: frames=%d, total_detections=%d, alerts_emitted=%d",
            self.frames_processed, self.detections_total, self.alerts_emitted,
        )


# ====================================================================== #
# CLI
# ====================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RailCrossing PoC inference main entry")
    p.add_argument("--config", type=Path,
                   default=PROJECT_ROOT / "config" / "app_config.yaml")
    p.add_argument("--source", help="覆寫 config 中的串流 URL / 影片路徑")
    p.add_argument("--headless", action="store_true", help="不開 cv2.imshow 視窗")
    p.add_argument("--duration", type=float, help="運行多少秒後自動停止 (測試用)")
    p.add_argument("--save-output", help="將渲染結果寫成 mp4")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    log_file = resolve_path(log_cfg["file"]) if log_cfg.get("file") else None
    setup_logging(
        log_cfg.get("level", "INFO"),
        log_file,
        rotation_mb=log_cfg.get("rotation_mb", 50),
        backup=log_cfg.get("backup_count", 5),
    )

    logger.info("=== RailCrossing PoC started ===")
    logger.info("Config: %s", args.config)

    overrides = {
        "source": args.source,
        "headless": args.headless,
        "duration": args.duration,
        "save_output": args.save_output,
    }

    runner = PoCRunner(config, overrides)

    def on_sigint(sig, frame):
        runner.request_stop()
    signal.signal(signal.SIGINT, on_sigint)

    try:
        runner.setup()
    except FileNotFoundError as e:
        logger.error("Setup failed: %s", e)
        return 2

    return runner.run()


if __name__ == "__main__":
    sys.exit(main())
