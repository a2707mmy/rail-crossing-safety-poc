"""capture_cctv.py - 自動從 CCTV 串流捕獲訓練資料用截圖

策略 (三層擇優):
    A. YOLO 智慧捕獲: 偵測到火車/行人/機車等目標物即存圖, 火車最優先
    B. 多元場景捕獲: 同一畫面含 3+ 種類別時存圖
    C. 定時 fallback: 每 N 分鐘無條件存一張

去重: 兩次存圖間有最小間隔, 避免連續相似畫面
斷線重連: 串流中斷時自動重試
斷點續傳: 重啟時掃描輸出資料夾, 從現有檔案數接續計數

使用範例:
    # 啟用環境
    . .\\activate.ps1

    # 預設 200 張封頂, 5 分鐘 fallback, 預覽關閉
    python scripts/capture_cctv.py --stream-url <YOUR_URL>

    # 自訂輸出位置 + 預覽視窗
    python scripts/capture_cctv.py --stream-url <URL> \\
        --output-dir D:\\rail_data_workspace\\taiwan_manual_raw \\
        --show-preview

    # 速跑測試 (10 張就停, 1 分鐘 fallback)
    python scripts/capture_cctv.py --stream-url <URL> --max-captures 10 --periodic-seconds 60
"""

from __future__ import annotations

import argparse
import csv
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2

# COCO 類別中我們關心的物件 (yolov8m.pt 預訓練)
COCO_CLASSES_OF_INTEREST: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",      # 最高優先!
    7: "truck",
}
TRAIN_COCO_ID = 6

logger = logging.getLogger("capture_cctv")


@dataclass
class CaptureConfig:
    stream_url: str
    output_dir: Path
    yolo_weights: Path
    filename_prefix: str = "kangchiao"

    max_captures: int = 200
    min_gap_seconds: float = 5.0           # 任何兩次存圖之間最小間隔
    multi_gap_seconds: float = 10.0        # 多元場景最小間隔
    single_gap_seconds: float = 20.0       # 單一物件最小間隔
    periodic_interval_seconds: float = 300.0  # 定時 fallback 間隔

    detection_interval_frames: int = 30    # 每 N 個 frame 跑一次 YOLO 推論 (~1s @ 30fps)
    confidence_threshold: float = 0.35

    reconnect_delay_seconds: float = 5.0
    reconnect_max_attempts: int = 10000    # 幾乎無限重連

    show_preview: bool = False
    log_csv: bool = True

    # 模式控制
    train_only: bool = False               # True 只存火車優先觸發的幀, 其他全跳過 (含 periodic)
    duration_minutes: float | None = None  # 達指定運行時長時自動停止 (None = 無時間上限)


class StreamLost(RuntimeError):
    """CCTV 串流中斷."""


class CCTVCapturer:
    def __init__(self, config: CaptureConfig) -> None:
        self.cfg = config
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        # 載入 YOLO
        from ultralytics import YOLO  # 延遲匯入, 啟動較快

        logger.info("Loading YOLO weights: %s", config.yolo_weights)
        self.model = YOLO(str(config.yolo_weights))

        # 斷點續傳: 算現有檔案
        existing = list(config.output_dir.glob(f"{config.filename_prefix}_*.jpg"))
        self.captured_count = len(existing)
        if self.captured_count > 0:
            logger.info("Resume: found %d existing captures in %s", self.captured_count, config.output_dir)

        self.last_save_time = 0.0
        self.last_periodic_time = time.time()
        self.last_train_time = 0.0

        # CSV log
        self.csv_path: Path | None = None
        if config.log_csv:
            self.csv_path = config.output_dir / "_capture_log.csv"
            if not self.csv_path.exists():
                with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        ["timestamp", "filename", "reason", "detected_classes", "num_objects"]
                    )

        self._stop_requested = False
        self._session_start_time: float | None = None

    def request_stop(self) -> None:
        self._stop_requested = True

    def _duration_exceeded(self) -> bool:
        """檢查運行時長是否已超過 duration_minutes 上限."""
        if self.cfg.duration_minutes is None or self._session_start_time is None:
            return False
        elapsed_min = (time.time() - self._session_start_time) / 60.0
        return elapsed_min >= self.cfg.duration_minutes

    def run(self) -> None:
        attempt = 0
        self._session_start_time = time.time()
        if self.cfg.train_only:
            logger.info("Mode: TRAIN-ONLY (skip periodic + non-train YOLO triggers)")
        if self.cfg.duration_minutes is not None:
            logger.info("Duration limit: %.1f minutes", self.cfg.duration_minutes)
        while not self._stop_requested and self.captured_count < self.cfg.max_captures and not self._duration_exceeded():
            try:
                self._capture_loop()
                # 正常結束 (達標)
                break
            except StreamLost:
                attempt += 1
                if attempt > self.cfg.reconnect_max_attempts:
                    logger.error("Max reconnect attempts exceeded, giving up.")
                    break
                logger.warning(
                    "Stream lost (attempt %d/%d), retrying in %.1fs...",
                    attempt,
                    self.cfg.reconnect_max_attempts,
                    self.cfg.reconnect_delay_seconds,
                )
                time.sleep(self.cfg.reconnect_delay_seconds)
            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt - graceful shutdown")
                break

        logger.info(
            "Done. Total captures this session + resumed = %d / %d",
            self.captured_count,
            self.cfg.max_captures,
        )

    def _capture_loop(self) -> None:
        logger.info("Opening stream: %s", self.cfg.stream_url)
        cap = cv2.VideoCapture(self.cfg.stream_url)
        if not cap.isOpened():
            raise StreamLost()

        logger.info("Stream opened OK. Starting capture loop.")
        frame_idx = 0
        last_status_print = time.time()

        try:
            while not self._stop_requested and self.captured_count < self.cfg.max_captures and not self._duration_exceeded():
                ret, frame = cap.read()
                if not ret:
                    raise StreamLost()
                frame_idx += 1
                now = time.time()

                # C 層: 定時 fallback (train_only 模式跳過)
                if not self.cfg.train_only and now - self.last_periodic_time >= self.cfg.periodic_interval_seconds:
                    if now - self.last_save_time >= self.cfg.min_gap_seconds:
                        self._save_frame(frame, reason="periodic", classes_seen=set())
                        self.last_periodic_time = now
                        self.last_save_time = now
                        continue

                # A/B 層: YOLO 智慧捕獲
                if frame_idx % self.cfg.detection_interval_frames != 0:
                    if self.cfg.show_preview:
                        cv2.imshow("CCTV preview", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            self._stop_requested = True
                    continue

                detected_classes = self._run_inference(frame)
                self._decide_and_save(frame, detected_classes, now)

                # 預覽 + 狀態列印
                if self.cfg.show_preview:
                    annotated = self._draw_status(frame, detected_classes)
                    cv2.imshow("CCTV preview", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._stop_requested = True

                if now - last_status_print >= 60:
                    logger.info(
                        "Status: captured=%d/%d, frame_idx=%d, last_seen=%s",
                        self.captured_count,
                        self.cfg.max_captures,
                        frame_idx,
                        sorted(detected_classes) or "[]",
                    )
                    last_status_print = now
        finally:
            cap.release()
            if self.cfg.show_preview:
                cv2.destroyAllWindows()

    def _run_inference(self, frame) -> set[int]:
        """跑一次 YOLO, 回傳偵測到的我們關心的類別 ID 集合."""
        try:
            results = self.model(
                frame,
                conf=self.cfg.confidence_threshold,
                verbose=False,
            )
        except Exception as e:
            logger.warning("YOLO inference failed: %s", e)
            return set()

        classes: set[int] = set()
        for res in results:
            if res.boxes is None:
                continue
            for cls_tensor in res.boxes.cls.cpu().tolist():
                cid = int(cls_tensor)
                if cid in COCO_CLASSES_OF_INTEREST:
                    classes.add(cid)
        return classes

    def _decide_and_save(self, frame, classes: set[int], now: float) -> None:
        if not classes:
            return
        if now - self.last_save_time < self.cfg.min_gap_seconds:
            return

        # A 層: 火車優先 - 沒有額外時間限制
        if TRAIN_COCO_ID in classes:
            self._save_frame(frame, reason="train_priority", classes_seen=classes)
            self.last_save_time = now
            self.last_train_time = now
            return

        # train_only 模式: 沒火車就不存
        if self.cfg.train_only:
            return

        # B 層: 多元場景 (3+ 種類)
        if len(classes) >= 3:
            if now - self.last_save_time >= self.cfg.multi_gap_seconds:
                self._save_frame(frame, reason="multi_class", classes_seen=classes)
                self.last_save_time = now
            return

        # 單一/雙類別: 更嚴格的間隔
        if now - self.last_save_time >= self.cfg.single_gap_seconds:
            tag = "single_class" if len(classes) == 1 else "dual_class"
            self._save_frame(frame, reason=tag, classes_seen=classes)
            self.last_save_time = now

    def _save_frame(self, frame, reason: str, classes_seen: set[int]) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if classes_seen:
            cls_str = "-".join(
                sorted(COCO_CLASSES_OF_INTEREST[c] for c in classes_seen)
            )
            filename = f"{self.cfg.filename_prefix}_{ts}_{reason}_{cls_str}.jpg"
        else:
            filename = f"{self.cfg.filename_prefix}_{ts}_{reason}.jpg"

        out_path = self.cfg.output_dir / filename
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.captured_count += 1

        logger.info(
            "[%d/%d] Saved: %s (reason=%s, classes=%s)",
            self.captured_count,
            self.cfg.max_captures,
            filename,
            reason,
            sorted(COCO_CLASSES_OF_INTEREST[c] for c in classes_seen) or "-",
        )

        if self.csv_path:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    filename,
                    reason,
                    ",".join(sorted(COCO_CLASSES_OF_INTEREST[c] for c in classes_seen)),
                    len(classes_seen),
                ])

    @staticmethod
    def _draw_status(frame, classes: set[int]):
        annotated = frame.copy()
        text = "Classes: " + (
            ", ".join(sorted(COCO_CLASSES_OF_INTEREST[c] for c in classes))
            if classes
            else "(none)"
        )
        cv2.putText(
            annotated,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return annotated


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).parent.parent.resolve()
    default_yolo = project_root / "models" / "pretrained" / "yolov8m.pt"
    default_out = Path("D:\\rail_data_workspace\\taiwan_manual_raw")

    p = argparse.ArgumentParser(description="Auto-capture CCTV frames for training data")
    p.add_argument("--stream-url", required=True, help="CCTV 串流 URL (HLS m3u8 / RTSP / MP4)")
    p.add_argument("--output-dir", type=Path, default=default_out)
    p.add_argument("--yolo-weights", type=Path, default=default_yolo)
    p.add_argument("--filename-prefix", default="kangchiao")
    p.add_argument("--max-captures", type=int, default=200)
    p.add_argument("--periodic-seconds", type=float, default=300.0)
    p.add_argument("--min-gap-seconds", type=float, default=5.0)
    p.add_argument("--detection-interval-frames", type=int, default=30)
    p.add_argument("--confidence", type=float, default=0.35)
    p.add_argument("--show-preview", action="store_true")
    p.add_argument("--train-only", action="store_true", help="只存火車優先觸發的幀, 跳過 periodic / 一般物件")
    p.add_argument("--duration-minutes", type=float, default=None, help="運行時長上限 (分鐘); 達到後自動停止")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    cfg = CaptureConfig(
        stream_url=args.stream_url,
        output_dir=args.output_dir,
        yolo_weights=args.yolo_weights,
        filename_prefix=args.filename_prefix,
        max_captures=args.max_captures,
        periodic_interval_seconds=args.periodic_seconds,
        min_gap_seconds=args.min_gap_seconds,
        detection_interval_frames=args.detection_interval_frames,
        confidence_threshold=args.confidence,
        show_preview=args.show_preview,
        train_only=args.train_only,
        duration_minutes=args.duration_minutes,
    )

    capturer = CCTVCapturer(cfg)

    def handle_sigint(sig, frame):
        logger.info("SIGINT received - finishing current frame and stopping")
        capturer.request_stop()

    signal.signal(signal.SIGINT, handle_sigint)

    capturer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
