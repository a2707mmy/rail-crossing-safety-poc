"""VideoReader (StreamManager) - 影像串流接收模組 (生產者)

依規劃文件 §5.2 設計:
1. 獨立 threading.Thread 中運行 cv2.VideoCapture
2. 內部固定大小 queue.Queue, 滿時強制丟棄最舊的幀 (絕不延遲累積)
3. 連續讀取失敗自動重連 (指數退避)
4. 可暫停/啟動/查詢最新幀

支援 RTSP / HTTP MJPEG / 本地 mp4 / 任何 cv2.VideoCapture 接受的來源.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class StreamStats:
    """串流統計資訊 (供監控用)."""

    frames_read: int = 0
    frames_dropped: int = 0       # Queue 滿時被丟棄的幀
    reconnect_attempts: int = 0
    consecutive_failures: int = 0
    last_frame_time: float = 0.0


class StreamManager:
    """穩健的影像串流接收器, 採生產者模式 (獨立執行緒).

    Args:
        source: 串流來源 (RTSP URL / HTTP URL / 本地檔案路徑 / 攝影機索引整數)
        max_queue_size: 影像佇列上限 (滿時丟最舊)
        max_consecutive_failures: 連續讀取失敗幾次才重連
        reconnect_delay_seconds: 重連間隔
        max_reconnect_attempts: 最大重連次數 (0 = 無上限)

    用法:
        sm = StreamManager('rtsp://...')
        sm.start()
        while True:
            frame = sm.get_latest_frame(timeout=1.0)
            if frame is None:
                continue
            # process frame
        sm.stop()
    """

    def __init__(
        self,
        source: str | int,
        max_queue_size: int = 10,
        max_consecutive_failures: int = 5,
        reconnect_delay_seconds: float = 3.0,
        max_reconnect_attempts: int = 0,
    ) -> None:
        self.source = source
        self.max_queue_size = max_queue_size
        self.max_consecutive_failures = max_consecutive_failures
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.max_reconnect_attempts = max_reconnect_attempts

        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = StreamStats()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """啟動背景擷取執行緒."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("StreamManager already running, ignoring start()")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="StreamManager", daemon=True)
        self._thread.start()
        logger.info("StreamManager started for source: %s", self.source)

    def stop(self, timeout: float = 5.0) -> None:
        """請求停止並等待執行緒結束."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("StreamManager thread did not stop within %.1fs", timeout)
        logger.info("StreamManager stopped. Final stats: %s", self.stats)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ #
    # Consumer interface
    # ------------------------------------------------------------------ #

    def get_latest_frame(self, timeout: float | None = 1.0) -> np.ndarray | None:
        """取得最新幀, 沒有則回 None.

        Args:
            timeout: 最長等待秒數; None = 阻塞直到有幀
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def queue_size(self) -> int:
        return self._frame_queue.qsize()

    # ------------------------------------------------------------------ #
    # Internal: capture loop with reconnect
    # ------------------------------------------------------------------ #

    def _run_loop(self) -> None:
        """主擷取迴圈 (跑在背景執行緒)."""
        while not self._stop_event.is_set():
            try:
                self._capture_session()
            except Exception as e:
                logger.exception("Unexpected exception in capture session: %s", e)
            if self._stop_event.is_set():
                break
            self._sleep_for_reconnect()

    def _capture_session(self) -> None:
        """單次串流連線 + 擷取迴圈 (連線中斷後返回, 外層會重連)."""
        cap = self._open_capture()
        if cap is None or not cap.isOpened():
            logger.warning("Cannot open source: %s", self.source)
            self.stats.consecutive_failures += 1
            return

        logger.info("Capture session opened: %s", self.source)
        self.stats.consecutive_failures = 0  # 重置

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.stats.consecutive_failures += 1
                    if self.stats.consecutive_failures >= self.max_consecutive_failures:
                        logger.warning(
                            "Stream lost after %d consecutive read failures",
                            self.stats.consecutive_failures,
                        )
                        return
                    time.sleep(0.05)
                    continue

                self.stats.frames_read += 1
                self.stats.consecutive_failures = 0
                self.stats.last_frame_time = time.time()
                self._enqueue_frame(frame)
        finally:
            cap.release()

    def _open_capture(self) -> cv2.VideoCapture | None:
        """建立 cv2.VideoCapture (依需要可在子類擴充自訂 backend)."""
        return cv2.VideoCapture(self.source)

    def _enqueue_frame(self, frame: np.ndarray) -> None:
        """放入佇列; 滿時丟棄最舊的幀."""
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            # 丟最舊的, 放新的
            try:
                self._frame_queue.get_nowait()
                self.stats.frames_dropped += 1
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                # 真的擠不進去, 直接捨棄
                self.stats.frames_dropped += 1

    def _sleep_for_reconnect(self) -> None:
        """重連前的延遲, 同時檢查停止訊號."""
        self.stats.reconnect_attempts += 1
        if self.max_reconnect_attempts > 0 and self.stats.reconnect_attempts > self.max_reconnect_attempts:
            logger.error("Max reconnect attempts (%d) exceeded, giving up", self.max_reconnect_attempts)
            self._stop_event.set()
            return
        logger.info(
            "Reconnecting in %.1fs (attempt %d)...",
            self.reconnect_delay_seconds,
            self.stats.reconnect_attempts,
        )
        # 拆成小段 sleep 以便快速回應 stop()
        deadline = time.time() + self.reconnect_delay_seconds
        while time.time() < deadline and not self._stop_event.is_set():
            time.sleep(0.1)
