"""ClipRecorder - 警報事件前後片段錄影

依規劃文件 §5.3 設計:
- 環狀緩衝 (collections.deque) 保留最近 N 幀
- on_alert 觸發後: 寫入緩衝幀 + 持續寫入 M 秒
- 檔名: clips/YYYY-MM-DD/HHMMSS_<class>_<track_id>.mp4
- 防止同一 track_id 重複開新檔
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.alert_manager import BaseNotifier
from src.models import AlertEvent, AnalyzedState


logger = logging.getLogger(__name__)


class ActiveRecording:
    """單一進行中的錄影 session."""

    def __init__(
        self,
        writer: cv2.VideoWriter,
        path: Path,
        track_id: int,
        end_time: float,
        event_callback=None,
    ) -> None:
        self.writer = writer
        self.path = path
        self.track_id = track_id
        self.end_time = end_time
        self.frame_count = 0
        self.event_callback = event_callback  # 完成後通知 (例如 update EventStore.clip_path)


class ClipRecorder(BaseNotifier):
    """事件觸發前後片段錄影器.

    Args:
        output_dir: 剪輯輸出根目錄 (子目錄按日期分組)
        pre_event_seconds: 事件前要保留幾秒 (環狀緩衝大小)
        post_event_seconds: 事件後繼續錄幾秒
        fps: 輸出影片 FPS (建議與來源接近; CCTV 約 8-10 FPS, 預設 10)
        codec: VideoWriter fourcc (mp4v 為相容性最佳)
        on_clip_done: 可選 callback(track_id: int, path: Path), 在剪輯完成時呼叫

    用法:
        recorder = ClipRecorder('records/clips')
        alert_manager.subscribe(recorder)
    """

    def __init__(
        self,
        output_dir: Path | str,
        pre_event_seconds: float = 5.0,
        post_event_seconds: float = 10.0,
        fps: float = 10.0,
        codec: str = "mp4v",
        on_clip_done=None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pre_event_seconds = pre_event_seconds
        self.post_event_seconds = post_event_seconds
        self.fps = fps
        self.codec = codec
        self.on_clip_done = on_clip_done

        buffer_len = max(int(pre_event_seconds * fps), 1)
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=buffer_len)
        self._active: dict[int, ActiveRecording] = {}   # track_id -> recording
        self._pending: list[AlertEvent] = []             # 待轉為 active (下一個 on_frame)
        self._lock = threading.Lock()

        logger.info(
            "ClipRecorder: pre=%.1fs (%d frames buffer), post=%.1fs, fps=%.1f, out=%s",
            pre_event_seconds, buffer_len, post_event_seconds, fps, self.output_dir,
        )

    # ------------------------------------------------------------------ #
    # BaseNotifier 介面
    # ------------------------------------------------------------------ #

    def on_alert(self, event: AlertEvent) -> None:
        """記錄為 pending, 下一個 on_frame 才會真正開啟 VideoWriter
        (因為 on_alert 觸發時 ClipRecorder 還沒拿到當前幀)."""
        with self._lock:
            # 同 track 已在錄影中 -> 略過 (防止重複開檔)
            if event.track_id in self._active:
                logger.debug("Ignoring duplicate alert for active track %d", event.track_id)
                return
            self._pending.append(event)

    def on_frame(self, frame: np.ndarray, state: AnalyzedState) -> None:
        """加入環狀緩衝; 處理 pending 與 active."""
        with self._lock:
            self._frame_buffer.append(frame.copy())
            now = time.time()

            # 1. Start pending recordings
            if self._pending:
                # 取一個快照避免迴圈中修改
                pending_snap = list(self._pending)
                self._pending.clear()
                for event in pending_snap:
                    self._start_recording(event, frame, now)

            # 2. Write current frame to all active recordings
            for tid, rec in list(self._active.items()):
                try:
                    rec.writer.write(frame)
                    rec.frame_count += 1
                except Exception as e:
                    logger.exception("Write failed for track %d: %s", tid, e)

                # 3. Close finished recordings
                if now >= rec.end_time:
                    self._finalize_recording(tid)

    def close(self) -> None:
        """關閉所有進行中的錄影."""
        with self._lock:
            for tid in list(self._active.keys()):
                self._finalize_recording(tid)

    # ------------------------------------------------------------------ #
    # 內部
    # ------------------------------------------------------------------ #

    def _start_recording(self, event: AlertEvent, current_frame: np.ndarray, now: float) -> None:
        h, w = current_frame.shape[:2]
        date_folder = self.output_dir / event.timestamp.strftime("%Y-%m-%d")
        date_folder.mkdir(parents=True, exist_ok=True)
        fname = f"{event.timestamp.strftime('%H%M%S')}_{event.class_name}_id{event.track_id}.mp4"
        out_path = date_folder / fname

        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, self.fps, (w, h))
        if not writer.isOpened():
            logger.error("Failed to open VideoWriter for %s", out_path)
            return

        # 寫入 pre-event 緩衝幀 (舊 → 新)
        for buf_frame in self._frame_buffer:
            writer.write(buf_frame)

        rec = ActiveRecording(
            writer=writer,
            path=out_path,
            track_id=event.track_id,
            end_time=now + self.post_event_seconds,
        )
        self._active[event.track_id] = rec
        logger.info(
            "Clip recording started: %s (pre-buffer=%d frames, post=%.1fs)",
            out_path.name, len(self._frame_buffer), self.post_event_seconds,
        )

    def _finalize_recording(self, track_id: int) -> None:
        rec = self._active.pop(track_id, None)
        if rec is None:
            return
        try:
            rec.writer.release()
            logger.info(
                "Clip saved: %s (%d frames, %.1f sec)",
                rec.path.name, rec.frame_count, rec.frame_count / self.fps,
            )
            if self.on_clip_done:
                try:
                    self.on_clip_done(track_id, rec.path)
                except Exception as e:
                    logger.exception("on_clip_done callback failed: %s", e)
        except Exception as e:
            logger.exception("Error finalizing clip for track %d: %s", track_id, e)

    # ------------------------------------------------------------------ #
    # Debug / inspection
    # ------------------------------------------------------------------ #

    def active_count(self) -> int:
        return len(self._active)

    def buffer_size(self) -> int:
        return len(self._frame_buffer)
