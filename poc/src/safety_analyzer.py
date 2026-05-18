"""SafetyZoneAnalyzer - 核心安全邏輯模組

依規劃文件 §5.2 設計:
1. RegionOfInterest - 多邊形警戒區封裝, 提供 cv2.pointPolygonTest 入侵判定
2. PresenceTimer - 狀態機, 維護每個 track_id 在 ROI 內的停留時間
3. 對外暴露 SafetyZoneAnalyzer.update() 接收 DetectionResult[], 回傳 AnalyzedState

關鍵設計 (依計畫書 4.6 節):
- 用「底盤中心點」(bbox x 中央 + y 最大值) 判定入侵
- 停留 WARNING_THRESHOLD (預設 5s) 後標為 Danger
- 防 OOM: track_id 超過 CLEANUP_THRESHOLD (預設 3s) 未更新就從狀態機刪除
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.models import (
    AlertEvent,
    AnalyzedState,
    DetectionResult,
    ObjectStatus,
    TrackingState,
)


logger = logging.getLogger(__name__)


# ====================================================================== #
# RegionOfInterest
# ====================================================================== #

class RegionOfInterest:
    """多邊形警戒區封裝, 提供高效 point-in-polygon 判定.

    可從 JSON 載入 (draw_roi.py 產出格式), 或直接傳入頂點建構.
    """

    def __init__(self, vertices: list[tuple[float, float]],
                 frame_width: int | None = None,
                 frame_height: int | None = None,
                 source_label: str = "") -> None:
        if len(vertices) < 3:
            raise ValueError(f"ROI must have at least 3 vertices, got {len(vertices)}")
        self.vertices = [(float(x), float(y)) for x, y in vertices]
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.source_label = source_label
        # 轉為 cv2 需要的格式
        self._polygon = np.array(vertices, dtype=np.int32).reshape((-1, 1, 2))

    @classmethod
    def from_json(cls, path: Path | str) -> "RegionOfInterest":
        """從 draw_roi.py 產出的 JSON 載入."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"ROI config not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            vertices=[tuple(v) for v in data["vertices"]],
            frame_width=data.get("frame_width"),
            frame_height=data.get("frame_height"),
            source_label=data.get("source_label", ""),
        )

    def contains(self, point: tuple[float, float]) -> bool:
        """判斷一個座標點是否在多邊形內 (含邊界)."""
        x, y = point
        # cv2.pointPolygonTest 回傳: 正值=內, 0=邊界, 負值=外
        result = cv2.pointPolygonTest(self._polygon, (float(x), float(y)), measureDist=False)
        return result >= 0

    def vertices_np(self) -> np.ndarray:
        """供 AlertManager 等模組繪製用的頂點陣列."""
        return np.array(self.vertices, dtype=np.int32)

    def __repr__(self) -> str:
        return f"<ROI {len(self.vertices)} vertices, frame={self.frame_width}x{self.frame_height}>"


# ====================================================================== #
# PresenceTimer (狀態機核心)
# ====================================================================== #

class PresenceTimer:
    """維護每個 track_id 在 ROI 內的停留狀態.

    狀態流轉:
        (未追蹤) -> INSIDE_SAFE (剛進入)
        INSIDE_SAFE -> INSIDE_DANGER (停留 ≥ warning_threshold)
        任何狀態 -> OUTSIDE (離開 ROI) 或從字典移除 (超過 cleanup_threshold 未更新)
    """

    def __init__(self,
                 warning_threshold_seconds: float = 5.0,
                 cleanup_threshold_seconds: float = 3.0) -> None:
        self.warning_threshold = warning_threshold_seconds
        self.cleanup_threshold = cleanup_threshold_seconds
        self._tracking_states: dict[int, TrackingState] = {}

    def update_with_detections(
        self,
        roi_inside_detections: list[DetectionResult],
        now: float | None = None,
    ) -> tuple[list[AlertEvent], dict[int, ObjectStatus]]:
        """以本幀偵測結果更新狀態機.

        Args:
            roi_inside_detections: 已經判定為在 ROI 內的物件
            now: 用於測試的固定時間戳; 預設 time.time()

        Returns:
            new_alert_events: 本幀「首次」轉為 Danger 的事件 (不會重複發送)
            status_by_track_id: 每個 track_id 的當前狀態 (給渲染用)
        """
        if now is None:
            now = time.time()

        new_events: list[AlertEvent] = []
        status_map: dict[int, ObjectStatus] = {}

        for det in roi_inside_detections:
            if det.track_id < 0:
                # 未被 ByteTrack 追蹤的偵測 (例如新物件第一幀) 直接視為 SAFE, 不計時
                status_map[det.track_id] = ObjectStatus.INSIDE_SAFE
                continue

            state = self._tracking_states.get(det.track_id)
            if state is None:
                # 新進入
                state = TrackingState(
                    track_id=det.track_id,
                    first_seen_inside=now,
                    last_seen=now,
                    status=ObjectStatus.INSIDE_SAFE,
                    danger_event_emitted=False,
                )
                self._tracking_states[det.track_id] = state
            else:
                state.last_seen = now

            duration = now - state.first_seen_inside

            if duration >= self.warning_threshold:
                state.status = ObjectStatus.INSIDE_DANGER
                if not state.danger_event_emitted:
                    # 首次超過閾值, 發送事件
                    new_events.append(AlertEvent(
                        timestamp=datetime.now(),
                        track_id=det.track_id,
                        class_id=det.class_id,
                        class_name=det.class_name,
                        duration_seconds=duration,
                        bbox=det.bbox,
                    ))
                    state.danger_event_emitted = True
                    logger.info(
                        "ALERT: %s (ID:%d) blocked safety zone for %.1fs",
                        det.class_name, det.track_id, duration,
                    )
            else:
                state.status = ObjectStatus.INSIDE_SAFE

            status_map[det.track_id] = state.status

        return new_events, status_map

    def cleanup_stale(self, now: float | None = None) -> int:
        """移除超過 cleanup_threshold 未更新的 track_id (防 OOM).

        Returns:
            清除的數量
        """
        if now is None:
            now = time.time()
        stale_ids = [
            tid for tid, state in self._tracking_states.items()
            if (now - state.last_seen) > self.cleanup_threshold
        ]
        for tid in stale_ids:
            del self._tracking_states[tid]
        if stale_ids:
            logger.debug("Cleaned up %d stale tracks: %s", len(stale_ids), stale_ids[:5])
        return len(stale_ids)

    def get_state(self, track_id: int) -> TrackingState | None:
        return self._tracking_states.get(track_id)

    def state_count(self) -> int:
        return len(self._tracking_states)


# ====================================================================== #
# SafetyZoneAnalyzer (對外介面)
# ====================================================================== #

class SafetyZoneAnalyzer:
    """整合 ROI + PresenceTimer, 提供單一 update() 介面給主迴圈呼叫.

    Args:
        roi: RegionOfInterest 實例
        warning_threshold_seconds: 停留多久轉 Danger
        cleanup_threshold_seconds: 多久未見就清除狀態
        use_chassis_point: True 用底盤中心點 (計畫書建議), False 用 bbox 幾何中心
    """

    def __init__(
        self,
        roi: RegionOfInterest,
        warning_threshold_seconds: float = 5.0,
        cleanup_threshold_seconds: float = 3.0,
        use_chassis_point: bool = True,
    ) -> None:
        self.roi = roi
        self.use_chassis_point = use_chassis_point
        self.timer = PresenceTimer(
            warning_threshold_seconds=warning_threshold_seconds,
            cleanup_threshold_seconds=cleanup_threshold_seconds,
        )

    def update(
        self,
        detections: list[DetectionResult],
        now: float | None = None,
    ) -> AnalyzedState:
        """處理一幀偵測結果, 回傳分析狀態."""
        if now is None:
            now = time.time()

        # 1. 切分: ROI 內 vs ROI 外
        inside: list[DetectionResult] = []
        outside: list[DetectionResult] = []
        for det in detections:
            pt = det.chassis_point() if self.use_chassis_point else det.center_point()
            if self.roi.contains(pt):
                inside.append(det)
            else:
                outside.append(det)

        # 2. 更新狀態機
        new_events, status_map = self.timer.update_with_detections(inside, now=now)

        # 3. 清理過期 track (防 OOM)
        self.timer.cleanup_stale(now=now)

        # 4. 分類成 danger / safe (給 AlertManager 渲染用)
        danger: list[DetectionResult] = []
        safe: list[DetectionResult] = []
        for det in inside:
            status = status_map.get(det.track_id, ObjectStatus.INSIDE_SAFE)
            if status == ObjectStatus.INSIDE_DANGER:
                danger.append(det)
            else:
                safe.append(det)

        return AnalyzedState(
            danger_detections=danger,
            safe_detections=safe,
            outside_detections=outside,
            alert_active=len(danger) > 0,
            new_alert_events=new_events,
        )
