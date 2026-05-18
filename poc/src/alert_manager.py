"""AlertManager - 警報視覺化 + 事件派發模組

依規劃文件 §5.2 設計:
1. draw_overlay() 將分析結果渲染到影像上
   - 正常: 綠色半透明 ROI
   - 警報: 紅色閃爍 ROI + 危險物件紅框 + 停留秒數
2. 採 Observer 模式: 訂閱者 (EventStoreNotifier / ClipRecorderNotifier / WebDashboardNotifier)
   實作 BaseNotifier 介面接收 AlertEvent
3. 預留 WebhookNotifier (未來串接行控中心 API / 設備連動)
"""

from __future__ import annotations

import abc
import logging
import time
from typing import Protocol

import cv2
import numpy as np

from src.models import AlertEvent, AnalyzedState, DetectionResult
from src.safety_analyzer import RegionOfInterest


logger = logging.getLogger(__name__)


# ====================================================================== #
# Notifier 介面 + 內建子類
# ====================================================================== #

class BaseNotifier(abc.ABC):
    """所有 AlertEvent 訂閱者必須實作的介面."""

    @abc.abstractmethod
    def on_alert(self, event: AlertEvent) -> None:
        """收到新警報事件時呼叫. 必須是執行緒安全或回呼快速."""
        ...

    def on_frame(self, frame: np.ndarray, state: AnalyzedState) -> None:
        """每幀回呼 (預設不做事). 給 ClipRecorder / WebDashboard 等需要每幀資料的子類使用."""
        return None

    def close(self) -> None:
        """資源清理 (檔案、DB connection 等). 預設不做事."""
        return None


class WebhookNotifier(BaseNotifier):
    """預留: 未來串接台鐵行控中心 API / 平交道實體告警設備連動.

    可繼承此類實作 HTTP POST / Modbus / MQTT 等通訊協定.
    """

    def __init__(self, url: str = "") -> None:
        self.url = url
        logger.info("WebhookNotifier initialized (placeholder, no-op)")

    def on_alert(self, event: AlertEvent) -> None:
        logger.debug("WebhookNotifier: would POST to %s with event: %s", self.url, event.track_id)


# ====================================================================== #
# AlertManager
# ====================================================================== #

class AlertManager:
    """渲染器 + 事件派發中心."""

    # ROI 填充透明度
    ROI_ALPHA = 0.3
    # 警報閃爍週期 (秒)
    FLASH_PERIOD_SECONDS = 0.6

    # 顏色定義 (BGR for OpenCV)
    COLOR_ROI_SAFE = (0, 220, 0)        # 綠
    COLOR_ROI_ALERT_A = (0, 0, 220)     # 紅 (閃爍週期 A)
    COLOR_ROI_ALERT_B = (0, 80, 200)    # 暗紅 (閃爍週期 B)

    COLOR_DANGER_BOX = (0, 0, 255)      # 鮮紅
    COLOR_SAFE_BOX = (0, 220, 220)      # 黃 (在 ROI 內但未到閾值)
    COLOR_OUTSIDE_BOX = (0, 220, 0)     # 綠

    COLOR_TEXT_BG = (0, 0, 0)
    COLOR_TEXT_WHITE = (255, 255, 255)
    COLOR_TEXT_ALERT = (0, 0, 255)

    def __init__(self) -> None:
        self._notifiers: list[BaseNotifier] = []

    # ------------------------------------------------------------------ #
    # Observer pattern
    # ------------------------------------------------------------------ #

    def subscribe(self, notifier: BaseNotifier) -> None:
        if not isinstance(notifier, BaseNotifier):
            raise TypeError(f"Notifier must inherit BaseNotifier, got {type(notifier)}")
        self._notifiers.append(notifier)
        logger.info("Subscribed notifier: %s", type(notifier).__name__)

    def publish_events(self, events: list[AlertEvent]) -> None:
        """將新事件派發給所有訂閱者. 單一訂閱者失敗不影響其他."""
        for event in events:
            for n in self._notifiers:
                try:
                    n.on_alert(event)
                except Exception as e:
                    logger.exception(
                        "Notifier %s.on_alert failed for event track_id=%d: %s",
                        type(n).__name__, event.track_id, e,
                    )

    def publish_frame(self, frame: np.ndarray, state: AnalyzedState) -> None:
        """將每幀資料派發給訂閱者 (ClipRecorder 需要環狀緩衝、WebDashboard 需要推流)."""
        for n in self._notifiers:
            try:
                n.on_frame(frame, state)
            except Exception as e:
                logger.exception("Notifier %s.on_frame failed: %s", type(n).__name__, e)

    def shutdown(self) -> None:
        """關閉所有訂閱者資源, LIFO 順序 (後訂閱者先關).

        理由: 後訂閱者通常依賴先訂閱者 (例: ClipRecorder 完成時要更新 EventStore),
        所以後訂閱者必須先結束才能讓前訂閱者安全關閉.
        """
        for n in reversed(self._notifiers):
            try:
                n.close()
            except Exception as e:
                logger.exception("Notifier %s.close failed: %s", type(n).__name__, e)

    # ------------------------------------------------------------------ #
    # Visual rendering
    # ------------------------------------------------------------------ #

    def draw_overlay(
        self,
        frame: np.ndarray,
        roi: RegionOfInterest,
        state: AnalyzedState,
        now: float | None = None,
    ) -> np.ndarray:
        """合成渲染輸出 (不修改原 frame)."""
        if now is None:
            now = time.time()

        display = frame.copy()

        # 1. ROI 填充
        self._draw_roi(display, roi, alert_active=state.alert_active, now=now)

        # 2. bboxes
        for d in state.outside_detections:
            self._draw_box(display, d, self.COLOR_OUTSIDE_BOX, thickness=1, label_prefix="")
        for d in state.safe_detections:
            self._draw_box(display, d, self.COLOR_SAFE_BOX, thickness=2, label_prefix="[IN] ")
        for d in state.danger_detections:
            self._draw_box(display, d, self.COLOR_DANGER_BOX, thickness=4, label_prefix="!! DANGER ")

        # 3. 頂部狀態列
        self._draw_status_bar(display, state, now=now)

        return display

    def _draw_roi(self, frame: np.ndarray, roi: RegionOfInterest, alert_active: bool, now: float) -> None:
        vertices = roi.vertices_np()

        if alert_active:
            # 閃爍: 依時間切換顏色
            flash_on = int(now / (self.FLASH_PERIOD_SECONDS / 2)) % 2 == 0
            color = self.COLOR_ROI_ALERT_A if flash_on else self.COLOR_ROI_ALERT_B
            alpha = 0.45  # 警報時更明顯
        else:
            color = self.COLOR_ROI_SAFE
            alpha = self.ROI_ALPHA

        overlay = frame.copy()
        cv2.fillPoly(overlay, [vertices], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
        # 邊框
        cv2.polylines(frame, [vertices], isClosed=True, color=color, thickness=2)

    def _draw_box(
        self,
        frame: np.ndarray,
        det: DetectionResult,
        color: tuple[int, int, int],
        thickness: int = 2,
        label_prefix: str = "",
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # 標籤: prefix + class + ID + confidence
        tid_str = f"#{det.track_id}" if det.track_id > 0 else ""
        label = f"{label_prefix}{det.class_name} {tid_str} {det.confidence:.2f}"
        self._draw_text_with_bg(frame, label, (x1, max(y1 - 8, 16)), color)

    def _draw_text_with_bg(
        self,
        frame: np.ndarray,
        text: str,
        org: tuple[int, int],
        color: tuple[int, int, int],
        font_scale: float = 0.5,
        thickness: int = 1,
    ) -> None:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        x, y = org
        cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + baseline), self.COLOR_TEXT_BG, -1)
        cv2.putText(frame, text, (x + 3, y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def _draw_status_bar(self, frame: np.ndarray, state: AnalyzedState, now: float) -> None:
        from datetime import datetime
        ts = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
        if state.alert_active:
            n_danger = len(state.danger_detections)
            status = f"ALERT! {n_danger} object(s) in safety zone | {ts}"
            color = self.COLOR_TEXT_ALERT
        else:
            n_inside = len(state.safe_detections)
            n_outside = len(state.outside_detections)
            status = f"NORMAL | inside={n_inside} outside={n_outside} | {ts}"
            color = self.COLOR_TEXT_WHITE

        self._draw_text_with_bg(frame, status, (10, 28), color, font_scale=0.7, thickness=2)
