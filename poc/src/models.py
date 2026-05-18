"""共用資料模型 (Pydantic) — 跨所有 PoC 模組的標準介面

依規劃文件 §5.2 設計, 用 Pydantic 強型別確保模組間解耦清晰.

核心資料流:
    Detector → DetectionResult[]
              → SafetyZoneAnalyzer → AnalyzedState (含 AlertEvent[])
                                   → AlertManager (渲染 + 派發給訂閱者)
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# 對齊訓練端 CLASS_NAMES, 順序至關重要 (對應 YOLO class_id 0-5)
CLASS_NAMES: tuple[str, ...] = (
    "Train",
    "Person",
    "Motorcycle",
    "Car",
    "Truck",
    "Bicycle",
)
CLASS_ID_TO_NAME: dict[int, str] = {i: n for i, n in enumerate(CLASS_NAMES)}
CLASS_NAME_TO_ID: dict[str, int] = {n: i for i, n in enumerate(CLASS_NAMES)}


class ObjectStatus(str, Enum):
    """物件在 ROI 內的狀態 (狀態機輸出)."""

    OUTSIDE = "outside"      # 不在 ROI 內
    INSIDE_SAFE = "safe"     # 在 ROI 內但停留時間未超閾值
    INSIDE_DANGER = "danger"  # 在 ROI 內超過 WARNING_THRESHOLD


class DetectionResult(BaseModel):
    """單個物件的偵測結果 (Detector 輸出).

    bbox 採 xyxy 格式 (xmin, ymin, xmax, ymax), 像素座標.
    """

    track_id: int = Field(..., description="ByteTrack 賦予的唯一追蹤 ID; -1 表示無 track")
    class_id: int = Field(..., ge=0, le=5, description="0-5 對應 6 標準類別")
    class_name: str = Field(..., description="人類可讀類別名稱")
    bbox: list[float] = Field(..., min_length=4, max_length=4, description="[xmin, ymin, xmax, ymax]")
    confidence: float = Field(..., ge=0.0, le=1.0)

    def chassis_point(self) -> tuple[float, float]:
        """底盤中心點: x 軸中心 + y 軸最大值 (依計畫書 4.6 節定義).

        用於 ROI 入侵判定 — 物件的底盤是否落入禁區.
        """
        xmin, ymin, xmax, ymax = self.bbox
        return ((xmin + xmax) / 2, ymax)

    def center_point(self) -> tuple[float, float]:
        """bbox 幾何中心點 (備用)."""
        xmin, ymin, xmax, ymax = self.bbox
        return ((xmin + xmax) / 2, (ymin + ymax) / 2)


class AlertEvent(BaseModel):
    """單一警報事件 (SafetyZoneAnalyzer 產出 → AlertManager 派發)."""

    timestamp: datetime
    track_id: int
    class_id: int
    class_name: str
    duration_seconds: float = Field(..., ge=0.0)
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    camera_id: str = "default"


class TrackingState(BaseModel):
    """單一 track_id 的狀態機紀錄 (內部用)."""

    track_id: int
    first_seen_inside: float = Field(..., description="首次進入 ROI 的時間戳 (time.time())")
    last_seen: float = Field(..., description="最後一次觀察到的時間")
    status: ObjectStatus = ObjectStatus.INSIDE_SAFE
    danger_event_emitted: bool = False  # 已發送過警報, 避免重複


class AnalyzedState(BaseModel):
    """單幀分析完整輸出 (SafetyZoneAnalyzer → AlertManager).

    AlertManager 用此 state 決定渲染顏色與是否派發新事件給訂閱者.
    """

    danger_detections: list[DetectionResult] = []
    safe_detections: list[DetectionResult] = []   # 在 ROI 內但尚未超閾值
    outside_detections: list[DetectionResult] = []  # 在 ROI 外
    alert_active: bool = False                     # 本幀是否有任一物件處於 Danger
    new_alert_events: list[AlertEvent] = []        # 本幀「首次」轉為 Danger 的事件 (給訂閱者)


# Web Dashboard 用的精簡資料模型
class EventDTO(BaseModel):
    """資料庫查詢結果與 API 回傳的資料載體."""

    id: int
    timestamp: str  # ISO format
    track_id: int
    class_name: str
    duration_seconds: float
    bbox: list[float]
    clip_path: str | None = None
    camera_id: str
