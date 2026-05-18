"""Detector (InferenceEngine) - YOLO 推論 + ByteTrack 物件追蹤模組

依規劃文件 §5.2 設計:
1. 載入訓練好的 best_rail.pt (52 MB, COCO 微調至我們 6 類)
2. 對每幀做推論並透過 ByteTrack 賦予唯一 track_id
3. 回傳結構化 DetectionResult 列表 (對下游模組解耦)

ByteTrack 核心優勢: 不丟棄低分檢測框, 跨幀 ID 一致性高,
適合平交道遮蔽場景 (柵欄、車輛重疊).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from src.models import CLASS_ID_TO_NAME, DetectionResult


logger = logging.getLogger(__name__)


class InferenceEngine:
    """YOLO + ByteTrack 推論引擎.

    Args:
        weights_path: best_rail.pt 路徑
        device: 'cuda' | 'cuda:0' | 'cpu'
        conf_threshold: 過濾偵測信心閾值 (低於此值的框直接捨棄)
        iou_threshold: NMS 重疊閾值
        imgsz: 推論解析度 (須與訓練 img_size 一致)
        tracker: Ultralytics tracker config 名稱
                 'bytetrack.yaml' (預設, 計畫指定) | 'botsort.yaml'

    用法:
        engine = InferenceEngine(Path('best_rail.pt'))
        for frame in stream:
            detections = engine.process_frame(frame)
    """

    def __init__(
        self,
        weights_path: Path | str,
        device: str = "cuda",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")

        self.weights_path = weights_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.tracker = tracker

        logger.info("Loading YOLO model: %s (device=%s)", weights_path, device)
        self.model = YOLO(str(weights_path))
        self._warmup()

    def _warmup(self) -> None:
        """以一張假影像觸發 CUDA kernel 編譯, 後續推論時間更穩定."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self.model.predict(
                source=dummy,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            logger.info("Warmup complete")
        except Exception as e:
            logger.warning("Warmup failed (will use cold start): %s", e)

    # ------------------------------------------------------------------ #
    # Main inference + tracking interface
    # ------------------------------------------------------------------ #

    def process_frame(self, frame: np.ndarray) -> list[DetectionResult]:
        """單幀推論 + ByteTrack 追蹤, 回傳 DetectionResult 列表.

        防呆:
            - frame 為 None → 回傳空 list
            - 無偵測結果 → 回傳空 list (不拋例外)
            - track_id 缺失 (新物件第一幀) → 標記為 -1
        """
        if frame is None:
            return []
        try:
            results = self.model.track(
                source=frame,
                persist=True,                # 跨呼叫保留 tracker 狀態
                tracker=self.tracker,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as e:
            logger.warning("Inference failed on frame: %s", e)
            return []

        return self._parse_results(results)

    def predict_only(self, frame: np.ndarray) -> list[DetectionResult]:
        """不做追蹤的純偵測 (track_id 一律 -1). 給單張影像測試用.

        產出格式相同, 但 track_id 不會跨幀一致.
        """
        if frame is None:
            return []
        try:
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as e:
            logger.warning("Predict failed on frame: %s", e)
            return []

        return self._parse_results(results, with_tracking=False)

    # ------------------------------------------------------------------ #
    # Internal: Ultralytics Results -> our DetectionResult
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_results(
        results: Any,
        with_tracking: bool = True,
    ) -> list[DetectionResult]:
        detections: list[DetectionResult] = []
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes
            # bbox xyxy
            xyxy = boxes.xyxy.cpu().numpy()       # (N, 4)
            confs = boxes.conf.cpu().numpy()      # (N,)
            clss = boxes.cls.cpu().numpy().astype(int)  # (N,)
            if with_tracking and boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            else:
                ids = np.full(len(boxes), -1, dtype=int)

            for bbox, conf, cls, tid in zip(xyxy, confs, clss, ids):
                class_id = int(cls)
                if class_id not in CLASS_ID_TO_NAME:
                    # 模型外類別 (理論上不會發生 — best_rail.pt 只有 6 類)
                    continue
                detections.append(
                    DetectionResult(
                        track_id=int(tid),
                        class_id=class_id,
                        class_name=CLASS_ID_TO_NAME[class_id],
                        bbox=[float(b) for b in bbox],
                        confidence=float(conf),
                    )
                )
        return detections

    def reset_tracker(self) -> None:
        """重置 ByteTrack 狀態 (例如切換來源時調用).

        透過再次 model.predict 一個假影像來 'reset' Ultralytics 的內部 tracker state.
        """
        # Ultralytics 不直接暴露 reset API, 但重新 instantiate model 是最乾淨的方式
        logger.info("Resetting tracker state by reloading model")
        self.model = YOLO(str(self.weights_path))
        self._warmup()
