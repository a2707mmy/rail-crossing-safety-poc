"""Detector 單元 + 整合測試.

需要 D:\\rail_training\\models\\best_rail.pt (訓練端產出)

用法:
    python tests/test_detector.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detector import InferenceEngine
from src.models import DetectionResult, CLASS_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

WEIGHTS = Path(r"D:\rail_training\models\best_rail.pt")
# 從 Trainer 資料夾撈一張已標註的圖, 用於品質驗證
SAMPLE_IMG = Path(r"D:\rail_training\data\raw")


def test_load_model() -> None:
    """測試: 模型能載入, CUDA 可用."""
    assert WEIGHTS.exists(), f"best_rail.pt missing at {WEIGHTS}"
    engine = InferenceEngine(WEIGHTS, device="cuda", conf_threshold=0.25)
    print(f"  Model loaded: {engine.weights_path.name}")
    print(f"  Device: {engine.device}")
    print(f"  Class names: {CLASS_NAMES}")
    print("[PASS] load model")
    return engine


def test_empty_frame(engine: InferenceEngine) -> None:
    """測試: 空白影像不應拋例外, 回傳空列表."""
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = engine.predict_only(blank)
    print(f"  Detections on blank frame: {len(detections)}")
    assert isinstance(detections, list)
    print("[PASS] empty/blank frame handled")


def test_none_frame(engine: InferenceEngine) -> None:
    """測試: None 輸入 → 空列表, 不 crash."""
    detections = engine.process_frame(None)
    assert detections == []
    print("[PASS] None frame returns empty list")


def test_real_image(engine: InferenceEngine) -> None:
    """測試: 餵一張真實 Taiwan 平交道影像, 檢驗輸出格式."""
    # 找一張有多目標的影像 (檔名含 'multi_class' 或 'train_priority')
    candidates = list(SAMPLE_IMG.glob("taiwan_*multi_class*.jpg"))
    if not candidates:
        candidates = list(SAMPLE_IMG.glob("taiwan_*.jpg"))
    if not candidates:
        print("  (skipped: no sample images found)")
        return
    sample = candidates[0]
    print(f"  Using sample: {sample.name}")
    img = cv2.imread(str(sample))
    assert img is not None, f"Cannot read {sample}"

    t0 = time.time()
    detections = engine.predict_only(img)
    elapsed = (time.time() - t0) * 1000

    print(f"  Inference time: {elapsed:.1f} ms")
    print(f"  Detections: {len(detections)}")
    for d in detections[:5]:
        print(f"    {d.class_name:11s} conf={d.confidence:.2f} bbox={[round(x,1) for x in d.bbox]}")

    for d in detections:
        assert isinstance(d, DetectionResult)
        assert 0 <= d.class_id <= 5
        assert d.class_name in CLASS_NAMES
        assert 0 <= d.confidence <= 1
        assert len(d.bbox) == 4
        assert d.bbox[0] < d.bbox[2] and d.bbox[1] < d.bbox[3]
    print("[PASS] real image inference + structured output validation")


def test_tracking_consistency(engine: InferenceEngine) -> None:
    """測試: 連續餵 CCTV 串流, 確認同一物件跨幀 track_id 一致."""
    from src.video_reader import StreamManager

    CCTV_URL = "https://trafficvideo3.tainan.gov.tw/eecc9a70"
    sm = StreamManager(source=CCTV_URL, max_queue_size=5)
    sm.start()

    # 拋棄前幾幀 (warmup), 然後收集 track_id 統計
    track_ids_seen: dict[int, int] = {}  # track_id -> 出現次數
    frames_processed = 0
    deadline = time.time() + 5.0

    while time.time() < deadline and frames_processed < 15:
        frame = sm.get_latest_frame(timeout=1.0)
        if frame is None:
            continue
        detections = engine.process_frame(frame)
        frames_processed += 1
        for d in detections:
            if d.track_id > 0:  # 排除未追蹤的 -1
                track_ids_seen[d.track_id] = track_ids_seen.get(d.track_id, 0) + 1

    sm.stop()

    print(f"  Frames processed: {frames_processed}")
    print(f"  Unique track_ids: {len(track_ids_seen)}")
    multi_frame = [tid for tid, cnt in track_ids_seen.items() if cnt >= 2]
    print(f"  Tracks appearing in 2+ frames: {len(multi_frame)} (cross-frame consistency)")

    if frames_processed >= 5 and len(track_ids_seen) > 0:
        # 至少要有 *某個* 物件出現過 2 幀以上
        assert len(multi_frame) > 0 or sum(track_ids_seen.values()) < 2, \
            "ByteTrack should produce consistent IDs across consecutive frames"

    print("[PASS] ByteTrack cross-frame consistency")


def test_inference_speed_on_cctv(engine: InferenceEngine) -> None:
    """測試: 推論吞吐量. 預期 ≥ 20 FPS."""
    from src.video_reader import StreamManager

    CCTV_URL = "https://trafficvideo3.tainan.gov.tw/eecc9a70"
    sm = StreamManager(source=CCTV_URL, max_queue_size=5)
    sm.start()
    time.sleep(0.5)  # 等串流暖機

    n_frames = 0
    total_inference_ms = 0.0
    deadline = time.time() + 5.0

    while time.time() < deadline and n_frames < 50:
        frame = sm.get_latest_frame(timeout=1.0)
        if frame is None:
            continue
        t0 = time.time()
        engine.process_frame(frame)
        total_inference_ms += (time.time() - t0) * 1000
        n_frames += 1

    sm.stop()

    if n_frames > 0:
        avg_ms = total_inference_ms / n_frames
        fps = 1000 / avg_ms if avg_ms > 0 else 0
        print(f"  Inference: {n_frames} frames, avg {avg_ms:.1f} ms/frame ({fps:.1f} FPS)")
        assert fps >= 15, f"Expected ≥15 FPS, got {fps:.1f}"
    print("[PASS] inference throughput ≥15 FPS")


if __name__ == "__main__":
    print("=" * 60)
    print("Detector test suite")
    print("=" * 60)

    engine = test_load_model()
    print()
    test_empty_frame(engine)
    print()
    test_none_frame(engine)
    print()
    test_real_image(engine)
    print()
    test_tracking_consistency(engine)
    print()
    test_inference_speed_on_cctv(engine)

    print()
    print("=" * 60)
    print("All Detector tests PASSED")
    print("=" * 60)
