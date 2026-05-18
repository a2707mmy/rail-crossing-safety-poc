"""SafetyZoneAnalyzer 單元測試.

主要驗證:
- ROI 多邊形入侵判定
- PresenceTimer 狀態流轉 (SAFE → DANGER)
- 警報事件不重複發送
- OOM 防護: 過期 track 自動清除
- 底盤中心點 vs 幾何中心
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import DetectionResult, ObjectStatus
from src.safety_analyzer import PresenceTimer, RegionOfInterest, SafetyZoneAnalyzer


def make_detection(track_id: int, bbox: list[float], class_id: int = 3) -> DetectionResult:
    """快速構造一個 DetectionResult."""
    class_names = ["Train", "Person", "Motorcycle", "Car", "Truck", "Bicycle"]
    return DetectionResult(
        track_id=track_id,
        class_id=class_id,
        class_name=class_names[class_id],
        bbox=bbox,
        confidence=0.9,
    )


def test_roi_point_in_polygon() -> None:
    """測試: cv2.pointPolygonTest 包裝正確."""
    # 100x100 的正方形 ROI
    roi = RegionOfInterest(
        vertices=[(0, 0), (100, 0), (100, 100), (0, 100)],
        frame_width=200, frame_height=200,
    )
    assert roi.contains((50, 50)), "Center should be inside"
    assert roi.contains((0, 50)), "Edge should be inside"
    assert not roi.contains((150, 50)), "Outside should not match"
    assert not roi.contains((-10, 50)), "Negative x should not match"
    print("[PASS] ROI point-in-polygon")


def test_roi_from_json(tmp_path: Path = None) -> None:
    """測試: 從 JSON 載入 (使用臨時檔)."""
    import json
    import tempfile
    test_data = {
        "vertices": [[10, 10], [200, 10], [200, 200], [10, 200]],
        "frame_width": 300,
        "frame_height": 300,
        "source_label": "test"
    }
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8") as f:
        json.dump(test_data, f)
        tmp_path = Path(f.name)
    try:
        roi = RegionOfInterest.from_json(tmp_path)
        assert len(roi.vertices) == 4
        assert roi.frame_width == 300
        assert roi.contains((100, 100))
        print("[PASS] ROI from JSON")
    finally:
        tmp_path.unlink()


def test_timer_safe_to_danger() -> None:
    """測試: 物件停留超過 5 秒 → SAFE 轉 DANGER, 發送 1 個事件."""
    timer = PresenceTimer(warning_threshold_seconds=5.0)
    det = make_detection(track_id=1, bbox=[100, 200, 200, 400])  # chassis = (150, 400)

    # T=0: 首次入侵
    events, status = timer.update_with_detections([det], now=1000.0)
    assert len(events) == 0
    assert status[1] == ObjectStatus.INSIDE_SAFE

    # T=3: 仍 SAFE
    events, status = timer.update_with_detections([det], now=1003.0)
    assert len(events) == 0
    assert status[1] == ObjectStatus.INSIDE_SAFE

    # T=5.5: 超過閾值, 觸發 DANGER + 事件
    events, status = timer.update_with_detections([det], now=1005.5)
    assert len(events) == 1
    assert events[0].track_id == 1
    assert events[0].duration_seconds >= 5.0
    assert status[1] == ObjectStatus.INSIDE_DANGER
    print("[PASS] timer SAFE -> DANGER transition + event emission")


def test_event_not_duplicated() -> None:
    """測試: 同一 track 觸發過警報後, 後續幀不會再重複發事件."""
    timer = PresenceTimer(warning_threshold_seconds=5.0)
    det = make_detection(track_id=1, bbox=[100, 200, 200, 400])

    timer.update_with_detections([det], now=1000.0)
    events1, _ = timer.update_with_detections([det], now=1006.0)
    assert len(events1) == 1, f"First time over threshold should emit 1 event, got {len(events1)}"

    events2, _ = timer.update_with_detections([det], now=1010.0)
    assert len(events2) == 0, f"Should NOT re-emit, got {len(events2)}"

    events3, _ = timer.update_with_detections([det], now=1050.0)
    assert len(events3) == 0
    print("[PASS] event NOT duplicated across frames")


def test_cleanup_stale() -> None:
    """測試: track 超過 cleanup_threshold 未更新 → 從字典移除."""
    timer = PresenceTimer(cleanup_threshold_seconds=3.0)

    det1 = make_detection(1, [100, 200, 200, 400])
    det2 = make_detection(2, [300, 200, 400, 400])

    timer.update_with_detections([det1, det2], now=1000.0)
    assert timer.state_count() == 2

    # T=1004: det1 還在, det2 消失
    timer.update_with_detections([det1], now=1004.0)
    removed = timer.cleanup_stale(now=1004.0)
    assert removed == 1, f"Should clean det2 (4s no update > 3s threshold), got {removed} removed"
    assert timer.state_count() == 1
    assert timer.get_state(2) is None
    assert timer.get_state(1) is not None
    print("[PASS] cleanup_stale removes inactive tracks")


def test_full_analyzer_flow() -> None:
    """整合測試: 完整 SafetyZoneAnalyzer 流程."""
    roi = RegionOfInterest(vertices=[(100, 100), (500, 100), (500, 400), (100, 400)])
    analyzer = SafetyZoneAnalyzer(
        roi=roi,
        warning_threshold_seconds=5.0,
        cleanup_threshold_seconds=3.0,
        use_chassis_point=True,
    )

    # Frame 1: 一輛車進入 ROI (chassis at (300, 350))
    det_inside = make_detection(track_id=10, bbox=[250, 150, 350, 350])
    # 一個物件在外 (chassis at (700, 350))
    det_outside = make_detection(track_id=11, bbox=[650, 150, 750, 350])

    state = analyzer.update([det_inside, det_outside], now=2000.0)
    assert len(state.danger_detections) == 0
    assert len(state.safe_detections) == 1
    assert len(state.outside_detections) == 1
    assert state.alert_active is False
    assert len(state.new_alert_events) == 0

    # Frame 2 (T=2006): 同車仍在, 已超過 5s → DANGER
    state = analyzer.update([det_inside, det_outside], now=2006.0)
    assert len(state.danger_detections) == 1
    assert len(state.safe_detections) == 0
    assert state.alert_active is True
    assert len(state.new_alert_events) == 1
    assert state.new_alert_events[0].track_id == 10

    # Frame 3 (T=2010): 同車仍在, 但事件已發過, 不再發
    state = analyzer.update([det_inside, det_outside], now=2010.0)
    assert state.alert_active is True
    assert len(state.new_alert_events) == 0

    # Frame 4 (T=2020): 兩物件都消失 (例如離開鏡頭)
    state = analyzer.update([], now=2020.0)
    assert state.alert_active is False
    # 清理 OOM 後狀態機應該空了
    assert analyzer.timer.state_count() == 0
    print("[PASS] full analyzer flow (entry → danger → muted → cleanup)")


def test_use_chassis_vs_center() -> None:
    """測試: 底盤點與幾何中心點判定結果差異."""
    # ROI 是「水平條」, 只覆蓋畫面下半
    roi = RegionOfInterest(vertices=[(0, 300), (1000, 300), (1000, 500), (0, 500)])

    # bbox center 在 ROI 外 (y=200), 但底盤 (y=400) 在 ROI 內
    det = make_detection(track_id=1, bbox=[100, 100, 300, 400])

    # 用底盤點: 應視為入侵
    analyzer_chassis = SafetyZoneAnalyzer(roi=roi, use_chassis_point=True)
    state_c = analyzer_chassis.update([det], now=3000.0)
    assert len(state_c.safe_detections) == 1, "chassis 在內應視為入侵"

    # 用幾何中心: bbox center y = (100+400)/2 = 250, 不在 ROI 內
    analyzer_center = SafetyZoneAnalyzer(roi=roi, use_chassis_point=False)
    state_g = analyzer_center.update([det], now=3000.0)
    assert len(state_g.outside_detections) == 1, "center 在外應視為非入侵"
    print("[PASS] chassis_point vs center_point differs as expected")


if __name__ == "__main__":
    print("=" * 60)
    print("SafetyZoneAnalyzer test suite")
    print("=" * 60)

    test_roi_point_in_polygon()
    test_roi_from_json()
    test_timer_safe_to_danger()
    test_event_not_duplicated()
    test_cleanup_stale()
    test_full_analyzer_flow()
    test_use_chassis_vs_center()

    print()
    print("=" * 60)
    print("All SafetyZoneAnalyzer tests PASSED")
    print("=" * 60)
