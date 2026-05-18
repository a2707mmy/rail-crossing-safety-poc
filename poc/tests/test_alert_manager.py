"""AlertManager 測試: Observer 派發 + 渲染輸出.

驗證:
- subscribe / publish_events / publish_frame
- 渲染輸出可儲存為 jpg (供視覺檢視)
- 訂閱者拋例外不影響其他訂閱者
- shutdown 呼叫所有 close()
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.alert_manager import AlertManager, BaseNotifier, WebhookNotifier
from src.models import AlertEvent, AnalyzedState, DetectionResult
from src.safety_analyzer import RegionOfInterest


class CollectingNotifier(BaseNotifier):
    """測試用: 收集所有事件 + 幀."""

    def __init__(self) -> None:
        self.alerts: list[AlertEvent] = []
        self.frames: list[tuple[int, int]] = []  # (frame.shape[1], frame.shape[0])
        self.closed = False

    def on_alert(self, event: AlertEvent) -> None:
        self.alerts.append(event)

    def on_frame(self, frame: np.ndarray, state: AnalyzedState) -> None:
        self.frames.append(frame.shape[:2])

    def close(self) -> None:
        self.closed = True


class FailingNotifier(BaseNotifier):
    """測試用: on_alert 一律拋例外, 驗證 AlertManager 不被擊垮."""

    def on_alert(self, event: AlertEvent) -> None:
        raise RuntimeError("intentional failure")


def safe_imwrite(path: Path, img: np.ndarray) -> bool:
    """繞過 cv2.imwrite 對中文路徑的限制 (Windows ANSI fopen 問題)."""
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def make_det(track_id: int, bbox: list[float], cid: int = 3) -> DetectionResult:
    names = ["Train", "Person", "Motorcycle", "Car", "Truck", "Bicycle"]
    return DetectionResult(
        track_id=track_id, class_id=cid, class_name=names[cid],
        bbox=bbox, confidence=0.9,
    )


def make_event(track_id: int = 1) -> AlertEvent:
    return AlertEvent(
        timestamp=datetime.now(),
        track_id=track_id,
        class_id=3,
        class_name="Car",
        duration_seconds=6.2,
        bbox=[100, 200, 200, 400],
    )


def test_subscribe_publish() -> None:
    """測試: 訂閱者收到事件."""
    mgr = AlertManager()
    notifier = CollectingNotifier()
    mgr.subscribe(notifier)

    events = [make_event(track_id=1), make_event(track_id=2)]
    mgr.publish_events(events)
    assert len(notifier.alerts) == 2
    assert notifier.alerts[0].track_id == 1
    assert notifier.alerts[1].track_id == 2
    print("[PASS] subscribe + publish_events")


def test_failing_notifier_isolated() -> None:
    """測試: 一個 notifier 失敗, 不影響其他."""
    mgr = AlertManager()
    fail = FailingNotifier()
    ok = CollectingNotifier()
    mgr.subscribe(fail)
    mgr.subscribe(ok)

    mgr.publish_events([make_event()])
    assert len(ok.alerts) == 1, "Good notifier should still receive event"
    print("[PASS] failing notifier doesn't break others")


def test_publish_frame() -> None:
    """測試: publish_frame 派發每幀."""
    mgr = AlertManager()
    notifier = CollectingNotifier()
    mgr.subscribe(notifier)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state = AnalyzedState()
    mgr.publish_frame(frame, state)
    mgr.publish_frame(frame, state)
    assert len(notifier.frames) == 2
    print("[PASS] publish_frame distributes per-frame to subscribers")


def test_subscribe_type_check() -> None:
    """測試: subscribe 拒絕非 BaseNotifier."""
    mgr = AlertManager()
    try:
        mgr.subscribe("not a notifier")  # type: ignore[arg-type]
    except TypeError:
        print("[PASS] subscribe rejects non-BaseNotifier")
        return
    raise AssertionError("Should have raised TypeError")


def test_shutdown_calls_close() -> None:
    """測試: shutdown 呼叫所有 notifier 的 close()."""
    mgr = AlertManager()
    n1 = CollectingNotifier()
    n2 = CollectingNotifier()
    mgr.subscribe(n1)
    mgr.subscribe(n2)
    mgr.shutdown()
    assert n1.closed
    assert n2.closed
    print("[PASS] shutdown closes all notifiers")


def test_render_normal_state() -> None:
    """測試: 渲染正常狀態 (綠色 ROI), 儲存為 jpg 供視覺檢視."""
    mgr = AlertManager()
    roi = RegionOfInterest(vertices=[(100, 200), (500, 200), (500, 400), (100, 400)])
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)  # 灰底
    state = AnalyzedState(
        outside_detections=[make_det(1, [50, 50, 100, 100])],
        safe_detections=[make_det(2, [150, 250, 250, 350])],
    )
    out = mgr.draw_overlay(frame, roi, state, now=1000.0)
    assert out.shape == frame.shape
    out_path = Path(__file__).parent / "_sample_render_normal.jpg"
    assert safe_imwrite(out_path, out), f"Failed to save {out_path}"
    print(f"[PASS] normal render saved: {out_path}")


def test_render_alert_state() -> None:
    """測試: 渲染警報狀態 (紅色 ROI + 危險物件加粗紅框)."""
    mgr = AlertManager()
    roi = RegionOfInterest(vertices=[(100, 200), (500, 200), (500, 400), (100, 400)])
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    state = AnalyzedState(
        outside_detections=[make_det(1, [50, 50, 100, 100])],
        danger_detections=[make_det(2, [180, 250, 280, 380])],
        alert_active=True,
    )
    out_alert_a = mgr.draw_overlay(frame, roi, state, now=1000.0)
    out_alert_b = mgr.draw_overlay(frame, roi, state, now=1000.4)  # 不同時間 → 閃爍顏色變
    diff = np.abs(out_alert_a.astype(int) - out_alert_b.astype(int)).sum()
    assert diff > 1000, "Flash should produce visually different frames"

    out_path_a = Path(__file__).parent / "_sample_render_alert_A.jpg"
    out_path_b = Path(__file__).parent / "_sample_render_alert_B.jpg"
    assert safe_imwrite(out_path_a, out_alert_a), f"Failed to save {out_path_a}"
    assert safe_imwrite(out_path_b, out_alert_b), f"Failed to save {out_path_b}"
    print(f"[PASS] alert render saved (flash A/B): {out_path_a.name}, {out_path_b.name}")


def test_webhook_notifier_placeholder() -> None:
    """測試: WebhookNotifier 預留類別 instantiate 不爆."""
    n = WebhookNotifier(url="https://example.com/webhook")
    n.on_alert(make_event())  # 不該爆
    n.close()
    print("[PASS] WebhookNotifier placeholder works")


if __name__ == "__main__":
    print("=" * 60)
    print("AlertManager test suite")
    print("=" * 60)

    test_subscribe_publish()
    test_failing_notifier_isolated()
    test_publish_frame()
    test_subscribe_type_check()
    test_shutdown_calls_close()
    test_render_normal_state()
    test_render_alert_state()
    test_webhook_notifier_placeholder()

    print()
    print("=" * 60)
    print("All AlertManager tests PASSED")
    print(f"Sample renders saved at: {Path(__file__).parent}/_sample_render_*.jpg")
    print("=" * 60)
