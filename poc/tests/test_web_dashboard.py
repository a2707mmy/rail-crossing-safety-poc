"""WebDashboard 整合測試 (啟動 server + HTTP 端點驗證)."""

from __future__ import annotations

import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.event_store import EventStore
from src.models import AlertEvent, AnalyzedState
from src.web_dashboard import WebDashboard


PORT = 8765  # 測試用埠 (避開 8000 預設, 避免與正式運行衝突)


def make_event(track_id: int = 1) -> AlertEvent:
    return AlertEvent(
        timestamp=datetime.now(),
        track_id=track_id,
        class_id=3,
        class_name="Car",
        duration_seconds=6.0,
        bbox=[100.0, 200.0, 200.0, 400.0],
    )


def fetch(path: str, timeout: float = 3.0) -> tuple[int, bytes, str]:
    """HTTP GET helper. 4xx/5xx 也回傳 status, 不視為錯誤."""
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, body, resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        body = e.read() if hasattr(e, "read") else b""
        return e.code, body, e.headers.get("Content-Type", "") if e.headers else ""
    except Exception as e:
        return -1, str(e).encode(), ""


def test_server_starts_and_serves() -> None:
    """測試: 伺服器能啟動, GET / 返回 HTML, /api/health 返回 200."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "wd.db")
        dash = WebDashboard(store, host="127.0.0.1", port=PORT)
        dash.start()
        try:
            # GET /
            status, body, ctype = fetch("/")
            assert status == 200
            assert b"RailCrossing" in body or b"rail" in body.lower()
            assert "text/html" in ctype

            # GET /api/health
            status, body, ctype = fetch("/api/health")
            assert status == 200
            assert b"ok" in body
            print(f"  /api/health -> {body.decode()[:80]}")
        finally:
            dash.stop()
            store.close()
    print("[PASS] server starts and serves HTML + health")


def test_events_api_with_data() -> None:
    """測試: insert 一些事件後, /api/events 能回傳 JSON 列表."""
    import json
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "wd2.db")
        store.on_alert(make_event(track_id=1))
        store.on_alert(make_event(track_id=2))
        store.on_alert(make_event(track_id=3))

        dash = WebDashboard(store, host="127.0.0.1", port=PORT)
        dash.start()
        try:
            status, body, ctype = fetch("/api/events?limit=10")
            assert status == 200
            assert "application/json" in ctype
            events = json.loads(body)
            assert len(events) == 3
            assert events[0]["track_id"] == 3   # 最新在前
            assert events[1]["track_id"] == 2
            assert events[2]["track_id"] == 1
            print(f"  /api/events returned {len(events)} events")

            # 單一查詢
            event_id = events[0]["id"]
            status, body, _ = fetch(f"/api/events/{event_id}")
            assert status == 200
            single = json.loads(body)
            assert single["track_id"] == 3
            print(f"  /api/events/{event_id} returned single event")

            # 不存在
            status, body, _ = fetch("/api/events/999999")
            assert status == 404
            print("  /api/events/<bad id> -> 404")
        finally:
            dash.stop()
            store.close()
    print("[PASS] events API")


def test_frame_caching() -> None:
    """測試: on_frame 後 _latest_jpeg 有資料."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "wd3.db")
        dash = WebDashboard(store, host="127.0.0.1", port=PORT)

        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        dash.on_frame(frame, AnalyzedState())
        assert dash._latest_jpeg is not None
        assert len(dash._latest_jpeg) > 100  # 應有合理大小的 JPEG
        store.close()
    print("[PASS] on_frame caches JPEG")


def test_stream_endpoint_responds() -> None:
    """測試: GET /stream 在有幀時開始輸出 (取頭部驗證)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "wd4.db")
        dash = WebDashboard(store, host="127.0.0.1", port=PORT, stream_fps=20)
        # 先餵一幀
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        dash.on_frame(frame, AnalyzedState())
        dash.start()
        try:
            # 用 urllib 讀部分 bytes 驗證 multipart 起頭
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/stream")
            resp = urllib.request.urlopen(req, timeout=3.0)
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype, f"Expected MJPEG, got {ctype}"
            # 讀 8KB 應該含 boundary + 一張 JPEG 起頭
            chunk = resp.read(8192)
            resp.close()
            assert b"--frame" in chunk, "MJPEG boundary missing"
            assert b"Content-Type: image/jpeg" in chunk
            print(f"  /stream Content-Type: {ctype}")
            print(f"  First 8KB has MJPEG boundary + JPEG header")
        finally:
            dash.stop()
            store.close()
    print("[PASS] /stream MJPEG endpoint")


def test_clean_shutdown() -> None:
    """測試: stop() 後 server 確實退出."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "wd5.db")
        dash = WebDashboard(store, host="127.0.0.1", port=PORT)
        dash.start()
        dash.stop()

        # 嘗試連線應失敗
        status, _, _ = fetch("/api/health", timeout=1.0)
        assert status == -1, f"Server should be down, got status {status}"
        store.close()
    print("[PASS] clean shutdown")


if __name__ == "__main__":
    print("=" * 60)
    print("WebDashboard test suite")
    print("=" * 60)
    test_server_starts_and_serves()
    test_events_api_with_data()
    test_frame_caching()
    test_stream_endpoint_responds()
    test_clean_shutdown()
    print()
    print("=" * 60)
    print("All WebDashboard tests PASSED")
    print("=" * 60)
