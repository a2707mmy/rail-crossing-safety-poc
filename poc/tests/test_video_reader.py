"""VideoReader 單元 + 整合測試.

用法 (從 RailCrossing_PoC 根目錄):
    python tests/test_video_reader.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# 確保可以從 src 匯入
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.video_reader import StreamManager

# 啟用日誌方便觀察
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("test")


CCTV_URL = "https://trafficvideo3.tainan.gov.tw/eecc9a70"


def test_import_only() -> None:
    """最小測試: 模組可匯入."""
    assert StreamManager is not None
    sm = StreamManager(source=0, max_queue_size=10)
    assert sm.max_queue_size == 10
    assert not sm.is_running()
    print("[PASS] import + instantiation")


def test_real_cctv_short() -> None:
    """整合測試: 連台南 CCTV 5 秒, 確認收到幀."""
    sm = StreamManager(
        source=CCTV_URL,
        max_queue_size=10,
        max_consecutive_failures=5,
        reconnect_delay_seconds=2.0,
    )
    sm.start()

    received = 0
    deadline = time.time() + 5.0
    while time.time() < deadline:
        frame = sm.get_latest_frame(timeout=1.0)
        if frame is not None:
            received += 1
            if received == 1:
                print(f"  First frame: shape={frame.shape}, dtype={frame.dtype}")

    sm.stop()

    print(f"  Received {received} frames in 5s")
    print(f"  Stats: {sm.stats}")
    assert received >= 3, f"Expected at least 3 frames in 5s, got {received}"
    assert sm.stats.frames_read >= received
    print("[PASS] real CCTV stream 5-second pull")


def test_queue_overflow_drops_oldest() -> None:
    """測試: 慢速消費者 → Queue 滿 → 丟最舊幀, 不會阻塞."""
    sm = StreamManager(
        source=CCTV_URL,
        max_queue_size=3,  # 小 queue 容易滿
    )
    sm.start()

    # 故意慢慢消費, 讓 queue 累積
    time.sleep(3.0)  # 3 秒不消費

    qsize = sm.queue_size()
    dropped_before = sm.stats.frames_dropped

    # 此時 queue 應接近上限, 應有丟棄記錄
    sm.stop()

    print(f"  Queue size after 3s no consume: {qsize}")
    print(f"  Frames dropped: {dropped_before}")
    assert qsize <= 3, f"Queue should be capped at 3, got {qsize}"
    # 若是即時串流, 至少會有些丟棄 (CCTV 約 5fps)
    if sm.stats.frames_read > 3:
        assert dropped_before >= 1, "Expected some drops, got 0"
    print("[PASS] queue overflow drops oldest frame")


def test_stop_is_clean() -> None:
    """測試: stop() 後執行緒確實結束."""
    sm = StreamManager(source=CCTV_URL)
    sm.start()
    time.sleep(1.0)
    assert sm.is_running()
    sm.stop()
    time.sleep(0.5)
    assert not sm.is_running(), "Thread should have stopped"
    print("[PASS] clean stop")


def test_bad_source_handles_gracefully() -> None:
    """測試: 給不存在的 URL, 不會 crash, 重連嘗試持續."""
    sm = StreamManager(
        source="rtsp://nonexistent.example.com:554/fake",
        max_consecutive_failures=2,
        reconnect_delay_seconds=0.5,
    )
    sm.start()
    time.sleep(2.5)  # 給時間嘗試幾次重連
    assert sm.is_running(), "Should keep retrying, not crash"
    sm.stop()
    assert sm.stats.reconnect_attempts >= 1, "Expected at least 1 reconnect attempt"
    print(f"  Reconnect attempts: {sm.stats.reconnect_attempts}")
    print("[PASS] graceful handling of bad source")


if __name__ == "__main__":
    print("=" * 60)
    print("VideoReader test suite")
    print("=" * 60)

    test_import_only()
    print()
    test_real_cctv_short()
    print()
    test_queue_overflow_drops_oldest()
    print()
    test_stop_is_clean()
    print()
    test_bad_source_handles_gracefully()
    print()
    print("=" * 60)
    print("All VideoReader tests PASSED")
    print("=" * 60)
