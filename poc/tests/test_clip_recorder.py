"""ClipRecorder 測試: 環狀緩衝 + 事件觸發錄影."""

from __future__ import annotations

import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.clip_recorder import ClipRecorder
from src.models import AlertEvent, AnalyzedState


def make_event(track_id: int = 1, when: datetime | None = None) -> AlertEvent:
    return AlertEvent(
        timestamp=when or datetime.now(),
        track_id=track_id,
        class_id=3,
        class_name="Car",
        duration_seconds=6.0,
        bbox=[100.0, 200.0, 200.0, 400.0],
    )


def make_frame(value: int = 50, w: int = 320, h: int = 240) -> np.ndarray:
    """產生實心彩色幀."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_buffer_only_no_alert() -> None:
    """測試: 沒有 alert 時, 僅累積環狀緩衝, 不產生檔案."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = ClipRecorder(tmpdir, pre_event_seconds=1.0, post_event_seconds=1.0, fps=10)
        for _ in range(20):
            rec.on_frame(make_frame(), AnalyzedState())
        assert rec.buffer_size() == 10  # 環狀緩衝 capped at 10 (1s * 10fps)
        assert rec.active_count() == 0
        out_files = list(Path(tmpdir).rglob("*.mp4"))
        assert len(out_files) == 0
        rec.close()
        print("[PASS] no alert → no clip, buffer caps at maxlen")


def test_alert_triggers_recording() -> None:
    """測試: on_alert + 後續 on_frame 觸發實際錄影."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = ClipRecorder(tmpdir, pre_event_seconds=1.0, post_event_seconds=1.0, fps=10)

        # 5 個 pre-event 幀
        for _ in range(5):
            rec.on_frame(make_frame(value=30), AnalyzedState())

        # 觸發
        rec.on_alert(make_event(track_id=1))

        # 持續 on_frame (這也將「開啟」錄影並寫入)
        # 1.0 秒 post 等於 10 幀 (10fps)
        for _ in range(15):
            rec.on_frame(make_frame(value=100), AnalyzedState())
            time.sleep(0.105)  # 模擬 ~10 fps 速率

        rec.close()

        out_files = list(Path(tmpdir).rglob("*.mp4"))
        assert len(out_files) == 1, f"Expected 1 clip, got {len(out_files)}"
        clip = out_files[0]
        print(f"  Generated: {clip.relative_to(tmpdir)}")
        assert clip.stat().st_size > 0

        # 確認影片可讀回
        cap = cv2.VideoCapture(str(clip))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n >= 5, f"Clip should have ≥5 frames (5 pre + post), got {n}"
        print(f"  Clip readable, frames={n}")
        print("[PASS] alert triggers clip with pre-event buffer")


def test_duplicate_alert_ignored() -> None:
    """測試: 同 track_id 重複 alert 不會開新檔."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = ClipRecorder(tmpdir, pre_event_seconds=0.5, post_event_seconds=0.5, fps=10)

        for _ in range(3):
            rec.on_frame(make_frame(), AnalyzedState())

        rec.on_alert(make_event(track_id=42))
        rec.on_alert(make_event(track_id=42))  # 應被忽略
        rec.on_alert(make_event(track_id=43))  # 不同 track, 應接受

        for _ in range(8):
            rec.on_frame(make_frame(), AnalyzedState())
            time.sleep(0.05)

        # 此時 track 42 + track 43 兩個 clip 應已開始
        assert rec.active_count() == 2 or rec.active_count() == 0, \
            f"Expected 2 active or all closed, got {rec.active_count()}"

        rec.close()
        out_files = list(Path(tmpdir).rglob("*.mp4"))
        # 應該只有 2 個檔案 (track 42 + track 43), 不是 3
        assert len(out_files) == 2, f"Expected 2 clips, got {len(out_files)}"
        track_ids = set()
        for f in out_files:
            assert "id42" in f.name or "id43" in f.name
        print(f"  Output files: {[f.name for f in out_files]}")
        print("[PASS] duplicate alert for same track is ignored")


def test_clip_done_callback() -> None:
    """測試: on_clip_done 在錄影完成時被呼叫."""
    callbacks_received: list[tuple[int, Path]] = []

    def on_done(tid: int, path: Path) -> None:
        callbacks_received.append((tid, path))

    with tempfile.TemporaryDirectory() as tmpdir:
        rec = ClipRecorder(
            tmpdir, pre_event_seconds=0.3, post_event_seconds=0.3, fps=10,
            on_clip_done=on_done,
        )
        for _ in range(3):
            rec.on_frame(make_frame(), AnalyzedState())
        rec.on_alert(make_event(track_id=7))
        for _ in range(8):
            rec.on_frame(make_frame(), AnalyzedState())
            time.sleep(0.05)
        rec.close()

        # close() 會清理所有 active 並觸發 callback
        assert len(callbacks_received) >= 1
        tid, path = callbacks_received[0]
        assert tid == 7
        assert path.exists()
        print(f"  Callback received: track_id={tid}, path={path.name}")
        print("[PASS] on_clip_done callback fires")


def test_path_structure() -> None:
    """測試: 檔名結構 clips/YYYY-MM-DD/HHMMSS_<class>_id<N>.mp4."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rec = ClipRecorder(tmpdir, pre_event_seconds=0.2, post_event_seconds=0.2, fps=10)
        for _ in range(3):
            rec.on_frame(make_frame(), AnalyzedState())
        when = datetime(2026, 5, 18, 14, 32, 5)
        rec.on_alert(make_event(track_id=99, when=when))
        for _ in range(5):
            rec.on_frame(make_frame(), AnalyzedState())
            time.sleep(0.03)
        rec.close()

        expected_dir = Path(tmpdir) / "2026-05-18"
        assert expected_dir.exists()
        files = list(expected_dir.glob("*.mp4"))
        assert len(files) == 1
        assert files[0].name == "143205_Car_id99.mp4", f"Got {files[0].name}"
        print(f"  File structure: 2026-05-18/{files[0].name}")
        print("[PASS] path structure correct")


if __name__ == "__main__":
    print("=" * 60)
    print("ClipRecorder test suite")
    print("=" * 60)
    test_buffer_only_no_alert()
    test_alert_triggers_recording()
    test_duplicate_alert_ignored()
    test_clip_done_callback()
    test_path_structure()
    print()
    print("=" * 60)
    print("All ClipRecorder tests PASSED")
    print("=" * 60)
