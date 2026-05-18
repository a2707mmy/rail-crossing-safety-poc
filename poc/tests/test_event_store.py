"""EventStore SQLite 儲存測試."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.event_store import EventStore
from src.models import AlertEvent


def make_event(track_id: int = 1, dur: float = 6.0) -> AlertEvent:
    return AlertEvent(
        timestamp=datetime.now(),
        track_id=track_id,
        class_id=3,
        class_name="Car",
        duration_seconds=dur,
        bbox=[100.0, 200.0, 200.0, 400.0],
    )


def test_basic_crud() -> None:
    """測試: insert -> query -> update clip_path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = EventStore(db_path, camera_id="cam01")

        # Insert
        eid = store.insert_event(make_event(track_id=1, dur=6.2))
        assert eid >= 1

        # Query
        recent = store.query_recent(limit=10)
        assert len(recent) == 1
        assert recent[0].track_id == 1
        assert recent[0].duration_seconds == 6.2
        assert recent[0].camera_id == "cam01"
        assert recent[0].clip_path is None

        # Update clip
        store.update_clip_path(eid, "/path/to/clip.mp4")
        recent = store.query_recent(limit=10)
        assert recent[0].clip_path == "/path/to/clip.mp4"

        store.close()
        print("[PASS] basic CRUD")


def test_observer_interface() -> None:
    """測試: on_alert 與 BaseNotifier 相容."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "obs.db")
        # 模擬 AlertManager 派發
        store.on_alert(make_event(track_id=10))
        store.on_alert(make_event(track_id=11))
        assert store.count_total() == 2
        store.close()
        print("[PASS] on_alert observer interface")


def test_query_recent_ordering() -> None:
    """測試: query_recent 按 id 倒序."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "order.db")
        for i in range(5):
            store.on_alert(make_event(track_id=100 + i))
        recent = store.query_recent(limit=3)
        assert len(recent) == 3
        # 最新進入的 (track_id=104) 應該排第一
        assert recent[0].track_id == 104
        assert recent[1].track_id == 103
        assert recent[2].track_id == 102
        store.close()
        print("[PASS] query_recent ordering")


def test_query_by_timerange() -> None:
    """測試: 時間範圍查詢."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "tr.db")
        store.on_alert(make_event(track_id=1))
        store.on_alert(make_event(track_id=2))

        from datetime import timedelta
        now = datetime.now()
        results = store.query_by_timerange(
            (now - timedelta(seconds=10)).isoformat(timespec="seconds"),
            (now + timedelta(seconds=10)).isoformat(timespec="seconds"),
        )
        assert len(results) == 2

        results_old = store.query_by_timerange(
            (now - timedelta(days=2)).isoformat(timespec="seconds"),
            (now - timedelta(days=1)).isoformat(timespec="seconds"),
        )
        assert len(results_old) == 0
        store.close()
        print("[PASS] query_by_timerange")


def test_query_by_id() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "byid.db")
        eid = store.insert_event(make_event(track_id=99))
        evt = store.query_by_id(eid)
        assert evt is not None
        assert evt.track_id == 99
        assert store.query_by_id(99999) is None  # 不存在的 ID
        store.close()
        print("[PASS] query_by_id")


def test_bbox_roundtrip() -> None:
    """測試: bbox JSON 序列化往返."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = EventStore(Path(tmpdir) / "bbox.db")
        evt = make_event()
        evt.bbox = [12.34, 56.78, 90.12, 345.67]
        store.insert_event(evt)
        results = store.query_recent(1)
        assert results[0].bbox == [12.34, 56.78, 90.12, 345.67]
        store.close()
        print("[PASS] bbox JSON roundtrip")


def test_persist_across_reopens() -> None:
    """測試: 資料庫關閉後重開, 資料持久."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "persist.db"
        store1 = EventStore(db_path)
        store1.on_alert(make_event(track_id=1))
        store1.on_alert(make_event(track_id=2))
        store1.close()

        store2 = EventStore(db_path)
        assert store2.count_total() == 2
        store2.close()
        print("[PASS] persistence across reopen")


if __name__ == "__main__":
    print("=" * 60)
    print("EventStore test suite")
    print("=" * 60)
    test_basic_crud()
    test_observer_interface()
    test_query_recent_ordering()
    test_query_by_timerange()
    test_query_by_id()
    test_bbox_roundtrip()
    test_persist_across_reopens()
    print()
    print("=" * 60)
    print("All EventStore tests PASSED")
    print("=" * 60)
