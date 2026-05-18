"""EventStore - SQLite 警報事件落地儲存

依規劃文件 §5.3 設計:
- Schema: alert_events (id, timestamp, track_id, class_name, duration_seconds, bbox_json, clip_path, camera_id)
- WAL 模式避免多執行緒寫入鎖死
- 提供查詢介面給 WebDashboard 使用
- 實作 BaseNotifier 接口, 由 AlertManager.subscribe() 接入
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from src.alert_manager import BaseNotifier
from src.models import AlertEvent, AnalyzedState, EventDTO


logger = logging.getLogger(__name__)


SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    duration_seconds REAL NOT NULL,
    bbox_json TEXT NOT NULL,
    clip_path TEXT,
    camera_id TEXT NOT NULL DEFAULT 'default'
);
CREATE INDEX IF NOT EXISTS idx_timestamp ON alert_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_camera ON alert_events(camera_id);
"""


class EventStore(BaseNotifier):
    """警報事件 SQLite 儲存器.

    Args:
        db_path: SQLite 檔案路徑 (建議放本機磁碟非 OneDrive)
        camera_id: 標註所有事件來源攝影機 (供未來多攝影機部署區分)

    用法:
        store = EventStore('records/events.db')
        alert_manager.subscribe(store)
        # 之後查詢:
        recent = store.query_recent(limit=10)
    """

    def __init__(self, db_path: Path | str, camera_id: str = "default") -> None:
        self.db_path = Path(db_path)
        self.camera_id = camera_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # 寫入用單一執行緒鎖 (SQLite 雖然 WAL 模式支援多 reader, 但多 writer 仍會競爭)
        self._write_lock = threading.Lock()

        # 主 connection (寫入用)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        logger.info("EventStore initialized: %s (camera_id=%s)", self.db_path, camera_id)

    # ------------------------------------------------------------------ #
    # BaseNotifier 介面
    # ------------------------------------------------------------------ #

    def on_alert(self, event: AlertEvent) -> None:
        """收到新警報時寫入 DB."""
        self.insert_event(event, clip_path=None)

    def close(self) -> None:
        with self._write_lock:
            try:
                self._conn.close()
                logger.info("EventStore closed: %s", self.db_path)
            except Exception as e:
                logger.warning("Error closing EventStore: %s", e)

    # ------------------------------------------------------------------ #
    # 公開介面
    # ------------------------------------------------------------------ #

    def insert_event(self, event: AlertEvent, clip_path: Path | str | None = None) -> int:
        """寫入單一事件, 回傳新插入的 row id."""
        ts_iso = event.timestamp.isoformat(timespec="seconds")
        clip_str = str(clip_path) if clip_path else None
        bbox_json = json.dumps(event.bbox)
        with self._write_lock:
            cur = self._conn.execute(
                "INSERT INTO alert_events "
                "(timestamp, track_id, class_id, class_name, duration_seconds, bbox_json, clip_path, camera_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts_iso, event.track_id, event.class_id, event.class_name,
                 event.duration_seconds, bbox_json, clip_str, self.camera_id),
            )
            self._conn.commit()
            return cur.lastrowid or 0

    def update_clip_path(self, event_id: int, clip_path: Path | str) -> None:
        """補上 clip_path (ClipRecorder 完成錄影後呼叫)."""
        with self._write_lock:
            self._conn.execute(
                "UPDATE alert_events SET clip_path = ? WHERE id = ?",
                (str(clip_path), event_id),
            )
            self._conn.commit()

    def query_recent(self, limit: int = 50) -> list[EventDTO]:
        """取近 N 筆事件 (新 → 舊)."""
        return self._query("ORDER BY id DESC LIMIT ?", (limit,))

    def query_by_timerange(self, start_iso: str, end_iso: str, limit: int = 1000) -> list[EventDTO]:
        return self._query(
            "WHERE timestamp >= ? AND timestamp <= ? ORDER BY id DESC LIMIT ?",
            (start_iso, end_iso, limit),
        )

    def query_by_id(self, event_id: int) -> EventDTO | None:
        rows = self._query("WHERE id = ?", (event_id,))
        return rows[0] if rows else None

    def count_total(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM alert_events")
        return int(cur.fetchone()[0])

    # ------------------------------------------------------------------ #
    # 內部
    # ------------------------------------------------------------------ #

    def _query(self, where_clause: str, params: tuple) -> list[EventDTO]:
        # 對 SELECT 開新 connection (避免多執行緒下用同一個)
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.execute(
                "SELECT id, timestamp, track_id, class_name, duration_seconds, "
                "bbox_json, clip_path, camera_id FROM alert_events " + where_clause,
                params,
            )
            results = []
            for row in cur.fetchall():
                results.append(EventDTO(
                    id=row[0],
                    timestamp=row[1],
                    track_id=row[2],
                    class_name=row[3],
                    duration_seconds=row[4],
                    bbox=json.loads(row[5]),
                    clip_path=row[6],
                    camera_id=row[7],
                ))
            return results
        finally:
            conn.close()
