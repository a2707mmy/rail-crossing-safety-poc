"""WebDashboard - 即時監控 Web 介面 (FastAPI)

依規劃文件 §5.3 設計, 採 MJPEG over HTTP 推流 (相容性最佳, <img> 直接顯示):
- GET /                      簡易 HTML 監控頁
- GET /stream                MJPEG 影像流 (即時看)
- GET /api/events?limit=N    最近 N 筆警報事件 (JSON)
- GET /api/events/{id}/clip  下載/串流剪輯 mp4

伺服器在獨立 Thread 中跑 uvicorn, 不阻塞主推論迴圈.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from src.alert_manager import BaseNotifier
from src.event_store import EventStore
from src.models import AlertEvent, AnalyzedState


logger = logging.getLogger(__name__)


HTML_PAGE = """<!doctype html>
<html lang="zh-TW">
<head>
<meta charset="utf-8">
<title>RailCrossing PoC — 即時監控</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #1a1a1a; color: #e0e0e0; margin: 0; padding: 16px; }
  h1 { color: #4fc3f7; margin: 0 0 12px; font-size: 20px; }
  .container { display: grid; grid-template-columns: 1fr 380px; gap: 16px; }
  .stream-box { background: #000; border: 1px solid #333; }
  .stream-box img { width: 100%; display: block; }
  .events-box { background: #222; border: 1px solid #333; padding: 12px;
                max-height: 80vh; overflow-y: auto; }
  .event { padding: 8px; border-bottom: 1px solid #333; font-size: 13px; }
  .event:last-child { border-bottom: none; }
  .ts { color: #888; font-size: 11px; }
  .class { color: #ffb74d; font-weight: bold; }
  .duration { color: #f06292; }
  .id { color: #4fc3f7; }
  .clip-link { color: #81c784; text-decoration: none; font-size: 11px; }
  .clip-link:hover { text-decoration: underline; }
  .empty { color: #555; padding: 20px; text-align: center; }
  .status { font-size: 12px; color: #888; margin-top: 8px; }
</style>
</head>
<body>
<h1>🚧 RailCrossing PoC — 即時平交道監控</h1>
<div class="container">
  <div class="stream-box">
    <img src="/stream" alt="Live stream loading...">
  </div>
  <div>
    <h2 style="margin:0 0 8px;font-size:14px;color:#aaa;">最近警報事件</h2>
    <div class="events-box" id="events">
      <div class="empty">載入中...</div>
    </div>
    <div class="status" id="status"></div>
  </div>
</div>
<script>
async function fetchEvents() {
  try {
    const resp = await fetch('/api/events?limit=50');
    const events = await resp.json();
    const box = document.getElementById('events');
    if (events.length === 0) {
      box.innerHTML = '<div class="empty">尚無警報事件</div>';
    } else {
      box.innerHTML = events.map(e => `
        <div class="event">
          <div class="ts">${e.timestamp}</div>
          <span class="class">${e.class_name}</span>
          <span class="id">#${e.track_id}</span>
          停留 <span class="duration">${e.duration_seconds.toFixed(1)}s</span>
          ${e.clip_path ? `<br><a class="clip-link" href="/api/events/${e.id}/clip" target="_blank">▶ 觀看剪輯</a>` : ''}
        </div>
      `).join('');
    }
    document.getElementById('status').textContent = `共 ${events.length} 筆 · 最後更新 ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    document.getElementById('status').textContent = '事件 API 連線失敗';
  }
}
fetchEvents();
setInterval(fetchEvents, 3000);
</script>
</body>
</html>
"""


class WebDashboard(BaseNotifier):
    """FastAPI Web 監控儀表板.

    Args:
        event_store: 用於查詢歷史事件
        host: 監聽主機
        port: 監聽埠
        jpeg_quality: MJPEG 推流的 JPEG 壓縮品質 (0-100)
        stream_fps: 推流節流, 避免吃太多頻寬 (主迴圈 30fps 但推流 10fps 就夠用)
    """

    def __init__(
        self,
        event_store: EventStore,
        host: str = "127.0.0.1",
        port: int = 8000,
        jpeg_quality: int = 70,
        stream_fps: float = 10.0,
    ) -> None:
        self.event_store = event_store
        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self.stream_interval = 1.0 / stream_fps if stream_fps > 0 else 0.1

        # 共享狀態: 最新一幀 JPEG bytes
        self._latest_jpeg: bytes | None = None
        self._jpeg_lock = threading.Lock()

        self.app = self._build_app()
        self._server: uvicorn.Server | None = None
        self._server_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ #
    # BaseNotifier 介面
    # ------------------------------------------------------------------ #

    def on_frame(self, frame: np.ndarray, state: AnalyzedState) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._jpeg_lock:
            self._latest_jpeg = data

    def on_alert(self, event: AlertEvent) -> None:
        # 事件由 EventStore 統一儲存, WebDashboard 從那邊查
        # 若 EventStore 未訂閱, 此處不主動處理 (避免重複/競爭)
        pass

    def close(self) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # 服務管理
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        if self._server is not None:
            logger.warning("WebDashboard already started")
            return
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._server_thread = threading.Thread(
            target=self._server.run, name="WebDashboard", daemon=True,
        )
        self._server_thread.start()
        # 等啟動完成
        for _ in range(50):
            if self._server.started:
                break
            time.sleep(0.05)
        logger.info("WebDashboard listening on http://%s:%d", self.host, self.port)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._server_thread is not None:
            self._server_thread.join(timeout=3.0)
            if self._server_thread.is_alive():
                logger.warning("WebDashboard thread did not exit cleanly")
        self._server = None
        self._server_thread = None
        logger.info("WebDashboard stopped")

    # ------------------------------------------------------------------ #
    # FastAPI app construction
    # ------------------------------------------------------------------ #

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="RailCrossing PoC Dashboard", docs_url=None, redoc_url=None)

        @app.get("/", response_class=HTMLResponse)
        async def index() -> HTMLResponse:
            return HTMLResponse(HTML_PAGE)

        @app.get("/stream")
        async def stream():
            """MJPEG 即時影像流."""
            async def gen():
                boundary = b"--frame"
                while True:
                    with self._jpeg_lock:
                        data = self._latest_jpeg
                    if data is not None:
                        yield boundary + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " + \
                              str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                    await asyncio.sleep(self.stream_interval)

            return StreamingResponse(
                gen(),
                media_type="multipart/x-mixed-replace; boundary=frame",
            )

        @app.get("/api/events")
        async def api_events(limit: int = 50) -> list[dict]:
            events = self.event_store.query_recent(limit=limit)
            return [e.model_dump() for e in events]

        @app.get("/api/events/{event_id}")
        async def api_event_by_id(event_id: int) -> dict:
            evt = self.event_store.query_by_id(event_id)
            if evt is None:
                raise HTTPException(status_code=404, detail="event not found")
            return evt.model_dump()

        @app.get("/api/events/{event_id}/clip")
        async def api_event_clip(event_id: int):
            evt = self.event_store.query_by_id(event_id)
            if evt is None:
                raise HTTPException(status_code=404, detail="event not found")
            if not evt.clip_path:
                raise HTTPException(status_code=404, detail="no clip recorded for this event")
            clip = Path(evt.clip_path)
            if not clip.exists():
                raise HTTPException(status_code=404, detail=f"clip file missing: {clip}")
            return FileResponse(clip, media_type="video/mp4", filename=clip.name)

        @app.get("/api/health")
        async def health() -> dict:
            return {
                "status": "ok",
                "events_total": self.event_store.count_total(),
                "has_frame": self._latest_jpeg is not None,
            }

        return app
