"""draw_roi.py - 互動式平交道淨空區 (ROI) 標繪工具

依規劃文件 §5.2 設計:
1. 連接串流 (或讀本地影片/影像), 顯示第一幀
2. 使用者用滑鼠左鍵點擊多邊形頂點
3. 按右鍵或 Enter 完成多邊形, 寫入 config/roi_config.json
4. 按 'r' 重置重畫, 按 'q' 取消離開

用法:
    python src/draw_roi.py --source <URL or video path>
    python src/draw_roi.py --source video.mp4 --output config/roi_config.json
    python src/draw_roi.py --camera 0          # 本機 USB 鏡頭

輸出 JSON 格式:
    {
        "vertices": [[x1, y1], [x2, y2], ...],
        "frame_width": 704,
        "frame_height": 480,
        "source_label": "https://trafficvideo3..."
    }
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class ROIDrawer:
    """互動式多邊形繪製器."""

    WINDOW_NAME = "Draw ROI - left-click=add vertex, right-click=finish, r=reset, q=quit"

    def __init__(self, frame: np.ndarray, source_label: str = "") -> None:
        self.original_frame = frame.copy()
        self.source_label = source_label
        self.height, self.width = frame.shape[:2]
        self.vertices: list[tuple[int, int]] = []
        self.finished = False
        self.cancelled = False

    def run(self) -> list[tuple[int, int]] | None:
        """執行互動繪製. 返回頂點列表, 或 None (取消)."""
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        while True:
            display = self._render()
            cv2.imshow(self.WINDOW_NAME, display)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                self.cancelled = True
                break
            elif key == ord("r"):
                logger.info("Reset: clearing all vertices")
                self.vertices.clear()
                self.finished = False
            elif key in (13, 10):  # Enter
                if len(self.vertices) >= 3:
                    self.finished = True
                    break
                else:
                    logger.warning("Need at least 3 vertices, got %d", len(self.vertices))
            if self.finished:
                break

        cv2.destroyWindow(self.WINDOW_NAME)
        if self.cancelled or not self.vertices:
            return None
        return self.vertices

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.vertices.append((x, y))
            logger.info("Added vertex %d: (%d, %d)", len(self.vertices), x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self.vertices) >= 3:
                self.finished = True
            else:
                logger.warning("Need at least 3 vertices to finish, got %d", len(self.vertices))

    def _render(self) -> np.ndarray:
        """繪製當前狀態 (頂點 + 多邊形預覽 + 說明文字)."""
        display = self.original_frame.copy()
        # 已存在的頂點
        for i, (x, y) in enumerate(self.vertices):
            cv2.circle(display, (x, y), 5, (0, 255, 255), -1)
            cv2.putText(display, str(i + 1), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        # 連線
        if len(self.vertices) >= 2:
            pts = np.array(self.vertices, dtype=np.int32)
            cv2.polylines(display, [pts], isClosed=(len(self.vertices) >= 3),
                          color=(0, 255, 0), thickness=2)
        # 預覽填充 (半透明)
        if len(self.vertices) >= 3:
            overlay = display.copy()
            cv2.fillPoly(overlay, [np.array(self.vertices, dtype=np.int32)], (0, 255, 0))
            display = cv2.addWeighted(overlay, 0.25, display, 0.75, 0)
        # 操作說明
        info = f"Vertices: {len(self.vertices)} | L-click=add, R-click=finish, r=reset, q=quit"
        cv2.putText(display, info, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return display


def grab_first_frame(source: str | int) -> tuple[np.ndarray, str] | None:
    """從來源取得第一幀 (供標繪用)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source)
        return None
    # 對串流, 可能要等幾幀才穩定
    frame = None
    for _ in range(10):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
    cap.release()
    if frame is None:
        return None
    return frame, str(source)


def save_roi(vertices: list[tuple[int, int]], frame: np.ndarray,
             source_label: str, output_path: Path) -> None:
    """寫入 JSON 設定檔."""
    data = {
        "vertices": [[int(x), int(y)] for x, y in vertices],
        "frame_width": int(frame.shape[1]),
        "frame_height": int(frame.shape[0]),
        "source_label": source_label,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Saved ROI config to %s", output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw safety zone polygon on a CCTV / video frame")
    parser.add_argument("--source", help="串流 URL 或本地影片/影像路徑")
    parser.add_argument("--camera", type=int, help="本機相機索引 (例如 0)")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent.parent / "config" / "roi_config.json",
                        help="輸出 JSON 路徑")
    args = parser.parse_args()

    if args.camera is not None:
        source: str | int = args.camera
    elif args.source:
        source = args.source
    else:
        parser.error("Must specify either --source <path/URL> or --camera <index>")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    result = grab_first_frame(source)
    if result is None:
        logger.error("Failed to grab a frame from source")
        return 2
    frame, src_label = result
    logger.info("Frame: %dx%d", frame.shape[1], frame.shape[0])

    drawer = ROIDrawer(frame, source_label=src_label)
    vertices = drawer.run()

    if vertices is None:
        logger.info("Cancelled, no output written")
        return 1

    save_roi(vertices, frame, src_label, args.output)
    print(f"\nROI saved: {len(vertices)} vertices -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
