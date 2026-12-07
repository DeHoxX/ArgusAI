"""Live ingest tests: local simulated HTTP MJPEG stream, reconnect backoff, health, and frame-drop."""

from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from services.ingest.pipeline import ClipRingBuffer, LiveStreamIngestor


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_live_mjpeg_stream_reconnect_backoff_and_frame_drop(tmp_path: Path) -> None:
    del tmp_path
    conn_counter = {"n": 0}

    class MjpegHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            conn_counter["n"] += 1
            # First two connections intentionally drop to exercise exponential backoff
            if conn_counter["n"] <= 2:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            for idx in range(10):
                img = np.full((120, 160, 3), 30, dtype=np.uint8)
                cv2.rectangle(img, (10 + idx * 10, 30), (35 + idx * 10, 90), (210, 90, 30), -1)
                ok, jpg = cv2.imencode(".jpg", img)
                assert ok
                part = (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg.tobytes()
                    + b"\r\n"
                )
                self.wfile.write(part)
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), MjpegHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ingestor = LiveStreamIngestor(base_backoff_sec=0.02, max_backoff_sec=0.2, max_retries=4)
        ring = ClipRingBuffer(max_frames=20, fps=5.0)
        # queue_capacity=4 forces bounded frame-drop policy after >4 sampled frames
        queue, health = ingestor.ingest_stream(
            site_id="site-live",
            feed_id="feed-mjpg-1",
            source_type="web_stream",
            source_uri=f"http://127.0.0.1:{port}/stream.mjpg",
            max_frames=8,
            queue_capacity=4,
            ring_buffer=ring,
        )
        assert health.status == "active"
        assert health.reconnect_attempts == 2
        assert health.backoff_history_sec == [0.02, 0.04]
        assert health.frames_decoded == 8
        assert health.frames_dropped >= 2
        assert len(queue) == 4
    finally:
        srv.shutdown()
        srv.server_close()
