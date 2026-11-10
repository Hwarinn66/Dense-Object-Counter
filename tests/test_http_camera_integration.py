"""Real OpenCV/FFmpeg -> HTTP MJPEG -> Uvicorn, using synthetic local camera."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import threading
import time

import cv2
import httpx
import numpy as np
import uvicorn

from app import create_app
from detection.opencv_detector import OpenCVDetector


def eventually(predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except (httpx.HTTPError, ConnectionError):
            pass
        time.sleep(.05)
    raise AssertionError("HTTP integration did not reach expected state")


def test_http_stream_count_500_disconnect_and_reconnect(cfg, monkeypatch):
    # Local test traffic must stay on loopback, including urllib still requests.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    frame = np.zeros((1100,1350,3),np.uint8)
    for row in range(20):
        for col in range(25):
            cv2.circle(frame,(28+col*53,28+row*53),10,(255,0,0),-1)
    ok,jpeg = cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,95])
    assert ok
    payload = jpeg.tobytes()
    online, stopping = threading.Event(), threading.Event()
    online.set()
    class CameraHandler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            if not online.is_set():
                self.send_error(503); return
            if self.path == "/snapshot":
                self.send_response(200); self.send_header("Content-Type","image/jpeg")
                self.send_header("Content-Length",str(len(payload))); self.end_headers()
                self.wfile.write(payload); return
            self.send_response(200)
            self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while online.is_set() and not stopping.is_set():
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(payload)).encode()+b"\r\n\r\n"+payload+b"\r\n")
                    self.wfile.flush(); stopping.wait(.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
    http_camera = ThreadingHTTPServer(("127.0.0.1",0),CameraHandler)
    camera_thread = threading.Thread(target=http_camera.serve_forever,daemon=True)
    camera_thread.start()
    camera_url = f"http://127.0.0.1:{http_camera.server_port}"
    cfg = replace(cfg, CAMERA_SOURCE=camera_url+"/video", SNAPSHOT_URL=camera_url+"/snapshot",
                  ROI_X1=0,ROI_Y1=0,ROI_X2=1,ROI_Y2=1,CAMERA_STALE_SECONDS=1,
                  CAMERA_OPEN_TIMEOUT_MS=1000,CAMERA_READ_TIMEOUT_MS=1000,
                  CAMERA_RETRY_DELAY=.2,AUTO_STILL_SECONDS=.3)
    app = create_app(cfg,detector=OpenCVDetector(cfg))
    server = uvicorn.Server(uvicorn.Config(app,log_level="error",lifespan="on",ws="none"))
    listener = socket.socket()
    listener.bind(("127.0.0.1",0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server_thread = threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
    server_thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}",timeout=5,trust_env=False) as client:
            eventually(lambda: client.get("/api/status").json()["camera_connected"])
            with client.stream("GET","/video_feed") as response:
                assert response.status_code == 200
                assert b"--frame" in next(response.iter_bytes())
            result = eventually(lambda: client.get("/api/status").json()["last_result"])
            assert result["success"] and result["count"] == 500
            assert result["snapshot_source"] == "still_endpoint"
            assert result["image_resolution"] == {"width":1350,"height":1100}
            assert client.get(result["image_url"]).content.startswith(b"\xff\xd8")
            online.clear()
            eventually(lambda: not client.get("/api/status").json()["camera_connected"])
            assert client.get("/").status_code == 200
            eventually(lambda: client.get("/api/status").json()["auto"]["state"] == "camera_unavailable")
            online.set()
            eventually(lambda: client.get("/api/status").json()["camera_connected"])
            assert client.post("/api/reset").status_code == 200
    finally:
        stopping.set(); online.clear()
        server.should_exit = True
        server_thread.join(10)
        http_camera.shutdown(); http_camera.server_close()
        camera_thread.join(2); listener.close()
    assert not server_thread.is_alive()
