import asyncio
from dataclasses import replace
import threading
import time

from fastapi.testclient import TestClient
import pytest

from app import create_app
from counting.counter import CountingBusy
from detection.opencv_detector import OpenCVDetector
from conftest import FakeCamera


def eventually(predicate, timeout=5):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        result=predicate()
        if result:
            return result
        time.sleep(.02)
    raise AssertionError("Expected state was not reached")


def test_api_lifecycle_auto_count_reset_and_no_repeat_count(cfg):
    cam=FakeCamera()
    app=create_app(cfg,cam,OpenCVDetector(cfg))
    with TestClient(app) as client:
        assert cam.started
        assert "DENSE OBJECT COUNTER" in client.get("/").text
        assert client.get("/static/app.js").status_code==200
        assert "/static/style.css?v=" in client.get("/").text
        # Susunan diam dihitung otomatis, tanpa request hitung manual.
        result=eventually(lambda:client.get("/api/status").json()["last_result"])
        assert result["count"]==0
        assert client.get(result["image_url"]).content.startswith(b"\xff\xd8")
        assert client.get("/api/status").json()["auto"]["state"]=="waiting_motion"
        time.sleep(.4)
        assert cam.snapshots==1          # susunan yang sama tidak dihitung berulang
        assert client.post("/api/count").status_code==404
        assert client.post("/api/reset").json()["success"]
        eventually(lambda:cam.snapshots==2)   # RESET menghitung ulang susunan yang diam
        moved=cam.frame.copy(); moved[60:140,90:210]=255
        cam.frame=moved
        eventually(lambda:cam.snapshots==3)   # perubahan susunan memicu hitungan baru
        assert not cam.stopped
        cam.connected=False
        eventually(lambda:client.get("/api/status").json()["auto"]["state"]=="camera_unavailable")
        assert client.get("/api/status").json()["camera_state"]=="reconnecting"
        assert cam.snapshots==3
    assert cam.stopped


def test_auto_mode_toggle(cfg):
    cam=FakeCamera()
    with TestClient(create_app(replace(cfg,AUTO_COUNT_ENABLED=False),cam,OpenCVDetector(cfg))) as client:
        assert client.get("/api/status").json()["auto"]["state"]=="off"
        time.sleep(.4)
        assert cam.snapshots==0
        assert client.post("/api/auto/maybe").status_code==400
        assert client.post("/api/auto/on").json()["auto"]["enabled"]
        eventually(lambda:cam.snapshots==1)
        assert not client.post("/api/auto/off").json()["auto"]["enabled"]


def test_missing_model_keeps_dashboard_alive(cfg):
    cfg=replace(cfg,DETECTOR="yolo",MODEL_PATH=cfg.OUTPUT_DIR/"missing.pt")
    with TestClient(create_app(cfg,FakeCamera())) as client:
        status=client.get("/api/status").json()
        assert status["camera_connected"] and not status["detector_loaded"]
        assert status["auto"] is None
        assert client.get("/").status_code==200
        assert client.post("/api/auto/on").status_code==503
        assert client.post("/api/reset").status_code==200


def test_reset_rejected_during_count_but_status_stays_responsive(cfg):
    entered,release=threading.Event(),threading.Event()
    class SlowDetector(OpenCVDetector):
        def detect(self,image):
            entered.set()
            assert release.wait(3)
            return []
    app=create_app(replace(cfg,AUTO_COUNT_ENABLED=False),FakeCamera(),SlowDetector(cfg))
    with TestClient(app) as client:
        results=[]
        worker=threading.Thread(target=lambda:results.append(app.state.session.counter.count()))
        worker.start()
        try:
            assert entered.wait(2)
            assert client.get("/api/status").json()["processing"]
            with pytest.raises(CountingBusy):
                app.state.session.counter.count()
            assert client.post("/api/reset").status_code==409
        finally:
            release.set(); worker.join(3)
        assert results[0]["count"]==0


def test_mjpeg_yields_jpeg_without_detector_call(cfg):
    cam=FakeCamera()
    app=create_app(cfg,cam,OpenCVDetector(cfg))
    endpoint=next(route.endpoint for route in app.routes if route.path=="/video_feed")
    class Request:
        async def is_disconnected(self): return False
    async def read_one():
        response=await endpoint(Request())
        iterator=response.body_iterator
        frame=await anext(iterator)
        await iterator.aclose()
        return response,frame
    response,frame=asyncio.run(read_one())
    assert response.media_type=="multipart/x-mixed-replace; boundary=frame"
    assert frame.startswith(b"--frame\r\nContent-Type: image/jpeg")
    assert b"\xff\xd8" in frame and cam.snapshots==0


def test_unsaved_result_served_and_reset_invalidates(cfg):
    cfg=replace(cfg,SAVE_RESULT=False,SAVE_ORIGINAL=False,AUTO_COUNT_ENABLED=False)
    app=create_app(cfg,FakeCamera(),OpenCVDetector(cfg))
    with TestClient(app) as client:
        url=app.state.session.counter.count()["image_url"]
        assert client.get(url).status_code==200
        client.post("/api/reset")
        assert client.get(url).status_code==404
