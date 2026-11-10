from dataclasses import replace
import io
import threading
import time

import cv2
import numpy as np
import pytest

from camera.camera_manager import CameraManager, CameraUnavailable


def wait_until(predicate, timeout=2):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate(): return
        time.sleep(.005)
    raise AssertionError("Timed out")


def test_reconnect_single_owner_and_shutdown(cfg):
    opened=[]
    class Capture:
        def __init__(self, broken):
            self.broken=broken; self.released=False; self.calls=[]
        def isOpened(self): return True
        def read(self):
            self.calls.append(threading.current_thread().name)
            time.sleep(.005)
            return (False,None) if self.broken else (True,np.ones((50,80,3),np.uint8))
        def release(self): self.released=True; self.calls.append(threading.current_thread().name)
    def factory(source):
        cap=Capture(not opened); opened.append(cap); return cap
    cam=CameraManager("test",cfg,capture_factory=factory)
    try:
        cam.start(); cam.start()
        wait_until(lambda:cam.status()["camera_connected"])
        assert len(opened)==2 and opened[0].released
        frame=cam.get_frame(); frame[:]=255
        assert cam.get_frame().mean()==1
        assert cam.status()["camera_resolution"]=={"width":80,"height":50}
    finally: cam.stop()
    assert all(c.released for c in opened)
    assert all(name=="camera-capture" for c in opened for name in c.calls)
    assert cam.status()["camera_state"]=="disconnected"
    with pytest.raises(CameraUnavailable): cam.get_frame()


def primed_camera(cfg):
    cam=CameraManager(0,cfg)
    with cam.lock:
        cam.latest_frame=np.zeros((100,160,3),np.uint8)
        cam._resolution={"width":160,"height":100}
        cam._state="connected"; cam._last_frame_at=time.monotonic()
    return cam


def test_stale_frame_not_counted(cfg):
    cam=primed_camera(cfg)
    cam._last_frame_at=time.monotonic()-10
    assert not cam.status()["camera_connected"]
    assert cam.status()["camera_state"]=="reconnecting"
    with pytest.raises(CameraUnavailable): cam.get_frame()


def test_high_res_snapshot_and_aspect_mismatch(cfg,monkeypatch):
    cfg=replace(cfg,SNAPSHOT_URL="http://camera/still",CAMERA_STALE_SECONDS=10)
    cam=primed_camera(cfg)
    _, data=cv2.imencode(".png",np.zeros((1000,1600,3),np.uint8))
    monkeypatch.setattr("camera.camera_manager.urlopen",lambda *a,**k:io.BytesIO(data.tobytes()))
    snapshot=cam.take_snapshot()
    assert snapshot.image.shape==(1000,1600,3) and snapshot.source=="still_endpoint"
    _,data=cv2.imencode(".png",np.zeros((120,160,3),np.uint8))
    fallback=cam.take_snapshot()
    assert fallback.source=="video_stream" and fallback.warnings
    cam.cfg=replace(cfg,SNAPSHOT_FALLBACK_TO_STREAM=False)
    with pytest.raises(CameraUnavailable): cam.take_snapshot()
    cam.cfg=replace(cfg,SNAPSHOT_ROI=(.1,.1,.9,.9))
    assert cam.take_snapshot().source=="still_endpoint"


def test_snapshot_http_failure_does_not_return_stale(cfg,monkeypatch):
    cam=primed_camera(replace(cfg,SNAPSHOT_URL="http://camera/still"))
    def failed(*a,**k):
        cam._last_frame_at=time.monotonic()-10
        raise TimeoutError()
    monkeypatch.setattr("camera.camera_manager.urlopen",failed)
    with pytest.raises(CameraUnavailable): cam.take_snapshot()


def test_http_capture_sets_timeouts_at_open(cfg,monkeypatch):
    calls=[]
    class Capture:
        def isOpened(self): return False
    monkeypatch.setattr(cv2,"VideoCapture",lambda *args:(calls.append(args) or Capture()))
    cam=CameraManager("http://camera:8080/video",cfg)
    cam._open_capture()
    assert calls==[("http://camera:8080/video",cv2.CAP_FFMPEG,[
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,cfg.CAMERA_OPEN_TIMEOUT_MS,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,cfg.CAMERA_READ_TIMEOUT_MS])]
