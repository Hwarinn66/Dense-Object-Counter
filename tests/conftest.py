from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera.camera_manager import CameraUnavailable, Snapshot
from config import settings


@pytest.fixture
def cfg(tmp_path):
    return replace(settings, DETECTOR="opencv", START_MODE="dop", ROI_X1=.1, ROI_Y1=.1, ROI_X2=.9, ROI_Y2=.9,
                   ROI_CALIBRATED=True, OUTPUT_DIR=tmp_path/"output", DEBUG_DIR=tmp_path/"debug",
                   CAMERA_RETRY_DELAY=.02, CAMERA_STALE_SECONDS=.1, PREVIEW_FPS=30,
                   TILE_SIZE=256, YOLO_IMAGE_SIZE=256, MORPH_ITERATIONS=0,
                   AUTO_STILL_SECONDS=.1, AUTO_SAMPLE_FPS=50)


class FakeCamera:
    def __init__(self, frame=None):
        self.frame = frame if frame is not None else np.zeros((200, 300, 3), np.uint8)
        self.connected = True
        self.started = self.stopped = False
        self.snapshots = 0

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def status(self):
        return {"camera_connected": self.connected,
                "camera_state": "connected" if self.connected else "reconnecting",
                "camera_resolution": {"width": self.frame.shape[1], "height": self.frame.shape[0]}}

    def get_preview(self):
        return 1, None

    def get_frame(self):
        if not self.connected:
            raise CameraUnavailable("Disconnected")
        return self.frame.copy()

    def take_snapshot(self):
        if not self.connected:
            raise CameraUnavailable("Disconnected")
        self.snapshots += 1
        return Snapshot(self.frame.copy(), "video_stream", [])
