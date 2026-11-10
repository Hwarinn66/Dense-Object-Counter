from dataclasses import replace

import cv2
import numpy as np
import pytest

from counting.counter import ObjectCounter
from counting.roi import roi_bounds
from detection.base_detector import BaseDetector, Detection
from detection.opencv_detector import OpenCVDetector
from detection.tiled_inference import global_nms, make_tiles, run_inference
from conftest import FakeCamera


@pytest.mark.parametrize("width,height,size", [(1025,1025,1024),(3840,2160,1024),(91,71,256),(2048,900,1024)])
def test_tiles_cover_every_pixel(width, height, size):
    cover = np.zeros((height, width), np.uint8)
    tiles = make_tiles(width, height, size, .15)
    for tile in tiles:
        cover[tile.y1:tile.y2, tile.x1:tile.x2] = 1
        assert 0 < tile.x2-tile.x1 <= size
    assert cover.all()
    assert len({(t.x1,t.y1) for t in tiles}) == len(tiles)


def test_global_nms_removes_duplicate_preserves_neighbors():
    detections = [Detection((10,10,30,30), .95, tile_id=0),
                  Detection((11,10,31,30), .90, tile_id=1),
                  Detection((30,10,50,30), .92, tile_id=1)]
    assert len(global_nms(detections,.5,.85)) == 2


def test_seam_fragment_suppressed_only_across_tiles():
    full = Detection((10,10,60,60), .8, tile_id=0)
    cut = Detection((50,10,60,60), .99, tile_id=1, seam_clipped=True)
    assert global_nms([cut,full], .5, .85) == [full]
    assert len(global_nms([replace(cut,tile_id=0),full], .5, .85)) == 2
    assert len(global_nms([replace(cut,seam_clipped=False),full], .5, .85)) == 2


def test_global_has_no_300_or_500_cap():
    detections = [Detection((i*20,10,i*20+10,20), .9) for i in range(701)]
    assert len(global_nms(detections, .5)) == 701


def test_real_crops_coordinate_transform_and_500_synthetic_objects(cfg):
    image = np.zeros((1100,1350,3), np.uint8)
    for row in range(20):
        for col in range(25):
            cv2.circle(image, (28+col*53, 28+row*53), 10, (255,0,0), -1)
    class SyntheticTileDetector(OpenCVDetector):
        supports_tiling = True
    detector = SyntheticTileDetector(replace(cfg, CONTOUR_MIN_AREA=0))
    result = run_inference(image, detector, cfg)
    assert len(result["raw"]) > 500
    assert len(result["merged"]) == 500
    centers = sorted((round((d.bbox[0]+d.bbox[2])/2-.5), round((d.bbox[1]+d.bbox[3])/2-.5)) for d in result["merged"])
    assert centers == sorted((28+col*53,28+row*53) for row in range(20) for col in range(25))


def test_roi_crop_prevents_outside_detection_and_restores_frame_coordinates(cfg):
    frame = np.zeros((200,300,3), np.uint8)
    cv2.rectangle(frame,(3,5),(20,18),(255,0,0),-1)  # entirely outside
    cv2.rectangle(frame,(40,50),(60,75),(255,0,0),-1)
    cv2.rectangle(frame,(210,140),(225,159),(255,0,0),-1)
    counter = ObjectCounter(FakeCamera(frame), OpenCVDetector(cfg), cfg)
    result = counter.count()
    assert result["count"] == 2
    assert result["detections"][0]["bbox"] == [40.,50.,61.,76.]
    assert [d["id"] for d in result["detections"]] == [1,2]
    assert result["image_resolution"] == {"width":300,"height":200}
    assert (cfg.OUTPUT_DIR / result["image_url"].split("/")[-1]).is_file()
    assert result["timings"]["total"] >= result["timings"]["inference"]
    before = len(list(cfg.OUTPUT_DIR.iterdir()))
    counter.reset()
    assert counter.last_result() is None
    assert len(list(cfg.OUTPUT_DIR.iterdir())) == before


def test_roi_edge_and_negative_frame(cfg):
    frame = np.zeros((200,300,3), np.uint8)
    cv2.rectangle(frame,(20,50),(40,90),(255,0,0),-1)  # straddles left ROI edge
    result = ObjectCounter(FakeCamera(frame),OpenCVDetector(cfg),cfg).count()
    assert result["count"] == 0
    assert result["excluded_roi_edge_count"] == 1
    assert ObjectCounter(FakeCamera(),OpenCVDetector(cfg),cfg).count()["count"] == 0


def test_memory_only_result_and_debug(cfg):
    cfg = replace(cfg,SAVE_RESULT=False,SAVE_ORIGINAL=False,DEBUG=True)
    counter = ObjectCounter(FakeCamera(),OpenCVDetector(cfg),cfg)
    a,b = counter.count(),counter.count()
    assert a["result_id"] != b["result_id"]
    assert a["image_url"].startswith("/api/result_image/")
    assert counter.latest_jpeg(a["result_id"]) is None
    assert counter.latest_jpeg(b["result_id"]).startswith(b"\xff\xd8")
    assert (cfg.DEBUG_DIR / b["result_id"] / "merged_detections.json").is_file()
    assert (cfg.DEBUG_DIR / b["result_id"] / "final_result.json").is_file()
    assert list(cfg.OUTPUT_DIR.iterdir()) == []


def test_counter_recovers_after_inference_exception(cfg):
    class BrokenDetector(BaseDetector):
        def detect(self, image):
            raise RuntimeError("fault")
    counter=ObjectCounter(FakeCamera(),BrokenDetector(),cfg)
    with pytest.raises(RuntimeError): counter.count()
    assert not counter.busy
    counter.detector=OpenCVDetector(cfg)
    assert counter.count()["count"] == 0


@pytest.mark.parametrize("change", [dict(ROI_X1=.95),dict(TILE_OVERLAP=1),dict(YOLO_IMAGE_SIZE=641),dict(PREVIEW_FPS=0)])
def test_bad_configuration_fails_early(cfg,change):
    with pytest.raises(ValueError): replace(cfg,**change).validate()


def test_still_roi_is_independent(cfg):
    custom=replace(cfg,SNAPSHOT_ROI=(.2,.2,.8,.8))
    assert roi_bounds((100,100,3),custom,"still_endpoint") == (20,20,80,80)
