"""Mode DOP dan mode baut & mur: pilihan awal, hitungan per jenis, dan pemisahan model."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
import yaml

from app import create_app
from counting.counter import CountingBusy, ObjectCounter, save_image
from counting.modes import BAUT_MUR, DOP
from detection.base_detector import BaseDetector, Detection
from detection.tiled_inference import global_nms
from detection.yolo_detector import YoloDetector
from training import evaluate_counting, prepare_tiles, train
from training.dataset_utils import dataset_mode
from conftest import FakeCamera
from test_yolo_contract import Tensor


class FixedDetector(BaseDetector):
    name = "FIXED"
    group_count = 2

    def __init__(self, detections): self.detections = detections
    def detect(self, image): return self.detections


def fake_yolo(monkeypatch, names, rows=(), called=None):
    class Model:
        task = "detect"
        def predict(self, **kwargs):
            (called if called is not None else {}).update(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=Tensor([r[0] for r in rows]), conf=Tensor([r[1] for r in rows]), cls=Tensor([r[2] for r in rows])))]
    Model.names = names
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: Model()))


def test_bolts_and_nuts_are_counted_separately(cfg):
    detections = [Detection((10,10,60,30),.9,0), Detection((10,50,60,70),.9,0), Detection((58,12,78,32),.8,1)]
    result = ObjectCounter(FakeCamera(), FixedDetector(detections), cfg, BAUT_MUR).count()
    assert [(g["label"], g["count"]) for g in result["groups"]] == [("Baut", 2), ("Mur", 1)]
    assert result["count"] == 3 and result["mode"] == "baut_mur"
    assert sorted(d["label"] for d in result["detections"]) == ["B1", "B2", "M1"]
    assert [d["id"] for d in result["detections"]] == [1, 2, 3]


def test_unknown_group_from_detector_is_ignored(cfg):
    detections = [Detection((10,10,60,30),.9,0), Detection((10,50,60,70),.9,2)]
    assert ObjectCounter(FakeCamera(), FixedDetector(detections), cfg, BAUT_MUR).count()["count"] == 1


def test_nms_between_groups():
    bolt, nut = Detection((0,0,100,40),.9,0), Detection((60,0,100,40),.8,1)
    assert global_nms([bolt, nut], .5, cross_group_iou=.7) == [bolt, nut]          # mur menempel di baut
    same_object = Detection((2,0,100,40),.6,1)
    assert global_nms([bolt, same_object], .5, cross_group_iou=.7) == [bolt]        # satu benda, dua class


def test_each_mode_has_its_own_thresholds(cfg):
    cfg = replace(cfg, BAUT_MUR_NMS_IOU_THRESHOLD=.65, BAUT_MUR_CONF_THRESHOLD=.7)
    crossing = [Detection((0,0,100,100),.9,0), Detection((25,0,125,100),.9,0)]   # IoU 0.6
    assert len(global_nms(crossing, BAUT_MUR.configure(cfg).NMS_IOU_THRESHOLD)) == 2
    assert len(global_nms(crossing, DOP.configure(cfg).NMS_IOU_THRESHOLD)) == 1
    assert BAUT_MUR.configure(cfg).CONF_THRESHOLD == .7 and DOP.configure(cfg).CONF_THRESHOLD == cfg.CONF_THRESHOLD


def test_mode_settings_do_not_change_dop(cfg):
    assert DOP.configure(cfg) == cfg
    changed = BAUT_MUR.configure(cfg)
    assert changed.MODEL_PATH == cfg.BAUT_MUR_MODEL_PATH != cfg.MODEL_PATH and changed.DETECTOR == "yolo"


@pytest.mark.parametrize("names,bolts", [({0:"baut",1:"baut_socket",2:"grub_screw",3:"mur"},3), ({0:"mur",1:"baut"},1)])
def test_yolo_classes_are_mapped_to_groups(cfg, monkeypatch, tmp_path, names, bolts):
    path, called = tmp_path/"baut_mur.pt", {}; path.touch()
    fake_yolo(monkeypatch, names, [((i*20,0,i*20+10,10),.9,i) for i in names], called)
    detector = YoloDetector(replace(cfg, MODEL_PATH=path), BAUT_MUR)
    groups = [d.class_id for d in detector.detect(np.zeros((64,64,3),np.uint8))]
    assert groups.count(0) == bolts and groups.count(1) == 1
    assert called["agnostic_nms"] is False and called["classes"] == sorted(names)


@pytest.mark.parametrize("mode,names", [(BAUT_MUR,{0:"object"}), (BAUT_MUR,{0:"baut"}), (BAUT_MUR,{0:"baut",1:"mur",2:"person"}), (DOP,{0:"baut",1:"mur"})])
def test_model_of_another_mode_is_rejected(cfg, monkeypatch, tmp_path, mode, names):
    path = tmp_path/"model.pt"; path.touch()
    fake_yolo(monkeypatch, names)
    with pytest.raises(ValueError, match="bukan model untuk mode"):
        YoloDetector(replace(cfg, MODEL_PATH=path), mode)


def test_page_starts_with_choice_and_nothing_is_counted_before_it(cfg):
    cam = FakeCamera()
    cfg = replace(cfg, START_MODE=None, AUTO_COUNT_ENABLED=False)
    with TestClient(create_app(cfg, cam, FixedDetector([Detection((10,10,60,30),.9,0)]))) as client:
        page = client.get("/").text
        assert "Hitung DOP" in page and "Hitung Baut &amp; Mur" in page
        status = client.get("/api/status").json()
        assert status["status"] == "choose_mode" and status["mode"] is None and status["auto"] is None
        assert client.post("/api/auto/on").status_code == 503 and client.post("/api/reset").status_code == 200
        assert client.post("/api/mode/pipa").status_code == 404
        assert client.post("/api/mode/baut_mur").json() == {
            "success": True, "mode": "baut_mur", "detector_loaded": True, "detector_error": None}
        client.app.state.session.counter.count()
        status = client.get("/api/status").json()
        assert [g["label"] for g in status["last_result"]["groups"]] == ["Baut", "Mur"]
        client.post("/api/mode/dop")
        status = client.get("/api/status").json()
        assert status["mode"] == "dop" and status["last_result"] is None   # hasil mode lama tidak terbawa


def test_missing_model_reports_path_and_other_mode_still_works(cfg):
    cfg = replace(cfg, BAUT_MUR_MODEL_PATH=cfg.OUTPUT_DIR/"baut_mur.pt")
    with TestClient(create_app(cfg, FakeCamera())) as client:
        ready = {m["key"]: m["model_ready"] for m in client.get("/api/status").json()["modes"]}
        assert ready == {"dop": True, "baut_mur": False}
        assert client.post("/api/auto/off").json()["success"]
        body = client.post("/api/mode/baut_mur").json()
        assert not body["detector_loaded"] and "baut_mur.pt" in body["detector_error"]
        assert client.get("/api/status").json()["status"] == "detector_unavailable"
        assert client.post("/api/mode/dop").json()["detector_loaded"]
        assert client.get("/api/status").json()["auto"]["enabled"] is False   # pilihan AUTO tetap


def test_mode_cannot_change_during_count(cfg):
    entered, release = threading.Event(), threading.Event()
    class Slow(FixedDetector):
        def detect(self, image):
            entered.set(); assert release.wait(3); return []
    app = create_app(replace(cfg, AUTO_COUNT_ENABLED=False), FakeCamera(), Slow([]))
    with TestClient(app) as client:
        old = app.state.session.counter
        worker = threading.Thread(target=old.count); worker.start()
        try:
            assert entered.wait(2)
            assert client.post("/api/mode/baut_mur").status_code == 409
            assert client.get("/api/status").json()["mode"] == "dop"
        finally:
            release.set(); worker.join(3)
        assert client.post("/api/mode/baut_mur").status_code == 200
        with pytest.raises(CountingBusy): old.count()   # auto-trigger lama tidak bisa menghitung lagi


def bolt_nut_dataset(tmp_path):
    root = tmp_path/"dataset"
    for split in ("train","val"):
        for kind in ("images","labels"): (root/kind/split).mkdir(parents=True)
        save_image(root/"images"/split/"a.png", np.zeros((300,300,3),np.uint8))
        (root/"labels"/split/"a.txt").write_text("0 0.2 0.2 0.1 0.1\n1 0.8 0.8 0.1 0.1\n1 0.8 0.2 0.1 0.1\n")
    path = root/"dataset.yaml"
    path.write_text(yaml.safe_dump({"path":str(root),"train":"images/train","val":"images/val","names":{0:"baut",1:"mur"}}))
    return path


def test_bolt_nut_training_never_touches_dop_model(tmp_path, monkeypatch, cfg):
    data, models = bolt_nut_dataset(tmp_path), tmp_path/"models"; models.mkdir()
    (models/"best.pt").write_bytes(b"dop")
    monkeypatch.setattr(train, "settings", replace(cfg, RUNS_DIR=tmp_path/"runs", MODEL_PATH=models/"best.pt",
                                                   BAUT_MUR_MODEL_PATH=models/"baut_mur.pt"))
    captured = {}
    class Model:
        task = "detect"
        def train(self, **kwargs):
            captured.update(kwargs)
            best = Path(kwargs["project"])/"fit/weights/best.pt"
            best.parent.mkdir(parents=True); best.write_bytes(b"baut mur")
            self.trainer = SimpleNamespace(best=best)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda p: Model()))
    monkeypatch.setattr(sys, "argv", ["train.py","--data",str(data)])      # tanpa --mode pun aman
    train.main()
    assert captured["single_cls"] is False
    assert (models/"best.pt").read_bytes() == b"dop" and (models/"baut_mur.pt").read_bytes() == b"baut mur"
    monkeypatch.setattr(sys, "argv", ["train.py","--mode","dop","--data",str(data)])
    with pytest.raises(SystemExit): train.main()


def test_tiles_and_evaluation_keep_classes_apart(tmp_path, monkeypatch):
    data, tiled, out = bolt_nut_dataset(tmp_path), tmp_path/"tiles", tmp_path/"evaluation"
    monkeypatch.setattr(sys, "argv", ["prepare_tiles.py","--data",str(data),"--output",str(tiled),"--tile-size","512"])
    prepare_tiles.main()
    label = next((tiled/"labels/val").glob("*.txt")).read_text()
    assert [line.split()[0] for line in label.splitlines()] == ["0","1","1"]
    # Total benar (3) tetapi satu mur terbaca sebagai baut: tetap harus dinilai salah.
    detections = [Detection((45,45,75,75),.9,0), Detection((225,225,255,255),.9,1), Detection((225,45,255,75),.9,0)]
    monkeypatch.setattr(evaluate_counting, "create_detector", lambda cfg, mode: FixedDetector(detections))
    monkeypatch.setattr(sys, "argv", ["evaluate_counting.py","--data",str(data),"--split","val","--scope","full","--output",str(out)])
    evaluate_counting.main()
    report = json.loads((out/"summary.json").read_text())
    assert report["overall"]["mean_signed_error"] == 0 and report["overall"]["exact_count_accuracy"] == 0
    assert report["by_group"]["baut"]["mean_signed_error"] == 1 and report["by_group"]["mur"]["mean_signed_error"] == -1


def test_dataset_classes_choose_mode():
    assert dataset_mode({"names":["object"]}) is DOP
    assert dataset_mode({"names":{0:"baut",1:"baut_socket",2:"grub_screw",3:"mur"}}) is BAUT_MUR
    for names in ({0:"baut"}, {0:"object",1:"mur"}, {1:"object"}, None):
        with pytest.raises(ValueError): dataset_mode({"names":names})
