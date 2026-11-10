from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from counting.counter import save_image
from training import evaluate_counting, prepare_tiles, train
from training.dataset_utils import validate_dataset


def fixture_dataset(tmp_path):
    root=tmp_path/"dataset"
    for split in ("train","val","test"):
        images=root/"images"/split; labels=root/"labels"/split
        images.mkdir(parents=True); labels.mkdir(parents=True)
        image=np.zeros((300,300,3),np.uint8)
        cv2.rectangle(image,(50,50),(69,79),(255,0,0),-1)
        cv2.rectangle(image,(220,220),(239,249),(255,0,0),-1)
        save_image(images/"objects.png",image)
        (labels/"objects.txt").write_text("0 0.200000 0.21666667 0.06666667 0.100000\n0 0.76666667 0.78333333 0.06666667 0.100000\n")
        save_image(images/"empty.png",np.zeros_like(image))
        (labels/"empty.txt").write_text("")
    path=root/"dataset.yaml"
    path.write_text(yaml.safe_dump({"path":str(root),"train":"images/train","val":"images/val",
                                    "test":"images/test","names":{0:"object"}}))
    return path


def test_prepare_tiles_and_count_evaluation_cli(tmp_path,monkeypatch):
    data=fixture_dataset(tmp_path)
    tiled=tmp_path/"tiles"
    monkeypatch.setattr(sys,"argv",["prepare_tiles.py","--data",str(data),"--output",str(tiled),
                                  "--tile-size","256","--min-visible","0"])
    prepare_tiles.main()
    resolved,report=validate_dataset(tiled/"dataset.yaml")
    assert report["train"]["images"]==8 and report["val"]["images"]==8
    assert Path(resolved["test"])==data.parent/"images/test"
    out=tmp_path/"evaluation"
    monkeypatch.setattr(sys,"argv",["evaluate_counting.py","--data",str(data),"--detector","opencv",
                                   "--scope","full","--output",str(out)])
    evaluate_counting.main()
    report=json.loads((out/"summary.json").read_text())
    assert report["overall"]["images"]==2
    assert report["overall"]["mean_absolute_count_error"]==0
    assert report["overall"]["exact_count_accuracy"]==1
    assert report["by_density"]["201+"]["exact_count_accuracy"] is None
    assert (out/"per_image.csv").is_file()


def test_training_wrapper_resolves_dataset_and_installs_best_with_backup(tmp_path,monkeypatch,cfg):
    data=fixture_dataset(tmp_path)
    target=tmp_path/"models/best.pt"; target.parent.mkdir(); target.write_bytes(b"old test weights")
    cfg=replace(cfg,RUNS_DIR=tmp_path/"runs",MODEL_PATH=target)
    monkeypatch.setattr(train,"settings",cfg)
    captured={}
    class Model:
        task="detect"
        def train(self,**kwargs):
            captured.update(kwargs)
            best=Path(kwargs["project"])/"fit/weights/best.pt"
            best.parent.mkdir(parents=True); best.write_bytes(b"test-only new weights")
            self.trainer=SimpleNamespace(best=best)
    monkeypatch.setitem(sys.modules,"ultralytics",SimpleNamespace(YOLO=lambda p:Model()))
    monkeypatch.setattr(sys,"argv",["train.py","--data",str(data),"--epochs","1"])
    train.main()
    assert captured["single_cls"] and captured["pretrained"] and captured["max_det"]==2000
    assert Path(yaml.safe_load(Path(captured["data"]).read_text())["train"]).is_absolute()
    assert target.read_bytes()==b"test-only new weights"
    assert next(target.parent.glob("best_backup_*.pt")).read_bytes()==b"old test weights"
