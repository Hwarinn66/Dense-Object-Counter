"""Adapter API contract without trained weights/GPU; not a model accuracy test."""
from dataclasses import replace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from detection.yolo_detector import YoloDetector


class Tensor:
    def __init__(self, values): self.values = np.asarray(values)
    def cpu(self): return self
    def numpy(self): return self.values


def test_yolo_parameters_and_pixel_boxes(cfg,monkeypatch,tmp_path):
    path=tmp_path/"best.pt"; path.touch()
    called={}
    class Model:
        names={0:"object"}
        task="detect"
        def predict(self,**kwargs):
            called.update(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor([[10,20,30,40]]),
                    conf=Tensor([.94]),cls=Tensor([0])))]
    monkeypatch.setitem(sys.modules,"ultralytics",SimpleNamespace(YOLO=lambda p:Model()))
    detector=YoloDetector(replace(cfg,MODEL_PATH=path))
    result=detector.detect(np.zeros((256,256,3),np.uint8))
    assert result[0].bbox==(10.,20.,30.,40.)
    assert called["max_det"]==2000 and called["imgsz"]==256
    assert called["classes"]==[0] and not called["save"]


@pytest.mark.parametrize("names,task", [({0:"person",1:"car"},"detect"),({0:"object"},"segment"),({0:"wrong"},"detect")])
def test_yolo_rejects_wrong_model(cfg,monkeypatch,tmp_path,names,task):
    path=tmp_path/"wrong.pt"; path.touch()
    monkeypatch.setitem(sys.modules,"ultralytics",SimpleNamespace(YOLO=lambda p:SimpleNamespace(names=names,task=task)))
    with pytest.raises(ValueError): YoloDetector(replace(cfg,MODEL_PATH=path))
