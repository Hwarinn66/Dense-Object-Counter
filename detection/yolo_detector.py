from pathlib import Path

from counting.modes import DOP
from .base_detector import BaseDetector, Detection


class YoloDetector(BaseDetector):
    name = "YOLO"

    def __init__(self, cfg, mode=DOP):
        self.cfg = cfg
        path = Path(cfg.MODEL_PATH)
        wanted = mode.class_groups()
        if not path.is_file():
            raise FileNotFoundError(f"Model untuk mode '{mode.label}' belum tersedia. "
                                    f"Train model dengan class {', '.join(wanted)}, "
                                    f"lalu simpan sebagai {path.parent.name}/{path.name}")
        from ultralytics import YOLO  # lazy: camera/baseline run without torch
        self.model = YOLO(str(path))
        names = self.model.names
        names = names if isinstance(names, dict) else dict(enumerate(names))
        # Class model -> kelompok hasil. Model lain (mis. COCO, atau model mode lain) ditolak
        # supaya tidak diam-diam menghasilkan hitungan yang salah.
        self.class_to_group = {index: wanted[name] for index, name in names.items() if name in wanted}
        self.group_count = len(mode.groups)
        if (self.model.task != "detect" or len(self.class_to_group) != len(names)
                or set(self.class_to_group.values()) != set(range(self.group_count))):
            raise ValueError(f"{path.name} bukan model untuk mode '{mode.label}'. Butuh model detection "
                             f"dengan class {', '.join(wanted)}; model ini berisi {', '.join(map(str, names.values()))}")

    def detect(self, image):
        params = dict(source=image, imgsz=self.cfg.YOLO_IMAGE_SIZE,
                      conf=self.cfg.CONF_THRESHOLD, iou=self.cfg.YOLO_IOU_THRESHOLD,
                      max_det=self.cfg.MAX_DETECTIONS_PER_TILE, classes=sorted(self.class_to_group),
                      # Beda kelompok (mur menempel di baut) tidak boleh saling membuang.
                      agnostic_nms=self.group_count == 1, verbose=False, save=False)
        if self.cfg.DEVICE:
            params["device"] = self.cfg.DEVICE
        result = self.model.predict(**params)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        return [Detection(tuple(map(float, xyxy)), float(conf), self.class_to_group[int(cls)])
                for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()) if int(cls) in self.class_to_group]
