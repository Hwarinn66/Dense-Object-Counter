"""Edit this file, then restart the server. Paths are relative to this project."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    OBJECT_NAME: str = "Object"
    OBJECT_UNIT: str = "PCS"
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DETECTOR: str = "yolo"  # --detector opencv for the camera/baseline phases
    MODEL_PATH: Path = ROOT / "models/best.pt"
    # Mode awal: None = tampilkan halaman pilihan; "dop" atau "baut_mur" = langsung masuk.
    START_MODE: str | None = None
    # Khusus mode baut & mur. Mode DOP memakai MODEL_PATH, CONF_THRESHOLD, dan NMS biasa.
    BAUT_MUR_MODEL_PATH: Path = ROOT / "models/baut_mur.pt"
    # Dipilih dari 5 foto validasi: conf .40 + NMS .65 menghitung lebih (kotak ganda).
    # Ulangi tuning setelah melatih model baru. Jika baut bersilangan terhitung satu, naikkan NMS.
    BAUT_MUR_CONF_THRESHOLD: float = 0.50
    BAUT_MUR_NMS_IOU_THRESHOLD: float = 0.50
    DEVICE: str = ""  # automatic; "cpu", "0" (CUDA), or "mps"
    CONF_THRESHOLD: float = 0.40
    YOLO_IOU_THRESHOLD: float = 0.60  # within each tile
    NMS_IOU_THRESHOLD: float = 0.50  # global, after coordinate transformation
    # Dua kelompok berbeda (baut vs mur) pada kotak yang hampir sama = satu benda.
    CROSS_GROUP_IOU_THRESHOLD: float = 0.70
    MAX_DETECTIONS_PER_TILE: int = 2000  # avoid the usual 300 detection limit
    YOLO_IMAGE_SIZE: int = 1024
    TILED_INFERENCE: bool = True
    TILE_SIZE: int = 1024
    TILE_OVERLAP: float = 0.15
    # Extra suppression ONLY for seam-truncated boxes from different tiles.
    SEAM_IOS_THRESHOLD: float = 0.85  # intersection / smaller box; None disables
    TILE_EDGE_TOLERANCE_PX: int = 3

    PHYSICAL_TRAY_CM: tuple = (100.0, 100.0)
    EFFECTIVE_AREA_CM: tuple = (90.0, 90.0)
    ROI_ENABLED: bool = True
    # INITIAL EXAMPLE ONLY: square tray fills height of a centered 16:9 frame.
    # Fractions of full frame, NOT centimeters. MUST calibrate to physical marks.
    ROI_X1: float = 0.246875
    ROI_Y1: float = 0.05
    ROI_X2: float = 0.753125
    ROI_Y2: float = 0.95
    ROI_CALIBRATED: bool = False
    # Conservative policy: exclude boxes touching the external ROI boundary.
    EXCLUDE_ROI_EDGE_OBJECTS: bool = True
    ROI_EDGE_MARGIN_PX: int = 2

    CAMERA_SOURCE: object = "http://10.209.195.65:8080/video"
    CAMERA_RETRY_DELAY: float = 2.0
    CAMERA_OPEN_TIMEOUT_MS: int = 5000
    CAMERA_READ_TIMEOUT_MS: int = 3000
    CAMERA_STALE_SECONDS: float = 3.0
    CAMERA_WIDTH: int = 1920  # requests for USB; IP resolution set in phone app
    CAMERA_HEIGHT: int = 1080
    CAMERA_FPS: int = 15
    CAMERA_USB_BACKEND: int = 0  # cv2.CAP_ANY; Windows DSHOW=700 if needed
    PREVIEW_MAX_WIDTH: int = 1280  # preview only; snapshot is NEVER resized here
    PREVIEW_FPS: float = 8.0
    PREVIEW_JPEG_QUALITY: int = 75
    SNAPSHOT_URL: str | None = None  # exact supported still-image URL; no guess
    SNAPSHOT_TIMEOUT: float = 8.0
    SNAPSHOT_MAX_BYTES: int = 32 * 1024 * 1024
    SNAPSHOT_FALLBACK_TO_STREAM: bool = True
    # Separate normalized ROI if the still endpoint has a different field of view.
    SNAPSHOT_ROI: tuple | None = None
    SNAPSHOT_ASPECT_TOLERANCE: float = 0.02

    SAVE_ORIGINAL: bool = True
    SAVE_RESULT: bool = True
    DEBUG: bool = False  # True saves snapshot, ROI, tiles, raw/merged/final JSON
    OUTPUT_DIR: Path = ROOT / "output"
    DEBUG_DIR: Path = ROOT / "debug"
    OUTPUT_JPEG_QUALITY: int = 95
    ANNOTATION_THICKNESS: int = 2
    ANNOTATION_FONT_SCALE: float = 0.48
    STATUS_POLL_MS: int = 1000

    # Hitung otomatis: counting berjalan sendiri setelah isi ROI diam sekian detik.
    AUTO_COUNT_ENABLED: bool = True
    AUTO_STILL_SECONDS: float = 3.0     # lama diam sebelum menghitung
    AUTO_MOTION_RATIO: float = 0.01     # porsi piksel berubah (1%) yang dianggap gerakan
    AUTO_PIXEL_THRESHOLD: int = 25      # beda kecerahan (0-255) agar piksel dianggap berubah
    AUTO_SAMPLE_FPS: float = 4.0        # berapa kali per detik gerakan dicek

    # OpenCV baseline: blue foreground in OpenCV HSV (H=0..179).
    HSV_LOWER: tuple = (90, 60, 40)
    HSV_UPPER: tuple = (135, 255, 255)
    MORPH_KERNEL: int = 3
    MORPH_ITERATIONS: int = 1
    CONTOUR_MIN_AREA: float = 40.0
    CONTOUR_MAX_AREA: float = 1_000_000.0

    MODEL_NAME: str = "yolo11n.pt"  # COCO-pretrained, then fine-tune one class
    DATASET_YAML: Path = ROOT / "training/dataset.yaml"
    BAUT_MUR_DATASET_YAML: Path = ROOT / "training/dataset_baut_mur.yaml"
    IMAGE_SIZE: int = 1024
    BATCH_SIZE: int = 4
    EPOCHS: int = 100
    TRAIN_WORKERS: int = 0  # safe first run on Windows; increase if appropriate
    TRAIN_SEED: int = 42
    RUNS_DIR: Path = ROOT / "runs"
    TRAIN_TILE_MIN_VISIBLE: float = 0.0  # keep visible clipped labels; see dataset guide

    def validate(self):
        if self.DETECTOR not in {"yolo", "opencv"}:
            raise ValueError("DETECTOR must be yolo or opencv")
        if self.START_MODE not in {None, "dop", "baut_mur"}:
            raise ValueError("START_MODE must be None, dop or baut_mur")
        for name in ("CONF_THRESHOLD", "NMS_IOU_THRESHOLD", "YOLO_IOU_THRESHOLD",
                     "CROSS_GROUP_IOU_THRESHOLD", "BAUT_MUR_CONF_THRESHOLD",
                     "BAUT_MUR_NMS_IOU_THRESHOLD"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.TILE_OVERLAP < 0.75 or self.TILE_SIZE < 32:
            raise ValueError("TILE_SIZE >=32 and TILE_OVERLAP in [0, .75) required")
        if self.YOLO_IMAGE_SIZE < 32 or self.YOLO_IMAGE_SIZE % 32:
            raise ValueError("YOLO_IMAGE_SIZE must be a positive multiple of 32")
        if self.MAX_DETECTIONS_PER_TILE < 1:
            raise ValueError("MAX_DETECTIONS_PER_TILE must be positive")
        if self.SEAM_IOS_THRESHOLD is not None and not 0 < self.SEAM_IOS_THRESHOLD <= 1:
            raise ValueError("SEAM_IOS_THRESHOLD must be None or in (0, 1]")
        for roi in (self.roi, self.SNAPSHOT_ROI):
            if roi is not None and (len(roi) != 4 or not
                (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
                raise ValueError("ROI must satisfy 0 <= x1 < x2 <= 1, 0 <= y1 < y2 <= 1")
        for name in ("PREVIEW_FPS", "PREVIEW_MAX_WIDTH", "CAMERA_RETRY_DELAY",
                     "CAMERA_OPEN_TIMEOUT_MS", "CAMERA_READ_TIMEOUT_MS",
                     "CAMERA_STALE_SECONDS", "SNAPSHOT_TIMEOUT", "SNAPSHOT_MAX_BYTES"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.MORPH_KERNEL < 1 or self.MORPH_KERNEL % 2 == 0:
            raise ValueError("MORPH_KERNEL must be positive and odd")
        if self.ROI_EDGE_MARGIN_PX < 0 or self.TILE_EDGE_TOLERANCE_PX < 0:
            raise ValueError("Edge margins cannot be negative")
        if self.CONTOUR_MIN_AREA < 0 or self.CONTOUR_MAX_AREA <= self.CONTOUR_MIN_AREA:
            raise ValueError("Invalid contour area range")
        if self.AUTO_STILL_SECONDS <= 0 or self.AUTO_SAMPLE_FPS <= 0:
            raise ValueError("AUTO_STILL_SECONDS and AUTO_SAMPLE_FPS must be positive")
        if not 0 < self.AUTO_MOTION_RATIO < 1 or not 0 < self.AUTO_PIXEL_THRESHOLD < 255:
            raise ValueError("AUTO_MOTION_RATIO in (0, 1) and AUTO_PIXEL_THRESHOLD in (0, 255) required")
        return self

    @property
    def roi(self):
        return (self.ROI_X1, self.ROI_Y1, self.ROI_X2, self.ROI_Y2)


settings = Settings()