from pathlib import Path

import cv2
import numpy as np
import yaml

from counting.modes import MODES

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def class_names(data):
    names = data.get("names")
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if not isinstance(names, dict) or sorted(names) != list(range(len(names))):
        raise ValueError("Dataset names must map 0..n-1 to class names")
    return [names[index] for index in range(len(names))]


def dataset_mode(data):
    """Mode hitung yang cocok dengan class dataset; menentukan model mana yang dilatih."""
    names = class_names(data)
    for mode in MODES.values():
        wanted = mode.class_groups()
        if (len(set(names)) == len(names) and set(names) <= set(wanted)
                and {wanted[name] for name in names} == set(range(len(mode.groups)))):
            return mode
    options = " / ".join(", ".join(mode.class_groups()) for mode in MODES.values())
    raise ValueError(f"Dataset classes {names} do not match any counting mode ({options})")


def load_dataset(yaml_path):
    yaml_path = Path(yaml_path).resolve()
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path} is not a dataset YAML")
    dataset_mode(data)
    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    return data, root


def split_images(yaml_path, split):
    data, root = load_dataset(yaml_path)
    entry = data.get(split)
    if not isinstance(entry, str):
        raise ValueError(f"{split} must name an images directory")
    directory = Path(entry)
    if not directory.is_absolute():
        directory = root / directory
    # Directory-only MVP; no ambiguous txt list/path conventions.
    if not directory.is_dir() or "images" not in directory.parts:
        raise ValueError(f"Missing images directory: {directory}")
    images = sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images in {directory}; collect and annotate your dataset first")
    return images, directory


def label_path(image):
    parts = list(Path(image).parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(path, class_count=1):
    """Normalized xyxy boxes without their class."""
    return [box for _, box in read_labeled_boxes(path, class_count)]


def read_labeled_boxes(path, class_count=1):
    """(class, box) pairs. An empty file explicitly means zero objects; a missing file is an error."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation {path}; negatives require an empty .txt")
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{number}: expected class cx cy w h (5 columns)")
        values = np.array([float(x) for x in parts], dtype=float)
        cls, cx, cy, w, h = values
        if not np.isfinite(values).all() or cls not in range(class_count) or w <= 0 or h <= 0:
            raise ValueError(f"{path}:{number}: invalid class or box")
        box = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
        if min(box) < -1e-5 or max(box) > 1+1e-5:
            raise ValueError(f"{path}:{number}: box lies outside normalized image")
        boxes.append((int(cls), tuple(float(v) for v in np.clip(box, 0, 1))))
    return boxes


def validate_dataset(yaml_path, splits=("train", "val")):
    resolved, root = load_dataset(yaml_path)
    resolved = dict(resolved, path=str(root))
    report, class_count = {}, len(class_names(resolved))
    for split in splits:
        images, directory = split_images(yaml_path, split)
        total = sum(len(read_labels(label_path(image), class_count)) for image in images)
        if split == "train" and not total:
            raise ValueError("Training split has no annotated objects")
        report[split] = {"images": len(images), "objects": total}
        resolved[split] = str(directory.resolve())
    # Resolve even unvalidated optional directories so Ultralytics agrees with us.
    for split in ("train", "val", "test"):
        if split in resolved and not Path(resolved[split]).is_absolute():
            resolved[split] = str((root / resolved[split]).resolve())
    return resolved, report
