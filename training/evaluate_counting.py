"""Evaluate final counts using the SAME ROI, tile and merge pipeline as the app."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings
from counting.counter import unique_id
from counting.roi import inside_roi_policy, roi_bounds
from detection.factory import create_detector
from detection.tiled_inference import run_inference
from training.dataset_utils import (class_names, dataset_mode, label_path, load_dataset, read_image,
                                    read_labeled_boxes, split_images)


def density_bucket(count):
    if count == 0:
        return "0 (negative)"
    for maximum, name in ((20, "1-20"), (50, "21-50"), (100, "51-100"), (200, "101-200")):
        if count <= maximum:
            return name
    return "201+"


def metrics(rows):
    if not rows:
        return {"images": 0, "mean_absolute_count_error": None, "exact_count_accuracy": None,
                "mean_signed_error": None}
    n = len(rows)
    return {"images": n,
            "mean_absolute_count_error": sum(r["absolute_error"] for r in rows)/n,
            "exact_count_accuracy": sum(r["absolute_error"] == 0 for r in rows)/n,
            "mean_signed_error": sum(r["error"] for r in rows)/n}


def ground_truth_count(boxes, shape, bounds, cfg):
    h, w = shape[:2]
    rx1, ry1, rx2, ry2 = bounds
    count = 0
    for a, b, c, d in boxes:
        box = (a*w-rx1, b*h-ry1, c*w-rx1, d*h-ry1)
        if cfg.EXCLUDE_ROI_EDGE_OBJECTS:
            # Full annotated box must satisfy the same inside policy as predictions.
            keep = inside_roi_policy(box, rx2-rx1, ry2-ry1, cfg)
        else:
            # Diagnostic alternative: all annotated boxes intersecting the crop.
            keep = box[2] > 0 and box[3] > 0 and box[0] < rx2-rx1 and box[1] < ry2-ry1
        count += bool(keep)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=settings.DATASET_YAML)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model", type=Path, default=None, help="Default: model milik mode dataset")
    parser.add_argument("--detector", choices=["yolo", "opencv"], default=settings.DETECTOR)
    parser.add_argument("--device", default=settings.DEVICE)
    parser.add_argument("--scope", choices=["roi", "full"], default="roi",
                        help="roi: calibrated production crop; full: diagnostic count over the full image")
    parser.add_argument("--roi-source", choices=["video_stream", "still_endpoint"], default="video_stream")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data, _ = load_dataset(args.data)
    mode, names = dataset_mode(data), class_names(data)
    class_to_group = mode.class_groups()
    cfg = mode.configure(settings)
    cfg = replace(cfg, MODEL_PATH=(args.model or cfg.MODEL_PATH).resolve(), DEVICE=args.device,
                  DETECTOR=mode.detector or args.detector,
                  ROI_ENABLED=args.scope == "roi",
                  EXCLUDE_ROI_EDGE_OBJECTS=settings.EXCLUDE_ROI_EDGE_OBJECTS if args.scope == "roi" else False)
    cfg.validate()
    images, _ = split_images(args.data, args.split)
    # Validate ALL annotations before a costly inference run.
    labels = {path: read_labeled_boxes(label_path(path), len(names)) for path in images}
    detector = create_detector(cfg, mode)
    rows = []
    for path in images:
        image = read_image(path)
        bounds = roi_bounds(image.shape, cfg, args.roi_source)
        x1, y1, x2, y2 = bounds
        started = time.perf_counter()
        inference = run_inference(image[y1:y2, x1:x2], detector, cfg)
        inside = [d for d in inference["merged"] if inside_roi_policy(d.bbox, x2-x1, y2-y1, cfg)]
        seconds = time.perf_counter()-started
        counts = []
        for index, group in enumerate(mode.groups):
            boxes = [box for cls, box in labels[path] if class_to_group[names[cls]] == index]
            counts.append((group, ground_truth_count(boxes, image.shape, bounds, cfg),
                           sum(d.class_id == index for d in inside)))
        gt, predicted = sum(c[1] for c in counts), sum(c[2] for c in counts)
        # absolute_error dijumlah per jenis: baut yang terbaca sebagai mur tetap dihitung salah.
        row = {"image": str(path), "ground_truth": gt, "predicted": predicted,
               "error": predicted-gt, "absolute_error": sum(abs(p-g) for _, g, p in counts),
               "density": density_bucket(gt), "inference_merge_seconds": seconds}
        for group, group_gt, group_predicted in counts:
            row[f"{group.key}_ground_truth"], row[f"{group.key}_predicted"] = group_gt, group_predicted
        rows.append(row)
        print(f"{path.name}: " + " | ".join(f"{g.label} GT={t} prediction={p} error={p-t:+d}" for g, t, p in counts))
    buckets = ["0 (negative)", "1-20", "21-50", "51-100", "101-200", "201+"]
    report = {"scope": args.scope, "roi_source": args.roi_source, "split": args.split,
              "detector": detector.name, "mode": mode.key, "overall": metrics(rows),
              "by_group": {g.key: metrics([
                  {"error": r[f"{g.key}_predicted"]-r[f"{g.key}_ground_truth"],
                   "absolute_error": abs(r[f"{g.key}_predicted"]-r[f"{g.key}_ground_truth"])} for r in rows])
                  for g in mode.groups},
              "by_density": {key: metrics([r for r in rows if r["density"] == key]) for key in buckets},
              "config": asdict(cfg)}
    out = args.output or cfg.RUNS_DIR / ("evaluation_" + unique_id())
    out.mkdir(parents=True, exist_ok=False)
    with (out / "per_image.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "by_group": report["by_group"], "by_density": report["by_density"]}, indent=2))
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
