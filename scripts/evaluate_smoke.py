"""Evaluate a trained small YOLO baseline on a separate seven-class smoke-test set."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random
import shutil
import time

from smoke_train import ROOT, SMOKE, OUTPUT, NAMES, SEED, lineage_keys, prepare

TEST_DIR = SMOKE / "test"
TEST_IMAGES = TEST_DIR / "images"
TEST_COCO = TEST_DIR / "instances.json"


def prepare_test(dataset):
    _, trainval = prepare(dataset)
    used_images = {r["source_image"] for r in trainval["samples"]}
    used_keys = set()
    buckets = [[] for _ in NAMES]
    with (dataset / "manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["image"] in used_images:
                used_keys.update(lineage_keys(record))
            source = record["source"]
            lineage = source.get("lineage") or {}
            if record["split"] != "train" or not (
                lineage.get("kind") == "original" or source.get("source_key") == "d40"
            ):
                continue
            for class_id in {obj["class_id"] for obj in record["objects"]}:
                buckets[class_id].append(record)

    rng = random.Random(SEED + 1)
    for bucket in buckets:
        rng.shuffle(bucket)
    chosen = []
    for class_id in sorted(range(len(NAMES)), key=lambda i: len(buckets[i])):
        count = 0
        for record in buckets[class_id]:
            keys = lineage_keys(record)
            if record["image"] in used_images or keys & used_keys:
                continue
            if not (dataset / record["image"]).is_file() or not (dataset / record["label"]).is_file():
                continue
            chosen.append(record)
            used_images.add(record["image"])
            used_keys.update(keys)
            count += 1
            if count == 16:
                break
        if count != 16:
            raise RuntimeError(f"Insufficient held-out images for {NAMES[class_id]}")

    # Use the existing COCO ground truth, rather than re-rounding YOLO boxes.
    source_coco = json.loads((dataset / "annotations" / "instances_train.json").read_text(encoding="utf-8"))
    img_ids = {r["coco_image_id"] for r in chosen}
    images = [im for im in source_coco["images"] if im["id"] in img_ids]
    annotations = [ann for ann in source_coco["annotations"] if ann["image_id"] in img_ids]
    counts = Counter(ann["category_id"] for ann in annotations)
    if len(images) != len(chosen) or set(counts) != set(range(len(NAMES))):
        raise RuntimeError("Incomplete held-out COCO annotations")
    expected_names = {im["file_name"] for im in images}
    if expected_names != {Path(r["image"]).name for r in chosen}:
        raise RuntimeError("COCO image file names do not match manifest")
    if {cat["id"]: cat["name"] for cat in source_coco["categories"]} != dict(enumerate(NAMES)):
        raise RuntimeError("COCO category mapping does not match the task")
    coco = {
        "info": {"description": "Local seven-class smoke test; not a fully audited independent evaluation"},
        "images": images, "annotations": annotations,
        "categories": source_coco["categories"],
    }
    TEST_IMAGES.mkdir(parents=True, exist_ok=True)
    labels = TEST_DIR / "labels"
    labels.mkdir(exist_ok=True)
    for record in chosen:
        for key, dest in (("image", TEST_IMAGES), ("label", labels)):
            target = dest / Path(record[key]).name
            if not target.is_file():
                shutil.copyfile(dataset / record[key], target)

    TEST_COCO.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "images": len(images),
        "boxes_by_class": dict(sorted(counts.items())),
        "source": str(dataset),
        "seed": SEED + 1,
        "caution": "Disjoint image/hash/known lineage from smoke train/val; not a formal near-duplicate-audited test set.",
    }
    (TEST_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return coco


def evaluate(weights, coco, device, imgsz, batch, *, images_dir=TEST_IMAGES,
             annotations_path=TEST_COCO, output_dir=OUTPUT, prefix="test",
             caution="Small held-out smoke test only; not the formal independent test set."):
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output_dir / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / "matplotlib"))
    from ultralytics import YOLO, settings
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    settings.update({"sync": False})
    model = YOLO(str(weights))
    if dict(model.names) != dict(enumerate(NAMES)):
        raise RuntimeError("Weights are not a trained seven-class manhole detector.")
    id_by_name = {im["file_name"]: im["id"] for im in coco["images"]}
    if {p.name for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in
        {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}} != set(id_by_name):
        raise RuntimeError("The evaluation directory does not match its COCO annotation file.")
    predictions = []
    seen = set()
    start = time.monotonic()
    for result in model.predict(source=str(images_dir), device=device, imgsz=imgsz, batch=batch,
                                conf=0.001, iou=0.7, max_det=100, agnostic_nms=False,
                                stream=True, verbose=False, save=False):
        img_id = id_by_name[Path(result.path).name]
        if img_id in seen:
            raise RuntimeError("Duplicate prediction image")
        seen.add(img_id)
        if result.boxes is None:
            continue
        for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
            w, h = x2 - x1, y2 - y1
            if w > 0 and h > 0:
                predictions.append({"image_id": img_id, "category_id": int(cls),
                                    "bbox": [x1, y1, w, h], "score": score})
    elapsed = time.monotonic() - start
    if seen != set(id_by_name.values()):
        raise RuntimeError("Not all test images were evaluated")

    (output_dir / f"{prefix}_predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    gt = COCO(str(annotations_path))
    if predictions:
        det = gt.loadRes(predictions)
    else:
        det = COCO()
        det.dataset = {"images": coco["images"], "categories": coco["categories"], "annotations": []}
        det.createIndex()
    evaluator = COCOeval(gt, det, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval["precision"]
    area_index = evaluator.params.areaRngLbl.index("all")
    max_det_index = evaluator.params.maxDets.index(100)
    supports = Counter(ann["category_id"] for ann in coco["annotations"])
    rows = []
    for k, cat_id in enumerate(evaluator.params.catIds):
        cat_id = int(cat_id)
        p50 = precision[0, :, k, area_index, max_det_index]
        p_all = precision[:, :, k, area_index, max_det_index]
        p50 = p50[p50 >= 0]
        p_all = p_all[p_all >= 0]
        rows.append({
            "class_id": cat_id, "class_name": NAMES[cat_id], "test_boxes": supports[cat_id],
            "ap50": float(p50.mean()) if p50.size else None,
            "ap50_95": float(p_all.mean()) if p_all.size else None,
        })
    report = {
        "weights": str(weights.resolve()), "device": device, "imgsz": imgsz, "batch": batch,
        "images": len(seen), "predictions": len(predictions), "elapsed_seconds": elapsed,
        "images_per_second": len(seen) / elapsed, "confidence_min": 0.001,
        "nms_iou": 0.7, "max_det": 100, "evaluator": "COCO bbox AP, 101 recall points",
        "map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0]),
        "classes": rows,
        "caution": caution,
    }
    (output_dir / f"{prefix}_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output_dir / f"{prefix}_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "1116" / "dataset")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    coco = prepare_test(args.dataset.resolve())
    if args.prepare_only:
        return
    weights = args.weights
    if weights is None:
        report_path = OUTPUT / f"{args.device}_report.json"
        if not report_path.is_file():
            parser.error("No training report found; train first or pass --weights.")
        weights = Path(json.loads(report_path.read_text(encoding="utf-8"))["best_weights"])
    if not weights.is_file():
        parser.error(f"Trained weights not found: {weights}")
    evaluate(weights, coco, args.device, args.imgsz, args.batch)


if __name__ == "__main__":
    main()
