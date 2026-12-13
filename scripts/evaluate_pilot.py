"""Compare a pilot checkpoint with its starting point on the same grouped validation data."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import pstdev

from evaluate_smoke import evaluate
from train_balanced_pilot import ROOT, DATA, INITIAL, NAMES, save_json

THRESHOLD = 0.25


def iou(a, b):
    x, y, w, h = a
    u, v, width, height = b
    intersection = max(0, min(x + w, u + width) - max(x, u)) * max(0, min(y + h, v + height) - max(y, v))
    return intersection / (w * h + width * height - intersection) if intersection else 0


def operating_point(coco, predictions, report):
    """Greedy one-to-one matching per class. Normal-only images avoid ambiguous co-labels."""
    truth, detected = defaultdict(list), defaultdict(list)
    for box in coco["annotations"]:
        if box.get("iscrowd") or box.get("ignore"):
            raise ValueError("This evaluation expects regular ground-truth boxes")
        truth[box["image_id"]].append(box)
    for box in predictions:
        if box["score"] >= THRESHOLD:
            detected[box["image_id"]].append(box)
    tp, fp = [0] * len(NAMES), [0] * len(NAMES)
    false_alarms = normals = 0
    for image in coco["images"]:
        idx = image["id"]
        gt, pred = truth[idx], detected[idx]
        matched = set()
        for item in sorted(pred, key=lambda x: -x["score"]):
            cls = item["category_id"]
            matches = ((iou(item["bbox"], box["bbox"]), j) for j, box in enumerate(gt)
                       if box["category_id"] == cls and j not in matched)
            overlap, j = max(matches, default=(0, None))
            if overlap >= 0.5:
                matched.add(j)
                tp[cls] += 1
            else:
                fp[cls] += 1
        if gt and all(box["category_id"] == 6 for box in gt):
            normals += len(gt)
            false_alarms += sum(any(item["category_id"] != 6 and iou(item["bbox"], box["bbox"]) >= 0.5
                                    for item in pred) for box in gt)
    for row in report["classes"]:
        cls = row["class_id"]
        count = row.pop("test_boxes")
        n = tp[cls] + fp[cls]
        row.update(boxes=count, tp=tp[cls], fp=fp[cls], precision=tp[cls] / n if n else None,
                   recall=tp[cls] / count if count else None)
    ap = [row["ap50"] for row in report["classes"]]
    report.update(threshold=THRESHOLD, normal_false_alarms=false_alarms, normal_boxes=normals,
                  floor=min(ap), spread=pstdev(ap), worst_three=sum(sorted(ap)[:3]) / 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="balanced_4090_b8")
    parser.add_argument("--stage", choices=["before", "after"], required=True)
    args = parser.parse_args()
    out = ROOT / "outputs" / args.name
    stage = args.stage
    status = json.loads((out / "status.json").read_text())
    if stage == "after" and "seconds" not in status:
        raise RuntimeError("Wait for training to finish")
    weights = INITIAL if stage == "before" else out / "best_map50.pt"
    ann = DATA / "annotations/instances_val.json"
    coco = json.loads(ann.read_text())
    if len(coco["images"]) != 2433 or len(coco["annotations"]) != 2779:
        raise RuntimeError("Unexpected validation split")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")
    report = evaluate(weights, coco, "0", 640, 8, images_dir=DATA / "images/val",
                      annotations_path=ann, output_dir=out / stage, prefix="val",
                      caution="Grouped validation data only; reserved test excluded.")
    predictions = json.loads((out / stage / "val_predictions.json").read_text())
    operating_point(coco, predictions, report)
    save_json(out / f"{stage}.json", report)
    print("EVALUATION_COMPLETE", stage, report["map50"], report["floor"], flush=True)


if __name__ == "__main__":
    main()
