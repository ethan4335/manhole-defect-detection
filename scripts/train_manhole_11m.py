"""Three full-data epochs, scored on the grouped validation data with COCO AP50."""
import argparse
from collections import defaultdict, Counter
import json
import os
from pathlib import Path
import random
import shutil
import time

from train_balanced_pilot import DATA, ROOT, NAMES, SEED, save_json
from evaluate_pilot import operating_point
from evaluate_smoke import evaluate


def prepare(out):
    summary = json.loads((DATA / "summary.json").read_text())
    if summary["cross_split_group_conflicts"] or summary["cross_split_known_keys_conflicts"]:
        raise RuntimeError("Group or lineage overlap")
    data = json.loads((DATA / "annotations/instances_train.json").read_text())
    if {x["id"]: x["name"] for x in data["categories"]} != dict(enumerate(NAMES)):
        raise RuntimeError("Category mapping changed")
    paths = {x["id"]: DATA / "images/train" / x["file_name"] for x in data["images"]}
    if len(set(paths.values())) != 23155:
        raise RuntimeError("Wrong split size")
    labels = defaultdict(set)
    for obj in data["annotations"]:
        labels[obj["category_id"]].add(obj["image_id"])
    # One extra exposure at most per image. The cap keeps common classes well represented.
    rng = random.Random(SEED)
    extra = set()
    for cls in sorted(labels, key=lambda c: len(labels[c])):
        count = len(labels[cls])
        budget = min(count // 2, max(0, (1800 - count) // 3))
        pool = sorted(labels[cls] - extra)
        extra.update(rng.sample(pool, min(len(pool), budget)))
    files = list(paths.values()) + [paths[i] for i in sorted(extra)]
    (out / "train.txt").write_text("".join(f"{p}\n" for p in files))
    config = {"path": str(DATA), "train": str(out / "train.txt"), "val": "images/val", "names": NAMES}
    (out / "data.yaml").write_text(json.dumps(config, ensure_ascii=False))
    counts = Counter()
    for ann in data["annotations"]:
        counts[ann["category_id"]] += 1 + int(ann["image_id"] in extra)
    return {"unique": len(paths), "per_epoch":len(files), "boxes":dict(sorted(counts.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="yolo11m_960_b8")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("Invalid run name")
    out = ROOT / "outputs" / args.name
    runs = ROOT / "runs" / "full_baseline"
    out.mkdir(exist_ok=True, parents=True)
    status_file = out / "status.json"
    os.environ.update(YOLO_CONFIG_DIR=str(out / "yolo"), MPLCONFIGDIR=str(out / "mpl"),
                      WANDB_MODE="disabled", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    from ultralytics import YOLO, settings
    settings.update({"sync": False, "wandb": False})
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.evaluate_only:
        status = json.loads(status_file.read_text())
        if len(status["epochs"]) != 3:
            raise RuntimeError("Training has not completed")
    else:
        if status_file.exists() or (runs / args.name).exists():
            raise FileExistsError("Use a new run name to protect previous results")
        status = {"data": prepare(out), "epochs": [], "batch": args.batch, "imgsz": 960,
                  "model": "yolo11m.pt", "seed": SEED, "gpu": torch.cuda.get_device_name(0),
                  "phase": "training", "pid": os.getpid()}
        save_json(status_file, status)
        print("CONFIG", status, flush=True)
        start = time.monotonic()
        model = YOLO(str(ROOT / "weights/yolo11m.pt"))

        def check_data(trainer):
            ds = trainer.train_loader.dataset
            if len(ds) != status["data"]["per_epoch"] or len(set(ds.im_files)) != 23155:
                raise RuntimeError("Unexpected training inputs")
            if len(trainer.test_loader.dataset) != 2433 or trainer.batch_size != args.batch:
                raise RuntimeError("Unexpected validation data or batch size")

        def record(trainer):
            metrics = trainer.validator.metrics.box
            if list(map(int, metrics.ap_class_index)) != list(range(7)):
                raise RuntimeError("Incomplete validation classes")
            row = {"epoch": int(trainer.epoch + 1), "ap50": list(map(float, metrics.ap50)),
                   "map50": float(metrics.map50), "map50_95":float(metrics.map),
                   "elapsed": time.monotonic() - start, "amp": bool(trainer.amp),
                   "peak_gib":torch.cuda.max_memory_allocated() / 2**30}
            status["epochs"].append(row)
            save_json(status_file, status)
            print("EPOCH", row, flush=True)

        model.add_callback("on_train_start", check_data)
        model.add_callback("on_model_save", record)
        model.train(data=str(out / "data.yaml"), device=0, project=str(runs), name=args.name,
                    imgsz=960, epochs=3, batch=args.batch, workers=8, amp=True, seed=SEED,
                    optimizer="AdamW", lr0=0.001, lrf=0.2, warmup_epochs=0.5, warmup_bias_lr=0.0,
                    mosaic=0.2, close_mosaic=1, scale=0.25, cache=False, plots=False,
                    save=True, save_period=1, verbose=False)
        status["train_seconds"] = time.monotonic() - start
        if len(status["epochs"]) != 3:
            raise RuntimeError("Incomplete run")
        print("TRAINING_COMPLETE", status["train_seconds"], flush=True)
        del model
        torch.cuda.empty_cache()

    ann = DATA / "annotations/instances_val.json"
    coco = json.loads(ann.read_text())
    if len(coco["images"]) != 2433 or len(coco["annotations"]) != 2779:
        raise RuntimeError("Unexpected validation data")
    status["phase"] = "evaluating"
    save_json(status_file, status)
    scores = []
    for epoch in (1, 2, 3):
        checkpoint = runs / args.name / "weights" / f"epoch{epoch - 1}.pt"
        dest = out / f"val_epoch{epoch}"
        print("VALIDATING", epoch, checkpoint, flush=True)
        if (dest / "report.json").exists():
            report = json.loads((dest / "report.json").read_text())
        else:
            report = evaluate(checkpoint, coco, "0", 960, args.batch, images_dir=DATA / "images/val",
                              annotations_path=ann, output_dir=dest, prefix="val",
                              caution="Grouped validation split. Final test held out.")
            operating_point(coco, json.loads((dest / "val_predictions.json").read_text()), report)
            report["epoch"] = epoch
            save_json(dest / "report.json", report)
        scores.append(report)
        print("COCO_EPOCH", epoch, report["map50"], report["floor"], flush=True)
    best = max(scores, key=lambda x: (x["map50"], x["floor"]))
    temp = out / "best_map50.tmp"
    shutil.copyfile(best["weights"], temp)
    temp.replace(out / "best_map50.pt")
    status.update(phase="completed", best_epoch=best["epoch"], best_map50=best["map50"])
    save_json(out / "comparison.json", scores)
    save_json(status_file, status)
    print("EVALUATION_COMPLETE", status["best_epoch"], status["best_map50"], flush=True)


if __name__ == "__main__":
    main()
