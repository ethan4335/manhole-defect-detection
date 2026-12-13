"""Short seven-class CUDA fine-tune. Run from the GPU bundle with its Python environment."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import time

from smoke_train import ROOT, SEED, NAMES

DATA = ROOT / "data" / "full_v1"
INITIAL = ROOT / "checkpoints" / "mac_yolo11n_best_map50.pt"


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temporary.replace(path)


def training_subset(out, size):
    """Use half the budget for rarest-first class coverage, then sample uniformly without replacement."""
    summary = json.loads((DATA / "summary.json").read_text())
    if summary["cross_split_group_conflicts"] or summary["cross_split_known_keys_conflicts"]:
        raise ValueError("Split audit reports overlap")
    train = json.loads((DATA / "annotations/instances_train.json").read_text())
    names = {image["id"]: image["file_name"] for image in train["images"]}
    if not 14 <= size <= len(names):
        raise ValueError("Invalid training sample count")
    categories = {cat["id"]: cat["name"] for cat in train["categories"]}
    if categories != dict(enumerate(NAMES)):
        raise ValueError("Unexpected classes")
    by_image = defaultdict(list)
    for ann in train["annotations"]:
        by_image[ann["image_id"]].append(ann["category_id"])
    rng = random.Random(SEED)
    selected = set()
    buckets = {cls: [i for i in names if cls in by_image[i]] for cls in categories}
    quota = size // (2 * len(categories))
    for cls in sorted(buckets, key=lambda k: len(buckets[k])):
        pool = [i for i in buckets[cls] if i not in selected]
        selected.update(rng.sample(pool, min(quota, len(pool))))
    selected.update(rng.sample([i for i in names if i not in selected], size - len(selected)))
    files = sorted(DATA / "images/train" / names[i] for i in selected)
    if len(set(files)) != size or any(not f.is_file() or not (DATA / "labels/train" / (f.stem + ".txt")).is_file() for f in files):
        raise ValueError("Missing training image/label pair or duplicate file")
    counts = Counter(c for i in selected for c in by_image[i])
    if set(counts) != set(categories):
        raise ValueError("Incomplete class coverage")
    (out / "train.txt").write_text("".join(f"{p}\n" for p in files))
    config = {"path": str(DATA), "train": str(out / "train.txt"), "val": "images/val", "names": NAMES}
    (out / "data.yaml").write_text(json.dumps(config, ensure_ascii=False))
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="balanced_4090_b8")
    parser.add_argument("--size", type=int, default=2800)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("Use a new single directory name")
    out = ROOT / "outputs" / args.name
    runs = ROOT / "runs" / "pilot"
    if (runs / args.name).exists():
        parser.error("Run already exists")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(YOLO_CONFIG_DIR=str(out / "yolo"), MPLCONFIGDIR=str(out / "mpl"),
                      WANDB_MODE="disabled", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    from importlib.metadata import version
    settings.update({"sync": False, "wandb": False})
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    status = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
              "pycocotools": version("pycocotools"), "seed": SEED, "args": vars(args),
              "boxes": training_subset(out, args.size), "epochs": [], "initial": str(INITIAL)}
    print("CONFIG", status, flush=True)
    save_json(out / "status.json", status)
    model = YOLO(str(INITIAL))
    if dict(model.names) != dict(enumerate(NAMES)):
        raise RuntimeError("Incorrect checkpoint categories")
    start = time.monotonic()

    def record_epoch(trainer):
        metric = trainer.validator.metrics.box
        ids = list(map(int, metric.ap_class_index))
        if ids != list(range(len(NAMES))):
            raise RuntimeError("Validation split missing classes")
        ap = [float(x) for x in metric.ap50]
        row = {"epoch": trainer.epoch + 1, "ap50": ap, "map50": float(metric.map50),
               "weakest": min(ap), "elapsed": time.monotonic() - start,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
               "amp": bool(trainer.amp)}
        # Keep the project's mAP50 criterion, breaking ties with the weakest class.
        if not status["epochs"] or (row["map50"], row["weakest"]) > max(
                (x["map50"], x["weakest"]) for x in status["epochs"]):
            shutil.copyfile(trainer.last, out / "best_map50.pt")
            status["best_epoch"] = row["epoch"]
        status["epochs"].append(row)
        save_json(out / "status.json", status)
        print("EPOCH", row, flush=True)

    model.add_callback("on_model_save", record_epoch)
    model.train(data=str(out / "data.yaml"), project=str(runs), name=args.name,
                device=0, epochs=args.epochs, batch=args.batch, workers=args.workers,
                imgsz=640, seed=SEED, amp=True, plots=False, cache=False,
                optimizer="AdamW", lr0=0.0005, lrf=0.2, warmup_epochs=0.5,
                warmup_bias_lr=0.0, mosaic=0.15, close_mosaic=1, scale=0.25,
                save=True, save_period=1, verbose=False)
    status["seconds"] = time.monotonic() - start
    save_json(out / "status.json", status)
    print("TRAINING_COMPLETE", status["seconds"], flush=True)


if __name__ == "__main__":
    main()
