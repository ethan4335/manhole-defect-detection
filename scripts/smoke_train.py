"""Small, local YOLO training feasibility check; not a formal evaluation split."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "data" / "local_smoke"
OUTPUT = ROOT / "outputs" / "local_smoke"
SEED = 42
NAMES = ["井盖破损", "井盖沉陷", "井盖凸起", "井盖缺失", "井盖移位", "井周破损", "井盖正常"]


def lineage_keys(record):
    lineage = record["source"].get("lineage") or {}
    pairs = (
        ("sha256", record.get("image_sha256")),
        ("pixel", record.get("pixel_sha256")),
        ("group", lineage.get("source_group")),
        ("sha256", lineage.get("source_image_sha256")),
    )
    return {(kind, value) for kind, value in pairs if value}


def prepare(dataset):
    """Copy a tiny, seven-class subset; never let training write into originals."""
    config = SMOKE / "data.yaml"
    summary_path = SMOKE / "summary.json"
    if config.is_file() and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["source"] != str(dataset):
            raise RuntimeError(f"Existing smoke subset uses a different data source: {SMOKE}")
        for record in summary["samples"]:
            for folder, filename in (("images", record["image"]), ("labels", record["label"])):
                if not (SMOKE / folder / record["split"] / filename).is_file():
                    raise RuntimeError(f"Incomplete smoke subset: {filename}")
        print(f"Reusing prepared subset: {config}")
        return config, summary
    classes = (dataset / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    if classes != NAMES:
        raise ValueError(f"Unexpected class order: {classes!r}")

    buckets = [[] for _ in NAMES]
    with (dataset / "manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            source = record["source"]
            lineage = source.get("lineage") or {}
            # Only known originals from the historical training partition.
            # d40 has source image/group metadata, rather than a 'kind' field.
            if record["split"] != "train" or not (
                lineage.get("kind") == "original" or source.get("source_key") == "d40"
            ):
                continue
            for class_id in {obj["class_id"] for obj in record["objects"]}:
                buckets[class_id].append(record)

    rng = random.Random(SEED)
    for bucket in buckets:
        rng.shuffle(bucket)

    chosen = {"val": [], "train": []}
    used_images = set()
    used_keys = set()
    # Cover rarer classes first. Select each image at most once and exclude
    # exact duplicates and shared manifest lineage among the selected images.
    for split, quota in (("val", 8), ("train", 32)):
        for class_id in sorted(range(len(NAMES)), key=lambda i: len(buckets[i])):
            count = 0
            for record in buckets[class_id]:
                keys = lineage_keys(record)
                if record["image"] in used_images or keys & used_keys:
                    continue
                if not (dataset / record["image"]).is_file() or not (dataset / record["label"]).is_file():
                    continue
                chosen[split].append(record)
                used_images.add(record["image"])
                used_keys.update(keys)
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise RuntimeError(f"Insufficient samples: {split}, class={class_id}, selected={count}")

    summary = {
        "source": str(dataset),
        "purpose": "training smoke test only; not an independently audited validation/test set",
        "seed": SEED,
        "splits": {},
        "samples": [],
    }
    for split, records in chosen.items():
        (SMOKE / "images" / split).mkdir(parents=True, exist_ok=True)
        (SMOKE / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts = Counter()
        for record in records:
            image_name = Path(record["image"]).name
            label_name = Path(record["label"]).name
            shutil.copyfile(dataset / record["image"], SMOKE / "images" / split / image_name)
            shutil.copyfile(dataset / record["label"], SMOKE / "labels" / split / label_name)
            counts.update(obj["class_id"] for obj in record["objects"])
            summary["samples"].append({
                "split": split, "image": image_name, "label": label_name,
                "source_image": record["image"],
            })
        summary["splits"][split] = {
            "images": len(records),
            "boxes_by_class": {i: counts[i] for i in range(len(NAMES))},
        }
    # JSON strings are valid YAML scalars; no PyYAML needed for preparation.
    config.write_text(
        f"path: {json.dumps(str(SMOKE), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\nnc: 7\n"
        f"names: {json.dumps(NAMES, ensure_ascii=False)}\n",
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return config, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "1116" / "dataset")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--model", default=str(ROOT / "weights" / "yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) <= 0:
        parser.error("epochs, imgsz and batch must be positive")
    config, summary = prepare(args.dataset.resolve())
    print(json.dumps(summary["splits"], ensure_ascii=False, indent=2), flush=True)
    if args.prepare_only:
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(OUTPUT / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib"))
    try:
        import torch
        from ultralytics import YOLO, settings
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing training dependency ({exc.name}). Install torch torchvision ultralytics first.\n")
    settings.update({"sync": False})

    print(f"PyTorch {torch.__version__}; MPS built={torch.backends.mps.is_built()}, available={torch.backends.mps.is_available()}", flush=True)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use --device cpu for a CPU-only connectivity test.")
    # Verify the chosen backend can execute a genuine optimizer step.
    net = torch.nn.Conv2d(3, 8, 3, padding=1).to(args.device)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    x = torch.rand(2, 3, 64, 64, device=args.device)
    loss = net(x).square().mean()
    loss.backward()
    optimizer.step()
    print(f"Optimizer step passed; loss={loss.item():.6f}", flush=True)
    del net, optimizer, x, loss
    if args.device == "mps":
        torch.mps.empty_cache()

    # Download only public pretrained weights if not already available.
    model = YOLO(args.model)
    epoch_seconds = []
    epoch_start = [None]
    mps_memory_samples = []

    def sample_memory(_):
        if args.device == "mps":
            mps_memory_samples.append(torch.mps.driver_allocated_memory())

    def start_epoch(trainer):
        if args.device == "mps":
            torch.mps.synchronize()
        epoch_start[0] = time.monotonic()

    def end_epoch(trainer):
        if args.device == "mps":
            torch.mps.synchronize()
        epoch_seconds.append(time.monotonic() - epoch_start[0])

    model.add_callback("on_train_epoch_start", start_epoch)
    model.add_callback("on_train_epoch_end", end_epoch)
    if args.device == "mps":
        model.add_callback("on_train_batch_end", sample_memory)
        model.add_callback("on_val_batch_end", sample_memory)
    start = time.monotonic()
    results = model.train(
        data=str(config), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=0, cache=False, amp=False, seed=SEED,
        plots=False, project=str(ROOT / "runs" / "local_smoke"), name=args.device,
    )
    elapsed = time.monotonic() - start
    report = {
        "device": args.device, "torch": torch.__version__, "model": args.model,
        "best_weights": str(Path(model.trainer.best).resolve()),
        "run_dir": str(Path(model.trainer.save_dir).resolve()),
        "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
        "train_images": summary["splits"]["train"]["images"],
        "val_images": summary["splits"]["val"]["images"],
        "train_epoch_seconds": epoch_seconds,
        "total_seconds_including_validation": elapsed,
        "training_images_per_second": (
            summary["splits"]["train"]["images"] * len(epoch_seconds) / sum(epoch_seconds)
            if epoch_seconds and sum(epoch_seconds) > 0 else None
        ),
        "purpose": summary["purpose"],
    }
    if args.device == "mps":
        report["mps_driver_memory_bytes_sampled_peak"] = max(
            mps_memory_samples, default=torch.mps.driver_allocated_memory()
        )
    report["validation_map50_smoke_only"] = float(results.box.map50) if results is not None else None
    report_path = OUTPUT / f"{args.device}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
