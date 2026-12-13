"""Run a locked cascade or a standalone YOLO checkpoint. Never filter COCO scores by the UI threshold."""

import numpy as np
import torch

from .assets import NAMES, digest, locked, require, save, split
from .fusion import apply
from .metrics import compute
from .model import YOLO, context, groups, infer, load, merged, net, predict, tensor


def run(a):
    base = a.model or a.assets / "models/v7"
    standalone = base.is_file()
    if standalone:
        cfg = dict(
            names=NAMES,
            models=[],
            passes=[a.imgsz],
            threshold=0.25,
            weights_sha256=digest(base),
        )
    else:
        cfg = locked(base)
    m = YOLO(str(base if standalone else base / "manhole-v3.pt"))
    require([m.names[k] for k in range(7)] == NAMES, "Wrong YOLO class order")
    device = torch.device("cuda:0" if a.device == "0" else a.device)
    classifiers = [net(base / (key + ".pt"), device) for key in cfg["models"]]
    data = a.assets / "data"
    evaluation = a.command == "evaluate"
    if evaluation:
        folder, ann, c, ids = split(data, a.split)
        files = sorted(folder / f for f in ids)
    else:
        files = (
            sorted(
                f
                for f in a.source.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            if a.source.is_dir()
            else [a.source]
        )
        require(
            files and all(f.is_file() for f in files), "Missing image or empty folder"
        )
        ids = {p.name: i for i, p in enumerate(files)}
        threshold = cfg["threshold"] if a.conf is None else a.conf
        require(0 <= threshold <= 1, "--conf must be between 0 and 1")
    a.out.mkdir(parents=True, exist_ok=False)
    save(
        a.out / "settings.json",
        dict(
            model=cfg, command=a.command, split=getattr(a, "split", None), batch=a.batch
        ),
    )
    results = []
    pending = []
    crops = []
    boxes = []
    dims = {}

    def flush():
        if crops:
            x = torch.stack(crops)
            logits = np.mean([predict(clf, x) for clf in classifiers], axis=0)
            results.extend(apply(boxes, pending, logits, dims, cfg))
        boxes.clear()
        pending.clear()
        crops.clear()
        dims.clear()

    count = 0
    for path, v in infer(m, files, cfg["passes"], a.device, a.batch):
        idx = ids[path.name]
        rows = merged(v, cfg["passes"])
        if classifiers and rows:
            frame = load(path)
            dims[idx] = [frame.shape[1], frame.shape[0]]
            for g in groups(rows):
                crops.append(tensor(context(frame, rows[g[0]]["bbox"])))
                pending.append([i + len(boxes) for i in g])
            boxes.extend(dict(r, image_id=idx) for r in rows)
            if len(crops) >= 224:
                flush()
        else:
            results.extend(dict(r, image_id=idx) for r in rows)
        count += 1
        if count % 100 == 0:
            print("images", count, "/", len(files), flush=True)
    flush()
    require(count == len(files), "Incomplete prediction set")
    if not evaluation:
        by = {i: [] for i in ids.values()}
        for r in sorted(results, key=lambda t: -t["score"]):
            if r["score"] >= threshold:
                by[r["image_id"]].append(dict(r, label=NAMES[r["category_id"]]))
        save(
            a.out / "detections.json",
            [dict(image=k, detections=by[i]) for k, i in ids.items()],
        )
        print("Predicted", count, "images in", a.out)
        return
    save(a.out / "predictions.json", results)
    keys = ["test", "test-r1"] if a.split == "test" else ["val"]
    for key in keys:
        _, ann, c, other = split(data, key)
        require(ids == other, "Evaluation partitions do not match")
        metrics = compute(ann, c, results)
        save(a.out / (key + ".json"), metrics)
        print(
            key,
            len(files),
            f"mAP50 {100 * metrics['map50']:.3f}%",
            dict(zip(NAMES, [round(100 * v, 2) for v in metrics["ap"]])),
            flush=True,
        )
