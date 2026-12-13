"""Reproduce the selected V7 classifier update or train an independent YOLO11m detector."""

import math
import random
import shutil
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .assets import NAMES, digest, locked, require, save, split
from .dataset import Crops, crops
from .model import YOLO, build, norm


def batches(rows, labels, epochs, seed, paired):
    """Keep number of updates, category order and initial weights matched."""
    by = defaultdict(list)
    for i, (_, k) in enumerate(rows):
        by[k].append(i)
    rng = random.Random(seed)
    for _ in range(epochs):
        ids = list(range(len(rows)))
        for j, k in enumerate(labels):
            for _ in range(5):
                same_class = rng.choice(by[k])
                ids.append(same_class if paired else len(rows) + j)
        rng.shuffle(ids)
        yield ids


def train(a):
    v4 = a.assets / "models/v4"
    cfg = locked(v4)
    seed = 735
    device = torch.device("cuda:0" if a.device == "0" else a.device)
    cuda = device.type == "cuda"
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    a.out.mkdir(parents=True, exist_ok=False)
    items = crops(a.assets / "data", a.cache or a.out / "cache", a.workers)
    web = [k for _, k in items["web"]]
    trainset = Crops(items["train"] + ([] if a.paired else items["web"]))
    valset = Crops(items["val"])
    print("training crops", len(trainset), "validation crops", len(valset), flush=True)
    sampler = []

    def loader(ds, batch, n, sample=None):
        return DataLoader(
            ds,
            batch_size=batch,
            num_workers=n,
            pin_memory=cuda,
            persistent_workers=n > 0,
            sampler=sample,
        )

    tr = loader(trainset, a.batch, a.workers, sampler)
    val = loader(valset, 192, min(4, a.workers))
    m = build()
    m.load_state_dict(
        torch.load(v4 / "diverse.pt", map_location="cpu", weights_only=True)
    )
    m = m.to(device, memory_format=torch.channels_last)
    m.features[:5].requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=m.features[5:].parameters()),
            dict(params=m.classifier.parameters()),
        ],
        weight_decay=0.005,
    )
    schedule = list(batches(items["train"], web, a.epochs, seed, a.paired))
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        [0.000035, 0.00019],
        epochs=a.epochs,
        steps_per_epoch=math.ceil(len(schedule[0]) / a.batch),
        pct_start=0.16,
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.018)
    scaler = torch.cuda.amp.GradScaler(enabled=cuda)
    best = -1
    rows = []
    start = time.time()
    output = a.out / "model"
    output.mkdir()
    weight = output / "diverse_web.pt"
    for epoch, ids in enumerate(schedule, 1):
        sampler[:] = ids
        # Compute gradients while keeping BatchNorm statistics, dropout and stochastic depth fixed.
        m.eval()
        for j, (x, y) in enumerate(tr):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                loss = criterion(m(norm(x, device)), y.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            if j % 50 == 0:
                print("step", epoch, j, len(tr), round(loss.item(), 4), flush=True)
        matrix = np.zeros((7, 7), dtype=int)
        with torch.inference_mode(), torch.autocast(device.type, enabled=cuda):
            for x, y in val:
                pred = m(norm(x, device)).argmax(1).cpu().numpy()
                np.add.at(matrix, (y.numpy(), pred), 1)
        require(np.all(matrix.sum(axis=1) > 0), "Missing validation class")
        rec = matrix.diagonal() / matrix.sum(axis=1)
        score = float(rec.mean())
        row = dict(
            epoch=epoch,
            recall=rec.tolist(),
            mean=score,
            matrix=matrix.tolist(),
            seconds=time.time() - start,
        )
        rows.append(row)
        save(a.out / "history.json", rows)
        print("epoch", epoch, "crop macro recall", score, flush=True)
        if score > best:
            best = score
            torch.save(m.state_dict(), weight)
            save(a.out / "chosen.json", row)
    for f in ["control.pt", "manhole-v3.pt"]:
        shutil.copyfile(v4 / f, output / f)
    cfg.update(
        recipe="paired" if a.paired else "v7",
        models=["control", "diverse_web"],
        sha256={"control": cfg["sha256"]["control"], "diverse_web": digest(weight)},
    )
    save(output / "locked.json", cfg)
    locked(output)
    print("Model ready:", output)


def train_detector(a):
    """Fit a single detector on all V2 training images. Write caches inside the run."""
    data = a.assets / "data"
    weights = a.model or a.assets / "models/pretrained/yolo11m.pt"
    require(weights.is_file(), f"Missing YOLO checkpoint: {weights}")
    require(a.imgsz > 0 and a.imgsz % 32 == 0, "imgsz must be a multiple of 32")
    root = a.out.resolve()
    require(not root.is_relative_to(a.assets), "Keep runs outside the archive")
    root.mkdir(exist_ok=False, parents=True)
    for sp in ["train", "val"]:
        directory, _, _, files = split(data, sp)
        order = (
            (data / "train/sampling.txt").read_text().splitlines()
            if sp == "train"
            else sorted(files)
        )
        require(set(order) == set(files), f"Unexpected {sp} list")
        if a.smoke:
            order = sorted(files)[:64]
        # Ultralytics locates labels by replacing /images/ with /labels/. Keep the archive read-only.
        folder = root / "input" / sp
        folder.mkdir(parents=True)
        (folder / "images").symlink_to(directory, target_is_directory=True)
        (folder / "labels").symlink_to(
            directory.parent / "labels", target_is_directory=True
        )
        (folder / "files.txt").write_text(
            "".join(str(folder / "images" / f) + "\n" for f in order)
        )
    config = root / "dataset.yaml"
    save(
        config,
        {
            "path": str(root),
            "names": NAMES,
            "train": "input/train/files.txt",
            "val": "input/val/files.txt",
        },
    )
    m = YOLO(str(weights))

    def audit(t):
        ds = t.train_loader.dataset
        require(
            all("/input/train/labels/" in f for f in ds.label_files),
            "Unexpected training path",
        )
        print("detector input", len(ds), len(t.test_loader.dataset), flush=True)

    m.add_callback("on_train_start", audit)
    m.train(
        data=str(config),
        device=a.device,
        project=str(root),
        name="detector",
        imgsz=a.imgsz,
        epochs=1 if a.smoke else a.epochs,
        batch=a.batch,
        workers=a.workers,
        amp=a.device == "0",
        seed=42,
        optimizer="AdamW",
        lr0=0.00035,
        lrf=0.06,
        warmup_epochs=1.0,
        warmup_bias_lr=0.0,
        mosaic=0.3,
        close_mosaic=0 if a.smoke else min(4, a.epochs - 1),
        scale=0.35,
        cos_lr=True,
        cache=False,
        patience=0,
        plots=False,
        save=True,
        verbose=False,
    )
    print("Standalone detector:", root / "detector/weights/best.pt")
