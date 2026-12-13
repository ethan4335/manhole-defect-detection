"""Six-view YOLO11m detector with two context-crop EfficientNet-B0 classifiers."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torchvision
from torch import nn
from ultralytics import YOLO as YOLO

from .fusion import as_rows, fuse, iou


def context(im, bbox, side=256):
    x, y, w, h = bbox
    cx = x + w * 0.5
    cy = y + h * 0.5
    bw = max(1.65 * w, 1.24 * h, 12)
    bh = max(1.85 * h, 0.87 * w, 12)
    W, H = (im.shape[1], im.shape[0])
    left, t = (int(round(cx - bw / 2)), int(round(cy - bh / 2)))
    r, b = (int(round(cx + bw / 2)), int(round(cy + bh / 2)))
    a = im[max(t, 0) : min(H, b), max(left, 0) : min(W, r)]
    if not a.size:
        raise ValueError(bbox)
    a = cv2.copyMakeBorder(
        a, max(0, -t), max(0, b - H), max(0, -left), max(0, r - W), cv2.BORDER_REPLICATE
    )
    return cv2.resize(
        a,
        (side, side),
        interpolation=cv2.INTER_AREA if min(a.shape[:2]) > side else cv2.INTER_LINEAR,
    )


def tensor(frame):
    frame = cv2.resize(frame, (224, 224))
    return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def build():
    m = torchvision.models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(1280, 7))
    return m


def norm(x, device):
    x = x.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def groups(p):
    by = defaultdict(list)
    for i, q in enumerate(p):
        by[q.get("image_id", 0)].append(i)
    out = []
    for ids in by.values():
        gs = []
        for i in sorted(ids, key=lambda j: -p[j]["score"]):
            ov, j = max(
                ((iou(p[i]["bbox"], p[g[0]]["bbox"]), j) for j, g in enumerate(gs)),
                default=(0, -1),
            )
            if ov >= 0.62:
                gs[j].append(i)
            else:
                gs.append([i])
        out += gs
    return out


def net(path, device):
    m = build()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict(m, x):
    out = []
    device = next(m.parameters()).device
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        for i in range(0, len(x), 256):
            t = norm(torch.as_tensor(x[i : i + 256]), device)
            out.append(((m(t).float() + m(t.flip(3)).float()) * 0.5).cpu().numpy())
    return np.concatenate(out)


def load(path):
    a = cv2.imread(str(path))
    if a is None:
        raise ValueError(f"Cannot decode {path}")
    return a


def infer(model, files, passes, device="0", batch=8):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        for offset in range(0, len(files), batch):
            paths = files[offset : offset + batch]
            frames = list(pool.map(load, paths))
            views = [{} for p in paths]
            for size in passes:
                data = frames if size > 0 else [cv2.flip(a, 1) for a in frames]
                preds = model.predict(
                    data,
                    imgsz=abs(size),
                    device=device,
                    rect=False,
                    conf=0.001,
                    iou=0.70,
                    max_det=100,
                    agnostic_nms=False,
                    verbose=False,
                    save=False,
                )
                assert len(paths) == len(preds)
                for p, a, v in zip(preds, frames, views):
                    rows = as_rows(p)
                    if size < 0:
                        for b in rows:
                            x, y, w, h = b["bbox"]
                            b["bbox"][0] = max(0, a.shape[1] - x - w)
                    v[size] = rows
            yield from zip(paths, views)


def merged(v, passes):
    return fuse([v[k] for k in passes]) if len(passes) > 1 else v[passes[0]]
