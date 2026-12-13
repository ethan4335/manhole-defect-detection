"""Regenerate the V4/V7 classification inputs without the old server caches."""

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
from torch.utils.data import Dataset

from .assets import check_file, digest, read, require, save, split
from .model import context, load, tensor


class Crops(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, k = self.rows[idx]
        return tensor(load(path)), k


def crops(data, cache, workers):
    """The key includes all four annotation sources. No test path is accepted."""
    paths = [data / k / "instances.json" for k in ("train", "val")] + [
        data / "supplements" / v / "metadata.json" for v in ("v4", "v7")
    ]
    key = hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()[:16]
    root = cache / key
    root.mkdir(exist_ok=True, parents=True)
    index = root / "index.json"
    if not index.exists():
        rows = defaultdict(list)
        jobs = []
        for sp in ["train", "val"]:
            images, _, c, ids = split(data, sp)
            by_file = defaultdict(list)
            names = {idx: f for f, idx in ids.items()}
            for box in c["annotations"]:
                f = names[box["image_id"]]
                if not f.startswith("v2_grid_"):
                    by_file[f].append((box["category_id"], box["bbox"]))
            for f in sorted(by_file):
                jobs.append((sp, images / f, by_file[f], False))
        for ver in ["v4", "v7"]:
            parent = data / "supplements" / ver
            for r in read(parent / "metadata.json"):
                f = check_file(parent / (r["tag"] + ".jpg"), r["sha256"])
                labels = (
                    [(r["cls"], r["bbox"])]
                    if ver == "v4"
                    else [(b[0], b[1:]) for b in r["boxes"]]
                )
                jobs.append(("train" if ver == "v4" else "web", f, labels, True))

        def convert(item):
            i, (sp, path, labels, relative) = item
            im = load(path)
            h, w = im.shape[:2]
            out = []
            for j, (k, b) in enumerate(labels):
                x, y, width, height = b
                if relative:
                    b = [x * w, y * h, width * w, height * h]
                name = f"{i}_{j}.jpg"
                require(
                    cv2.imwrite(
                        str(root / name), context(im, b), [cv2.IMWRITE_JPEG_QUALITY, 96]
                    ),
                    name,
                )
                out.append((name, k))
            return sp, out

        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for i, (sp, items) in enumerate(pool.map(convert, enumerate(jobs))):
                rows[sp].extend(items)
                if i % 2000 == 0:
                    print("cache", i, len(jobs), flush=True)
        save(index, rows)
    raw = read(index)
    return {sp: [(root / f, k) for f, k in raw[sp]] for sp in ("train", "val", "web")}
