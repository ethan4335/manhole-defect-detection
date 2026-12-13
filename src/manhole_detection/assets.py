"""Portable split contracts. A test set cannot be selected by any training command."""

import hashlib
import json
from collections import Counter
from pathlib import Path

NAMES = [
    "井盖破损",
    "井盖沉陷",
    "井盖凸起",
    "井盖缺失",
    "井盖移位",
    "井周破损",
    "井盖正常",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path, expected):
    require(digest(path) == expected, f"SHA256 mismatch: {path}")
    return path


def locked(path):
    cfg = read(path / "locked.json")
    require(cfg["names"] == NAMES, "Unexpected class order")
    check_file(path / "manhole-v3.pt", cfg["weights_sha256"])
    for k in cfg["models"]:
        require(k.isidentifier(), "Invalid model name")
        check_file(path / (k + ".pt"), cfg["sha256"][k])
    return cfg


def split(data, key):
    require(key in ("train", "val", "test", "test-r1"), "Unknown split")
    base = data / ("test" if key == "test-r1" else key)
    ann = base / ("instances_r1.json" if key == "test-r1" else "instances.json")
    c = read(ann)
    require(
        [(t["id"], t["name"]) for t in c["categories"]] == list(enumerate(NAMES)),
        f"Bad classes in {ann}",
    )
    files = {i["file_name"]: i["id"] for i in c["images"]}
    require(
        len(files) == len(c["images"]) == len(set(files.values())) and files,
        "Duplicate or empty image list",
    )
    require(all(Path(f).name == f for f in files), "Invalid image path")
    return base / "images", ann, c, files


def validate(data):
    ids = {}
    manifest = data / "lineage/split_manifest.jsonl"
    groups = {k: set() for k in ["train", "val", "test"]}
    origins = {}
    for line in manifest.read_text().splitlines():
        r = json.loads(line)
        if r["split"] in groups:
            f = Path(r["source_image"]).name
            groups[r["split"]].add(r["group_id"])
            origins[f] = r["split"]
    for sp in ["train", "val", "test", "test-r1"]:
        images, ann, c, names = split(data, sp)
        require(all((images / f).is_file() for f in names), f"Missing image in {sp}")
        labels = images.parent / ("labels_r1" if sp == "test-r1" else "labels")
        cnt = Counter()
        index = set(names.values())
        for a in c["annotations"]:
            require(
                a["category_id"] in range(7)
                and a["image_id"] in index
                and min(a["bbox"][2:]) > 0,
                ann,
            )
            cnt[a["image_id"]] += 1
        for f, i in names.items():
            y = labels / Path(f).with_suffix(".txt")
            rows = y.read_text().splitlines()
            require(len(rows) == cnt[i], f"Label count mismatch: {y}")
            for r in rows:
                k, *v = r.split()
                require(
                    int(k) in range(7)
                    and len(v) == 4
                    and all(0 <= float(t) <= 1.00001 for t in v),
                    y,
                )
        if sp == "test-r1":
            require(
                names == ids["test"], "R1 must share exactly the original test images"
            )
        else:
            for other in ids:
                require(not set(names).intersection(ids[other]), "Image overlap")
                require(not groups[sp].intersection(groups[other]), "Group overlap")
            require(
                all(origins.get(f, sp) == sp for f in names), "Wrong original split"
            )
            ids[sp] = names
        print(sp, len(names), "images", len(c["annotations"]), "boxes", flush=True)
    names = ids["train"]
    sample = (data / "train/sampling.txt").read_text().splitlines()
    require(
        set(sample) == set(names), "Train resampling list does not match annotations"
    )
    for ver in ("v4", "v7"):
        folder = data / "supplements" / ver
        for r in read(folder / "metadata.json"):
            check_file(folder / (r["tag"] + ".jpg"), r["sha256"])
    return ids


def verify_assets(root, full=False):
    validate(root / "data")
    for k in ["v4", "v7"]:
        locked(root / "models" / k)
    if full:
        with (root / "SHA256SUMS").open(encoding="utf-8") as f:
            for line in f:
                sha, name = line.rstrip("\n").split("  ", 1)
                require(
                    not Path(name).is_absolute() and ".." not in Path(name).parts, name
                )
                check_file(root / name, sha)
    print("Checks passed.")
