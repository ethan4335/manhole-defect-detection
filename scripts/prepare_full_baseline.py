"""Audit the merged source and create a reproducible group-disjoint full-data split.

The source dataset is read only. On APFS, clonefile creates independent
copy-on-write files, so trainer caches and potential image repair cannot modify
the originals or require a second physical copy of the full dataset.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from smoke_train import ROOT, NAMES, SEED, lineage_keys

OUT = ROOT / "outputs" / "full_baseline"
DEST = ROOT / "data" / "full_v1"
AUDIT = OUT / "audit.jsonl"
SPLITS = ("train", "val", "test")


def stem(r):
    return Path(r["source"]["image"]).stem


def kind(r):
    return (r["source"].get("lineage") or {}).get("kind")


def original(r):
    return kind(r) == "original" or r["source"]["source_key"] == "d40"


class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True


def hash_bits(bits):
    return int.from_bytes(np.packbits(bits.flatten()).tobytes(), "big")


def perceptual(im):
    arr = np.asarray(im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    co = cv2.dct(arr)[:8, :8].flatten()[1:]
    ph = hash_bits(co > np.median(co))
    dh = np.asarray(im.resize((9, 8), Image.Resampling.LANCZOS))
    return ph, hash_bits(dh[:, 1:] > dh[:, :-1])


def check_one(item, dataset):
    i, r = item
    row = {"index": i, "image": r["image"], "ok": False}
    try:
        image, label = dataset / r["image"], dataset / r["label"]
        if image.stem != label.stem:
            raise ValueError("image/label stem mismatch")
        raw = image.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != r["image_sha256"]:
            raise ValueError("image SHA-256 differs from manifest")
        label_raw = label.read_bytes()
        if hashlib.sha256(label_raw).hexdigest() != r["label_sha256"]:
            raise ValueError("label SHA-256 differs from manifest")
        actual = Counter()
        # Confirm normalized box bounds and compare class supports to manifest.
        for line in label_raw.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError("invalid YOLO label width")
            c = int(fields[0])
            x, y, w, h = map(float, fields[1:])
            if c not in range(len(NAMES)) or not all(map(math.isfinite, (x,y,w,h))):
                raise ValueError("invalid class or non-finite coordinates")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized box")
            if min(x-w/2,y-h/2,1-x-w/2,1-y-h/2) < -1e-4:
                raise ValueError("box outside image")
            actual[c] += 1
        if actual != Counter(o["class_id"] for o in r["objects"]):
            raise ValueError("box class counts disagree with manifest")
        with Image.open(io.BytesIO(raw)) as pic:
            size = pic.size
            orientation = pic.getexif().get(274, 1)
            oriented_size = size[::-1] if orientation in (5,6,7,8) else size
            if (r["width"],r["height"]) not in (size, oriented_size):
                raise ValueError(f"image dimensions mismatch: {size}")
            # Reduced JPEG decoding keeps the full 30k-image scan practical.
            if pic.format == "JPEG":
                if not raw.endswith(b"\xff\xd9"):
                    end = raw.rfind(b"\xff\xd9") + 2
                    if end <= 1:
                        raise ValueError("JPEG missing EOI marker")
                    # Validate the full decode before admitting images with
                    # camera/appended metadata after the JPEG EOI marker.
                    pic.load()
                    row["jpeg_clean_end"] = end
                    row["warning"] = "jpeg_trailing_bytes_removed_on_clone"
                else:
                    pic.draft("L", (256, 256))
            pic = ImageOps.exif_transpose(pic)
            pic.thumbnail((256, 256))
            gray = pic.convert("L")
            ph, dh = perceptual(gray)
            pf, df = perceptual(ImageOps.mirror(gray))
        row.update(ok=True, file_sha256=sha, phash=ph, dhash=dh, phash_flip=pf, dhash_flip=df,
                   class_counts=dict(actual))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def audit(records, dataset, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    if AUDIT.is_file():
        rows = [json.loads(line) for line in AUDIT.open(encoding="utf-8")]
        if len(rows) == len(records) and all(row["index"] == i and row["image"] == records[i]["image"]
                                              for i,row in enumerate(rows)):
            retry = [i for i,row in enumerate(rows) if row.get("error") ==
                     "ValueError: JPEG does not end in EOI (trainer may repair it)"]
            if retry:
                print(f"Rechecking {len(retry)} JPEGs with trailing bytes using full decode",flush=True)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    for row in executor.map(lambda i: check_one((i,records[i]),dataset), retry):
                        rows[row["index"]]=row
                tmp=AUDIT.with_suffix(".jsonl.partial")
                with tmp.open("w",encoding="utf-8") as f:
                    for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
                tmp.replace(AUDIT)
                print(f"Recovered {sum(rows[i]['ok'] for i in retry)}/{len(retry)} JPEGs",flush=True)
            print("Reusing completed full audit", flush=True)
            return rows
        raise RuntimeError("Existing audit does not match source manifest; move it aside explicitly.")
    tmp = AUDIT.with_suffix(".jsonl.partial")
    start = time.monotonic()
    rows = []
    with tmp.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as executor:
        # Use bounded batches to avoid buffering all decoded images.
        for offset in range(0, len(records), 256):
            batch = list(enumerate(records[offset:offset+256], offset))
            for row in executor.map(lambda item: check_one(item, dataset), batch):
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if len(rows) % 1024 == 0 or len(rows) == len(records):
                print(f"audit {len(rows)}/{len(records)}; valid={sum(r['ok'] for r in rows)}; elapsed={time.monotonic()-start:.1f}s", flush=True)
    tmp.replace(AUDIT)
    return rows


def link_metadata(records, rows, dsu):
    keys = {}
    stems = {}
    unions = Counter()
    for i, r in enumerate(records):
        if not rows[i]["ok"]:
            continue
        if r["split"] == "train":
            stems[(r["source"]["source_key"], stem(r))] = i
        for key in lineage_keys(r) | {("sha256", rows[i]["file_sha256"])}:
            if key in keys:
                if dsu.union(i, keys[key]):
                    unions["hash_or_lineage"] += 1
            else:
                keys[key] = i
    for i,r in enumerate(records):
        if not rows[i]["ok"]:
            continue
        parent = (r["source"].get("lineage") or {}).get("parent_train_stem")
        if parent:
            p = stems.get((r["source"]["source_key"], parent))
            if p is not None and dsu.union(i,p):
                unions["explicit_parent"] += 1

    # Convex numbered files are suspected sequential captures. Merge nearby
    # frame numbers across base_/normal_ aliases, not just identical images.
    seq = defaultdict(list)
    captures = defaultdict(list)
    gps = defaultdict(list)
    for i,r in enumerate(records):
        if not rows[i]["ok"] or not original(r):
            continue
        st = stem(r)
        sk = r["source"]["source_key"]
        m = re.fullmatch(r"(base_new23_|base_|normal_)(\d+)", st)
        if sk == "convex" and m:
            family = "new23" if m[1] == "base_new23_" else "base_normal"
            seq[family].append((int(m[2]),i))
        # Phone filenames sometimes preserve acquisition time; conservatively
        # keep short consecutive capture bursts together across merged sources.
        m = re.search(r"IMG[_-]?(20\d{6})[_-]?(\d{6})(?!\d)", st, re.I)
        if m:
            try:
                dt = datetime.strptime(m[1]+m[2], "%Y%m%d%H%M%S")
                captures[dt.date()].append((dt.timestamp(),i))
            except ValueError:
                pass
        # Geographic position in vehicle survey filenames (local only).
        m = re.search(r"lat(-?\d+\.\d+)_lon(-?\d+\.\d+)", st)
        if m:
            lat,lon = float(m[1]),float(m[2])
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                x,y = lon*111320*math.cos(math.radians(lat)), lat*111320
                cell = (math.floor(x/20), math.floor(y/20))
                for a in range(cell[0]-1,cell[0]+2):
                    for b in range(cell[1]-1,cell[1]+2):
                        for xp,yp,j in gps[(a,b)]:
                            if (xp-x)**2+(yp-y)**2 <= 20**2 and dsu.union(i,j):
                                unions["geo_20m"] += 1
                gps[cell].append((x,y,i))
    for values, gap, label in [(v,5,"near_frame_number") for v in seq.values()] + [
            (v,60,"phone_capture_burst") for v in captures.values()]:
        values.sort()
        for (a,i),(b,j) in zip(values,values[1:]):
            if b-a <= gap and dsu.union(i,j):
                unions[label] += 1
    return keys, stems, unions


def link_perceptual(rows, dsu):
    """Exact all-pairs pHash screening (original + derived images), with dHash cross-check."""
    indices = np.array([i for i,r in enumerate(rows) if r["ok"]], dtype=np.int64)
    ph = np.array([rows[i]["phash"] for i in indices], dtype=np.uint64)
    dh = np.array([rows[i]["dhash"] for i in indices], dtype=np.uint64)
    pf = np.array([rows[i]["phash_flip"] for i in indices], dtype=np.uint64)
    df = np.array([rows[i]["dhash_flip"] for i in indices], dtype=np.uint64)
    col = np.arange(len(indices))
    matches = merged = 0
    start = time.monotonic()
    for off in range(0,len(indices),128):
        right = min(off+128,len(indices))
        ix = np.arange(off,right)
        for other_ph,other_dh in ((ph,dh),(pf,df)):
            dist = np.bitwise_count(ph[off:right,None] ^ other_ph[None,:])
            a,b = np.nonzero((dist <= 8) & (col[None,:] > ix[:,None]))
            a = a + off
            keep = np.bitwise_count(dh[a] ^ other_dh[b]) <= 12
            for x,y in zip(a[keep],b[keep]):
                matches += 1
                merged += int(dsu.union(int(indices[x]),int(indices[y])))
        if right % 2048 == 0 or right == len(indices):
            print(f"near-duplicate screen {right}/{len(indices)}; matches={matches}; elapsed={time.monotonic()-start:.1f}s",flush=True)
    return {"pairs_passing_phash_and_dhash":matches,"group_merges":merged}


def split_groups(records, rows, dsu, keys, stems):
    valid = [i for i,row in enumerate(rows) if row["ok"]]
    origs = [i for i in valid if original(records[i])]
    groups = defaultdict(list)
    for i in origs:
        groups[dsu.find(i)].append(i)
    if not groups:
        raise RuntimeError("No valid original groups")
    source_names = sorted({r["source"]["source_key"] for r in records})
    origin_idx = {s:1+len(NAMES)+j for j,s in enumerate(source_names)}
    # Group stratification balances image count, class support and source mix.
    vectors = {}
    for g, members in groups.items():
        v = np.zeros(1+len(NAMES)+len(source_names),dtype=np.float64)
        v[0] = len(members)
        for i in members:
            r=records[i]
            v[origin_idx[r["source"]["source_key"]]] += 1
            for obj in r["objects"]:
                v[1+obj["class_id"]] += 1
        vectors[g] = v
    total = sum(vectors.values())
    ratios = np.array([.8,.1,.1])
    target = ratios[:,None] * total[None,:]
    weight = 1 / np.maximum(target,1)
    best = None
    for attempt in range(12):
        rng = random.Random(SEED+attempt)
        order = list(vectors)
        rng.shuffle(order)
        order.sort(key=lambda g: max(vectors[g]/np.maximum(total,1)), reverse=True)
        counts = np.zeros_like(target)
        assign = {}
        for g in order:
            v = vectors[g]
            cost = (((counts+v-target)**2-(counts-target)**2)*weight).sum(axis=1)
            idx = int(np.argmin(cost))
            counts[idx] += v
            assign[g] = SPLITS[idx]
        score = float((((counts-target)**2)*weight).sum())
        if (counts[:,1:1+len(NAMES)] <= 0).any():
            score += 1e12
        if best is None or score < best[0]:
            best = score, assign, counts
    _, assign, counts = best
    if (counts[:,1:1+len(NAMES)] <= 0).any():
        raise RuntimeError("At least one class is missing in a split")

    # Retain one original per exact pixel/file hash. If repeated originals
    # disagree in class support, quarantine the exact group from evaluation.
    orig_keys = defaultdict(list)
    for i in origs:
        orig_keys[("pixel",records[i].get("pixel_sha256") or rows[i]["file_sha256"])].append(i)
    chosen = {}
    reasons = {}
    for members in orig_keys.values():
        if len(members)>1 and len({tuple(sorted(rows[i]["class_counts"].items())) for i in members})>1:
            for i in members:
                reasons[i] = "conflicting_exact_duplicate"
            continue
        rep = min(members)
        chosen[rep] = assign[dsu.find(rep)]
        for i in members:
            if i!=rep:
                reasons[i]="redundant_exact_original"
    orig_roots = {dsu.find(i) for i in chosen}
    orig_groups = {((records[i]["source"].get("lineage") or {}).get("source_group")) for i in chosen}
    known_orig_stems = {(records[i]["source"]["source_key"],stem(records[i])) for i in origs}
    for i in valid:
        if original(records[i]):
            continue
        r=records[i]; lin=r["source"].get("lineage") or {}
        parent=lin.get("parent_train_stem"); group=lin.get("source_group")
        known = bool((group and group in orig_groups) or
                     (parent and (r["source"]["source_key"],parent) in known_orig_stems))
        if not known or dsu.find(i) not in orig_roots:
            reasons[i] = "unresolved_augmentation_parent"
        elif assign.get(dsu.find(i)) == "train":
            chosen[i]="train"
        else:
            reasons[i]="augmentation_of_heldout_group"
    for i,row in enumerate(rows):
        if not row["ok"]:
            reasons[i]="audit_failed"
    return chosen,reasons,groups


def load_coco(dataset):
    index = {}
    for s in ("train","val"):
        d=json.loads((dataset/"annotations"/f"instances_{s}.json").read_text(encoding="utf-8"))
        if {c["id"]:c["name"] for c in d["categories"]} != dict(enumerate(NAMES)):
            raise RuntimeError("COCO category order mismatch")
        anns=defaultdict(list)
        for a in d["annotations"]: anns[a["image_id"]].append(a)
        for im in d["images"]:
            index[(s,im["id"])]=(im,anns[im["id"]])
    return index


def safe_clone(src,dst,clone,clean_end=None):
    if dst.exists():
        if dst.stat().st_size != (clean_end or src.stat().st_size):
            raise RuntimeError(f"Existing clone differs in size: {dst}")
        return
    if clone is None or clone(os.fsencode(src),os.fsencode(dst),0)!=0:
        errno=ctypes.get_errno()
        raise OSError(errno,"APFS clonefile failed; no full physical copy was made",str(dst))
    if clean_end:
        # clonefile is copy-on-write with a separate inode, never a hard link.
        if src.stat().st_ino == dst.stat().st_ino:
            raise RuntimeError("Unexpected hard link; refusing to modify it.")
        with dst.open("r+b") as f: f.truncate(clean_end)


def materialize(records, rows, chosen, reasons, groups, dsu, dataset, meta):
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/"data.yaml").exists():
        raise RuntimeError("Full split already exists; refusing to overwrite it.")
    libc=ctypes.CDLL(None,use_errno=True); clone=getattr(libc,"clonefile",None)
    if clone is not None:
        clone.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int]; clone.restype=ctypes.c_int
    for s in SPLITS:
        (DEST/"images"/s).mkdir(parents=True,exist_ok=True)
        (DEST/"labels"/s).mkdir(parents=True,exist_ok=True)
    (DEST/"annotations").mkdir(exist_ok=True)
    source_coco=load_coco(dataset)
    data={s:{"info":{"description":"manhole full v1 grouped split"},"images":[],"annotations":[],
             "categories":[{"id":i,"name":n} for i,n in enumerate(NAMES)]} for s in SPLITS}
    supports={s:Counter() for s in SPLITS}
    sources={s:Counter() for s in SPLITS}
    aug={s:0 for s in SPLITS}
    split_roots=defaultdict(set)
    root_splits=defaultdict(set)
    seen_hashes=defaultdict(set)
    # Validate selected records and COCO mapping before generating files.
    for i,s in chosen.items():
        r=records[i]
        im,anns=source_coco[(r["split"],r["coco_image_id"])]
        if im["file_name"] != Path(r["image"]).name or (im["width"],im["height"])!=(r["width"],r["height"]):
            raise RuntimeError(f"COCO image disagreement: {r['image']}")
        if Counter(a["category_id"] for a in anns)!=Counter(o["class_id"] for o in r["objects"]):
            raise RuntimeError(f"COCO annotation class count disagreement: {r['image']}")
        root_splits[dsu.find(i)].add(s)
        for k in lineage_keys(r): seen_hashes[k].add(s)
        split_roots[s].add(dsu.find(i))
    assert all(len(v)==1 for v in root_splits.values())
    assert all(len(v)==1 for v in seen_hashes.values())
    iid=aid=0
    start=time.monotonic()
    manifest_path=DEST/"split_manifest.jsonl"
    with manifest_path.open("w",encoding="utf-8") as f:
        for i,r in enumerate(records):
            s=chosen.get(i)
            item={"source_image":r["image"],"source_label":r["label"],"group_id":dsu.find(i),
                  "source_key":r["source"]["source_key"],"kind":kind(r),
                  "split":s or "excluded","reason":reasons.get(i)}
            f.write(json.dumps(item,ensure_ascii=False)+"\n")
            if not s:
                continue
            src=dataset/r["image"]; imname=src.name; label=dataset/r["label"]
            safe_clone(src,DEST/"images"/s/imname,clone,rows[i].get("jpeg_clean_end"))
            shutil.copyfile(label,DEST/"labels"/s/label.name)
            im,anns=source_coco[(r["split"],r["coco_image_id"])]
            iid+=1
            data[s]["images"].append({**im,"id":iid})
            for a in anns:
                aid+=1
                data[s]["annotations"].append({**a,"id":aid,"image_id":iid})
                supports[s][a["category_id"]]+=1
            sources[s][r["source"]["source_key"]]+=1
            aug[s]+=int(not original(r))
            if iid%2048==0:
                print(f"materialized {iid}/{len(chosen)} in {time.monotonic()-start:.1f}s",flush=True)
    stats={}
    for s in SPLITS:
        if set(supports[s]) != set(range(len(NAMES))):
            raise RuntimeError(f"Missing classes in {s}")
        assert aug[s]==0 or s=="train"
        (DEST/"annotations"/f"instances_{s}.json").write_text(json.dumps(data[s],ensure_ascii=False),encoding="utf-8")
        stats[s]={"images":len(data[s]["images"]),"boxes":len(data[s]["annotations"]),
                  "boxes_by_class":dict(sorted(supports[s].items())),"sources":dict(sources[s]),
                  "groups":len(split_roots[s]),"augmentation_images":aug[s]}
    summary={"source":str(dataset),"split_version":"full_v1","seed":SEED,
             "manifest_rows":len(records),"audit_valid":sum(r["ok"] for r in rows),
             "audit_failure_reasons":dict(Counter(r.get("error") for r in rows if not r["ok"])),
             "audit_warnings":dict(Counter(r.get("warning") for r in rows if r.get("warning"))),
             "group_count_original":len(groups),
             "largest_original_groups":sorted(map(len,groups.values()), reverse=True)[:10],
             "split_counts":stats,"excluded":dict(Counter(reasons.values())),**meta,
             "limitations":["No externally acquired test data.",
                            "Official lineage plus exact file/pixel hashes and pHash/dHash screening, neighboring convex frame IDs, capture-time bursts and GPS groups; unknown physical manhole linkage may remain.",
                            "JPEG audit decodes a reduced-resolution image; VOC coordinates rely on prior source verification.",
                            "Unresolved historical augmentations excluded; linked augmentations only retained for train groups."],
             "cross_split_group_conflicts":0,"cross_split_known_keys_conflicts":0}
    (DEST/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"split_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (DEST/"data.yaml").write_text(f"path: {json.dumps(str(DEST),ensure_ascii=False)}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 7\nnames: {json.dumps(NAMES,ensure_ascii=False)}\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT.parent/"1116"/"dataset")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--audit-only",action="store_true")
    args=p.parse_args()
    dataset=args.dataset.resolve()
    records=[json.loads(line) for line in (dataset/"manifest.jsonl").open(encoding="utf-8")]
    if (dataset/"classes.txt").read_text(encoding="utf-8-sig").splitlines()!=NAMES:
        raise RuntimeError("Class ordering mismatch")
    rows=audit(records,dataset,args.workers)
    print("Audit complete",sum(row["ok"] for row in rows),"/",len(rows),flush=True)
    if args.audit_only: return
    if (DEST/"data.yaml").exists():
        print((DEST/"summary.json").read_text(encoding="utf-8")); return
    dsu=DSU(len(records))
    keys,stems,unions=link_metadata(records,rows,dsu)
    print("Metadata group merges",dict(unions),flush=True)
    ph=link_perceptual(rows,dsu)
    chosen,reasons,groups=split_groups(records,rows,dsu,keys,stems)
    print("Assigned",Counter(chosen.values()),"excluded",Counter(reasons.values()),flush=True)
    materialize(records,rows,chosen,reasons,groups,dsu,dataset,
                {"metadata_group_merges":dict(unions),"perceptual_screen":ph})


if __name__=="__main__":
    main()
