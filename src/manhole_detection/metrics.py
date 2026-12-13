"""COCO AP and fixed-threshold diagnostic counts in original-image coordinates."""

import contextlib
import io
from collections import Counter, defaultdict

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    z = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return z / (w * h + s * t - z) if z else 0.0


def diagnose(c, p, threshold=0.25):
    by = defaultdict(list)
    det = defaultdict(list)
    dims = {i["id"]: max(i["width"], i["height"]) for i in c["images"]}
    sources = {i["id"]: i["file_name"].split("__")[0] for i in c["images"]}
    for b in c["annotations"]:
        by[b["image_id"]].append(b)
    for b in p:
        if b["score"] >= threshold:
            det[b["image_id"]].append(b)
    stats = []
    for k in range(7):
        stats.append(
            dict(
                cls=k,
                matched=0,
                miss=0,
                other=Counter(),
                loc=0,
                background=0,
                duplicates=0,
                wrong=Counter(),
                size=defaultdict(Counter),
                source=defaultdict(Counter),
                alarm=0,
            )
        )
    for i, ls in by.items():
        pred = sorted(det[i], key=lambda x: -x["score"])
        hit = set()
        for a in pred:
            k = a["category_id"]
            s = stats[k]
            gs = [(iou(a["bbox"], b["bbox"]), j) for j, b in enumerate(ls)]
            ov, j = max(
                ((o, j) for o, j in gs if ls[j]["category_id"] == k and j not in hit),
                default=(0, None),
            )
            if ov >= 0.5:
                hit.add(j)
                s["matched"] += 1
                continue
            ov, j = max(gs)
            if ov < 0.1:
                s["background"] += 1
            elif ov < 0.5:
                s["loc"] += 1
            elif ls[j]["category_id"] == k:
                s["duplicates"] += 1
            else:
                s["wrong"][ls[j]["category_id"]] += 1
        for j, b in enumerate(ls):
            k = b["category_id"]
            s = stats[k]
            t = "hit" if j in hit else "miss"
            s["size"]["small" if min(b["bbox"][2:]) * 960 / dims[i] < 32 else "large"][
                t
            ] += 1
            s["source"][sources[i]][t] += 1
            high = [q for q in pred if iou(q["bbox"], b["bbox"]) >= 0.5]
            if j not in hit:
                if not high:
                    s["miss"] += 1
                else:
                    s["other"][high[0]["category_id"]] += 1
            if k == 6 and all(q["category_id"] == 6 for q in ls):
                for q in high:
                    if q["category_id"] != 6:
                        stats[q["category_id"]]["alarm"] += 1
                        break
    return stats


def compute(ann, c, p):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann))
        if p:
            dt = gt.loadRes([dict(q) for q in p])
        else:
            dt = COCO()
            dt.dataset = dict(c, annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    assert ev.params.catIds == list(range(7))
    ap = [float(ev.eval["precision"][0, :, k, 0, -1].mean()) for k in range(7)]
    d = diagnose(c, p)
    for x in d:
        x["tp"] = x["matched"]
        x["fp"] = (
            sum(x["wrong"].values()) + x["loc"] + x["background"] + x["duplicates"]
        )
        x["count"] = x["matched"] + x["miss"] + sum(x["other"].values())
        x["recall"] = x["tp"] / x["count"]
    assert sum(x["count"] for x in d) == len(c["annotations"])
    r = dict(
        map50=float(ev.stats[1]),
        map5095=float(ev.stats[0]),
        floor=min(ap),
        ap=ap,
        alarms=sum(x["alarm"] for x in d),
        recall=sum(x["recall"] for x in d[:6]) / 6,
        details=d,
    )
    assert abs(sum(ap) / 7 - r["map50"]) < 1e-7
    return r
