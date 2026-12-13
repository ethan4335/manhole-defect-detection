"""Class-wise consensus for multiple full-image passes, in original pixel coordinates."""

from collections import defaultdict

import numpy as np


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    z = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return z / (w * h + s * t - z) if z else 0.0


def fuse(views, threshold=0.50):
    by = defaultdict(list)
    for view, rows in enumerate(views):
        for item in rows:
            by[item["category_id"]].append((view, item["score"], item["bbox"]))
    predictions = []
    for k, rows in by.items():
        groups = []
        for v, score, box in sorted(rows, key=lambda r: -r[1]):
            overlap, j = max(
                ((iou(g[0], box), j) for j, g in enumerate(groups)), default=(0, None)
            )
            if overlap < threshold:
                groups.append([box, score, {v}])
            else:
                g = groups[j]
                if v in g[2]:
                    continue
                g[0] = [
                    (a * g[1] + b * score) / (g[1] + score) for a, b in zip(g[0], box)
                ]
                g[1] += score
                g[2].add(v)
        for box, score, counts in groups:
            predictions.append(dict(category_id=k, bbox=box, score=score / len(views)))
    return sorted(predictions, key=lambda r: -r["score"])[:100]


def as_rows(result):
    rows = []
    for x, y, X, Y, p, k in result.boxes.data.cpu().tolist():
        if X > x and Y > y:
            rows.append(dict(category_id=int(k), bbox=[x, y, X - x, Y - y], score=p))
    return rows


def adjust(rows, dims, scale, merge, outer=True):
    out = []
    merged = defaultdict(list)
    for q in sorted(rows, key=lambda a: -a["score"]):
        k = q["category_id"]
        idx = q.get("image_id", 0)
        w, h = dims[idx]
        b = q["bbox"]
        s = q["score"]
        ls = merged[idx, k]
        if k in merge:

            def overlap(g):
                a = g[0]
                v = iou(a, b)
                aa = a[2] * a[3]
                ab = b[2] * b[3]
                return (
                    v * (aa + ab) / (1 + v) / max(min(aa, ab), 1e-6) if v > 0.15 else 0
                )

            ov, j = max(((overlap(g), j) for j, g in enumerate(ls)), default=(0, -1))
            if ov >= 0.76:
                g = ls[j]
                if outer and k == 4:
                    if (
                        s >= max(0.10, 0.28 * g[2]["score"])
                        and b[2] * b[3] > g[0][2] * g[0][3]
                    ):
                        g[0] = b
                else:
                    g[0] = [(x * g[1] + y * s) / (g[1] + s) for x, y in zip(g[0], b)]
                g[1] += s
                continue
        ls.append([b, s, q])
    for (idx, k), ls in merged.items():
        w, h = dims[idx]
        for b, mass, q in ls:
            x, y, bw, bh = b
            a = scale[k]
            left = max(0, x - (a - 1) * bw / 2)
            t = max(0, y - (a - 1) * bh / 2)
            r = min(w, x + (a + 1) * bw / 2)
            bot = min(h, y + (a + 1) * bh / 2)
            out.append(
                dict(
                    q,
                    bbox=[left, t, r - left, bot - t],
                    score=q["score"] + 0.45 * (mass - q["score"]) * (1 - q["score"])
                    if mass > q["score"]
                    else q["score"],
                )
            )
    return out


def combine(p, gs, logits, alpha, style="blend", temp=1.0):
    if np.isscalar(alpha):
        alpha = [alpha] * 7
    z = logits.astype(float) / temp
    z = np.exp(z - z.max(1, keepdims=True))
    probs = (z / z.sum(1, keepdims=True)).tolist()
    out = []
    assert len(probs) == len(gs)
    for g, pr in zip(gs, probs):
        top = p[g[0]]
        q = top["score"]
        used = set()
        for i in g:
            b = p[i]
            k = b["category_id"]
            a = alpha[k]
            s = b["score"]
            if a > 0:
                if style == "geom":
                    s = s ** (1 - a) * (pr[k] * q) ** a
                elif style == "penalty":
                    s = s * (0.02 + pr[k]) ** a
                else:
                    s = (1 - a) * s + a * q * pr[k]
            used.add(k)
            out.append(dict(b, score=s))
        if style == "blend" and q >= 0.03:
            for k, a in enumerate(alpha):
                s = a * q * pr[k]
                if k not in used and s >= 0.001:
                    out.append(dict(top, score=s, category_id=k))
    return out


def apply(p, gs, z, dims, cfg):
    geom = combine(p, gs, z, cfg["alpha"], "geom")
    mixed = combine(p, gs, z, cfg["alpha"], "blend")
    linear = cfg["linear"]
    rows = [q for q in geom if q["category_id"] not in linear] + [
        q for q in mixed if q["category_id"] in linear
    ]
    return adjust(rows, dims, cfg["scale"], [4], False)
