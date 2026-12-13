# ruff: noqa: E402
"""Regression tests using synthetic boxes only. No downloaded images or weights required."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from manhole_detection.assets import NAMES, check_file, digest, split
from manhole_detection.cli import main
from manhole_detection.fusion import fuse
from manhole_detection.metrics import compute
from manhole_detection.model import build, context, groups
from manhole_detection.training import batches


class Release(unittest.TestCase):
    def test_public_checkout_missing_assets(self):
        with tempfile.TemporaryDirectory() as d:
            for args, hint in [
                (["verify"], "--assets"),
                (
                    ["predict", "--source", "example.jpg", "--out", d + "/out"],
                    "--model",
                ),
            ]:
                with (
                    self.subTest(args=args),
                    patch.object(sys, "argv", ["manhole.py", "--assets", d, *args]),
                    contextlib.redirect_stderr(io.StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(hint, err.getvalue())
                    self.assertFalse((Path(d) / "out").exists())

    def test_test_labels_share_images(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test").mkdir()
            item = dict(
                images=[dict(file_name="frame.jpg", id=4)],
                categories=[dict(id=i, name=s) for i, s in enumerate(NAMES)],
            )
            for name in ["instances.json", "instances_r1.json"]:
                (root / "test" / name).write_text(json.dumps(item))
            self.assertEqual(split(root, "test")[0], split(root, "test-r1")[0])
            self.assertNotEqual(split(root, "test")[1], split(root, "test-r1")[1])
            with self.assertRaises(ValueError):
                split(root, "../test")

    def test_paired_same_order(self):
        base = [("img", i % 7) for i in range(35)]
        extra = [2, 0, 2, 1, 5]
        y = [k for f, k in base] + extra
        paired = list(batches(base, extra, 4, 735, True))
        web = list(batches(base, extra, 4, 735, False))
        for a, b in zip(paired, web):
            self.assertEqual([y[i] for i in a], [y[i] for i in b])
            self.assertLess(max(a), len(base))
            self.assertEqual(len(b), len(base) + 5 * len(extra))

    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "key"
            p.write_bytes(b"abc")
            sha = digest(p)
            check_file(p, sha)
            p.write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                check_file(p, sha)

    def test_fusion_and_crops(self):
        b = dict(bbox=[0, 1, 10, 12], category_id=2, score=0.8)
        r = fuse([[b, b], [b]])
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r[0]["score"], 0.8)
        self.assertEqual(len(groups([b, dict(b, category_id=1)])), 1)
        self.assertEqual(
            context(np.zeros((18, 18, 3), np.uint8), b["bbox"]).shape, (256, 256, 3)
        )
        self.assertEqual(build().classifier[-1].out_features, 7)

    def test_perfect_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "annotations.json"
            c = dict(images=[], annotations=[], categories=[])
            predictions = []
            for k in range(7):
                c["categories"].append(dict(id=k, name=NAMES[k]))
                c["images"].append(
                    dict(id=k + 1, file_name=str(k) + ".jpg", width=80, height=80)
                )
                r = dict(category_id=k, image_id=k + 1, bbox=[1, 2, 40, 40])
                c["annotations"].append(dict(r, id=k + 1, area=1600, iscrowd=0))
                predictions.append(dict(r, score=0.9))
            p.write_text(json.dumps(c))
            self.assertAlmostEqual(compute(p, c, predictions)["map50"], 1)
            self.assertAlmostEqual(compute(p, c, [])["map50"], 0)


if __name__ == "__main__":
    unittest.main()
