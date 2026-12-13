"""Command line for the V7 model and portable data release."""

import argparse
import os
from pathlib import Path

from .assets import verify_assets


def positive(x):
    if int(x) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(x)


def main():
    os.environ.update(
        YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled"
    )
    p = argparse.ArgumentParser()
    p.add_argument(
        "--assets",
        type=Path,
        default=Path(
            os.getenv(
                "MANHOLE_ASSETS",
                Path(__file__).resolve().parents[3] / "manhole-cloud-v7",
            )
        ),
    )
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("verify").add_argument("--full", action="store_true")
    for name in ["train", "train-detector", "evaluate", "predict"]:
        q = commands.add_parser(name)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument(
            "--batch",
            type=positive,
            default={"train": 128, "train-detector": 16}.get(name, 8),
        )
        q.add_argument("--device", choices=["0", "cpu", "mps"], default="0")
        if name.startswith("train"):
            q.add_argument(
                "--epochs", type=positive, default=4 if name == "train" else 21
            )
            q.add_argument("--workers", type=int, default=6)
        if name == "train-detector":
            q.add_argument(
                "--smoke",
                action="store_true",
                help="Run one epoch on 64 training and validation images each.",
            )
        if name != "train":
            q.add_argument("--imgsz", type=positive, default=960)
            q.add_argument("--model", type=Path)
        if name == "train":
            q.add_argument("--cache", type=Path)
            q.add_argument(
                "--paired",
                action="store_true",
                help="Matched control with original training images only",
            )
        if name == "evaluate":
            q.add_argument("--split", required=True, choices=["val", "test"])
        if name == "predict":
            q.add_argument("--source", type=Path, required=True)
            q.add_argument("--conf", type=float)
    a = p.parse_args()
    a.assets = a.assets.expanduser().resolve()
    if a.command == "verify":
        verify_assets(a.assets, a.full)
        return
    if a.out.exists():
        p.error("Choose a new output path to avoid overwriting previous results.")
    if getattr(a, "workers", 0) < 0:
        p.error("workers must be non-negative")
    if a.command in ("evaluate", "predict"):
        from .evaluate import run

        run(a)
    else:
        from .training import train, train_detector

        (train if a.command == "train" else train_detector)(a)
