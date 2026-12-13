# Manhole Defect Detection

[中文](README.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

V7 detects seven conditions of manhole covers and the surrounding pavement. YOLO11m proposes boxes at three scales with horizontal flips. Two EfficientNet-B0 classifiers examine the cover and nearby road surface to refine class scores.

The repository includes source code, architecture, tests and aggregate results. Supply your own authorized weights for inference. Reproducing the reported training and evaluation runs requires the private dataset and model archive.

## Run the tests without private files

From the checkout root with Python 3.12 on Linux or macOS, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python manhole.py --help
python -m unittest discover -s tests -v
```

For Linux with a suitable NVIDIA driver, use `requirements-gpu.txt` in a fresh environment and pass `--device 0`. The tested GPU configuration used Python 3.12.3, PyTorch 2.3.0 with CUDA 12.1, torchvision 0.18.0 and Ultralytics 8.4.234.

## Predict on your own images

Pass a trusted V7 directory containing `locked.json`, `manhole-v3.pt`, `control.pt` and `diverse_web.pt`. You can also pass a standalone YOLO checkpoint with the [same seven Chinese class names and IDs](docs/experiments.md). That option runs the detector alone. Choose a new output directory for each run.

```bash
python manhole.py predict --model /path/to/models/v7 --source /path/to/photo.jpg --device cpu --out runs/photo
python manhole.py predict --model /path/to/best.pt --source /path/to/images --device cpu --out runs/batch
```

Each entry in `detections.json` contains the image name and detections. Boxes use the top-left x and y coordinates followed by width and height in original pixels.

## Reproduce the experiments

Set `MANHOLE_ASSETS` to the extracted private archive root containing `data/`, `models/` and `SHA256SUMS`. The default is a directory named `manhole-cloud-v7` next to the checkout. Use validation for model selection. Keep the test partition out of training and tuning.

```bash
python manhole.py verify --full
python manhole.py train --cache runs/crops --out runs/retrain
python manhole.py evaluate --model runs/retrain/model --split val --out runs/retrain-val
python manhole.py evaluate --split test --out runs/v7-test
```

The final command evaluates the archived V7 model. It scores one set of predictions against the original and reviewed R1 annotations on the same 2,442 images. The respective seven-class COCO mAP50 scores were **74.88%** and **75.41%**. See the [evaluation report](reports/evaluation.md) and [architecture notes](docs/model.md) in Chinese.

![Class AP50 for V4 and V7 using the same reviewed test annotations](reports/ap50.svg)

## License

The project code is distributed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`), without warranty. Preserve applicable notices and comply with corresponding source requirements, including section 13 when offering a modified version to remote users over a network. See [third-party notices](THIRD_PARTY_NOTICES.md) and [Ultralytics licensing](https://www.ultralytics.com/license) before distributing models or incorporating this project into another application.
