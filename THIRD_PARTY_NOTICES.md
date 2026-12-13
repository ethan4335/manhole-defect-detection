# Third-party notices

The project code is licensed under [GNU AGPL version 3 only](LICENSE). Third-party materials retain their own copyrights and license terms. This inventory covers the model configuration and the main dependencies in [the GPU environment](requirements-gpu.txt) and [server requirements](requirements-server.txt). Check the licenses shipped with the exact packages you redistribute, including their bundled libraries.

## YOLO11 and the model configuration

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) provides the detector, training loop and prediction API. [The seven-class YAML](configs/yolo11m-manhole.yaml) follows `ultralytics/cfg/models/11/yolo11.yaml` in Ultralytics 8.4.234. On 2026-12-13 the project exported the checkpoint architecture with seven classes, retained the medium scale and serialized the layers for this application. The file retains the upstream license notice.

| Package | Version in the tested GPU environment | License in the installed distribution |
| --- | --- | --- |
| [ultralytics](https://github.com/ultralytics/ultralytics) | 8.4.234 | GNU AGPL v3 |
| [ultralytics-thop](https://github.com/ultralytics/thop) | 2.2.5 | GNU AGPL v3 |
| [ultralytics-platform](https://github.com/ultralytics/sdk) | 0.2.5 | AGPL-3.0-only |

See [Ultralytics licensing](https://www.ultralytics.com/license) for its terms and guidance on trained models, source availability and enterprise licensing. No enterprise license is granted by this repository.

## Other packages

The project installs these packages separately. The entries below identify the licenses or notices for the tested versions. Other versions and optional components may differ.

| Package | Role | License or notice |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) 2.3.0 and [torchvision](https://github.com/pytorch/vision) 0.18.0 | Training, inference and EfficientNet-B0 | BSD-style licenses and bundled notices |
| [pycocotools](https://github.com/ppwwyyxx/cocoapi) 2.0.11 | COCO bounding-box metrics | FreeBSD per package metadata |
| [NumPy](https://numpy.org/) 1.26.4 | Arrays and metrics | BSD-3-Clause and bundled notices |
| [opencv-python](https://github.com/opencv/opencv-python) 4.11.0.86 | Decoding, cropping and resizing | See the wheel's LICENSE.txt and LICENSE-3RD-PARTY.txt |
| [Pillow](https://python-pillow.org/) 10.3.0 | Image processing | HPND |
| [Matplotlib](https://matplotlib.org/) 3.9.0 | Plotting | Matplotlib license |
| [Polars](https://github.com/pola-rs/polars) 2.2.0 | Tabular data | See the distribution's LICENSE |
| [PyYAML](https://github.com/yaml/pyyaml) 6.0.1 | YAML configuration | MIT |

## Data and weights

No photographs, sample-level annotations or trained weights are distributed in this repository. The software license does not grant rights to third-party datasets or to files obtained elsewhere. Confirm the provenance, privacy permissions and applicable terms before sharing any such files.

The historical V2 training records credit [wulucas, manholecover](https://www.kaggle.com/datasets/wulucas/manholecover) and [shengteng, manhole-4.1 v6](https://universe.roboflow.com/shengteng/manhole-4.1-8l9kp/dataset/6), the latter accessed through [liup93's mirror](https://huggingface.co/datasets/liup93/manhole). Project records identify the latter dataset as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its selected labels were remapped to the project classes and boxes clipped to image boundaries. These credits describe the training history and do not establish redistribution rights for the complete private collection.
