# Manhole Defect Detection

道路井盖七类目标检测。V7 在 YOLO11m 上使用两支 EfficientNet-B0 复核局部区域。主指标为七类等权 COCO mAP50，原始测试集 **74.88%**，复核标注 R1 **75.41%**。详见[评估报告](reports/evaluation.md)、[模型结构](docs/model.md)和[历史实验](docs/experiments.md)。

## 1. 准备目录

从私有云盘下载完整的 `manhole-cloud-v7`，与仓库平级。下文在仓库根目录执行。数据目录换位置时设置环境变量 `MANHOLE_ASSETS`，也可以在子命令前指定 `--assets /path/to/manhole-cloud-v7`。

```text
工作目录/
├── manhole-defect-detection/        Git 仓库
│   ├── manhole.py
│   ├── configs/
│   └── src/manhole_detection/
└── manhole-cloud-v7/                私有归档
    ├── SHA256SUMS
    ├── data/
    │   ├── train/                   23,558 张，检测器训练
    │   ├── val/                      2,433 张，验证选型
    │   ├── test/                     2,442 张，锁定测试集
    │   ├── supplements/              V4 和 V7 补图，仅训练使用
    │   └── lineage/                  分组记录和历史修订
    └── models/
        ├── v7/                       当前检测器、两个分类器和 locked.json
        ├── v4/                       V7 微调起点
        ├── pretrained/               公开预训练权重
        └── history/                  V1 和 V2 检测器
```

**严禁将 data/test 加入训练、增强、调参或选模。** 文件名中的 train 和 val 可能是历史来源标记，按目录和清单判定实际分区。原始版和 R1 共用 test/images。两版的 COCO 标注分别为 instances.json 与 instances_r1.json，YOLO 标签分别为 labels 与 labels_r1。请勿递归扫描整个私有归档作为数据集。

## 2. 环境

实测 AutoDL 环境为 Ubuntu 22.04.3、Python 3.12.3、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、Ultralytics 8.4.234，使用 RTX 4090 24 GB。未能确认控制台原始镜像名称。选用提供相同 PyTorch、CUDA 和 Python 版本的 Linux 镜像即可。建议使用支持符号链接的本地磁盘。

全新 Linux GPU 环境，需 NVIDIA 驱动支持 CUDA 12.1。若 OpenCV 报缺失 libGL.so.1，在 Ubuntu 安装 libgl1。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

若 AutoDL 基础镜像已安装上述 CUDA 版 torch 和 torchvision，改用以下命令复用系统包。

```bash
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements-server.txt
python -m pip check
```

CPU 或 Mac 可在 Python 3.12 虚拟环境执行 `python -m pip install -r requirements-cpu.txt` 并在训练、评估或推理命令末尾加 `--device cpu`。已验证 Mac CPU 推理和小规模检测器训练。完整复现使用 GPU。

```bash
python manhole.py verify --full
python -m unittest discover -s tests -v
```

首次恢复建议做全量 SHA-256 核验。日常使用 `verify` 可检查分区、标注、类别顺序和模型哈希。所有运行命令要求新的输出路径，避免覆盖旧结果。模型文件包含序列化对象，仅加载可信权重。

## 3. 直接测试已锁定的 V7

不需要重新训练。测试命令对全部测试图片只推理一次，分别输出原始和 R1 得分。

```bash
python manhole.py evaluate --split val --out runs/v7-val
python manhole.py evaluate --split test --out runs/v7-test
```

查看 `runs/v7-test/test.json`、`test-r1.json` 和 `predictions.json`。分数为 0 到 1 之间的数。仅对自有图片预测时，将下面的路径替换为图片或目录。

```bash
python manhole.py predict --source /path/to/images --out runs/predict
```

预测阈值默认 0.21，可加 `--conf 0.25`。输出 detections.json 使用原图像素的左上角 x、y、宽、高。评估时保留完整排序，不用业务阈值过滤。

## 4. 从 V4 重训选中的 V7 方案

```bash
python -u manhole.py train --cache runs/crops --out runs/retrain
python manhole.py evaluate --model runs/retrain/model --split val --out runs/retrain-val
```

自动从训练和验证原图生成局部缓存。4 轮只更新 diverse 分支的后段和分类头，固定原 YOLO11m 和 control 分支。按验证集目标分类宏平均召回率选轮次，写出包含全部权重和配置的 runs/retrain/model。使用上述完整验证命令比较七类 AP50。确认选型后再做测试。

```bash
python manhole.py evaluate --model runs/retrain/model --split test --out runs/retrain-test
```

添加 `--paired` 可进行不加 V7 网图、按同类同数量匹配的对照训练。缓存使用标注清单摘要区分版本。如果手动替换同名图像，请换一个空缓存目录。避免多进程同时写同一缓存。显存不足可降低 `--batch`。

## 5. 独立训练 YOLO11m

```bash
python manhole.py train-detector --smoke --batch 4 --out runs/smoke
python manhole.py train-detector --epochs 21 --batch 16 --out runs/yolo
python manhole.py evaluate --model runs/yolo/detector/weights/best.pt --split val --out runs/yolo-val
```

默认从 models/pretrained/yolo11m.pt 出发。可以用 `--model` 指定已有 YOLO 权重或 `configs/yolo11m-manhole.yaml` 结构文件随机初始化。冒烟测试仅用 64 张训练图和 64 张验证图，执行 1 轮。常规训练按 sampling.txt 读取 V2 训练分布。检测器独立评估使用单尺度，不含 V7 分类复核。需要测试时把验证命令中的 val 改成 test 并指定新输出目录。

## 6. 代码与数据边界

`manhole.py` 是当前入口。旧的 `scripts/` 和 `run_gpu.sh` 面向历史 GPU bundle，保留用于追溯。它们的目录约定和自动评估流程不适用于本版归档。Git 只收录代码、结构配置、依赖和汇总报告。模型、数据、图片、临时文件、缓存以及逐图输出留在私有目录。
