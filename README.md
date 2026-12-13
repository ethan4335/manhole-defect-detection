# Manhole Defect Detection

Seven-class manhole cover detection and defect recognition in road imagery.

项目使用 YOLO11 和 COCO 指标评估道路井盖及井周病害。仅发布代码与汇总说明，训练图片、标注、样本清单、模型权重、运行日志和环境均需单独准备。

## 环境

建议使用 Linux、Python 3.12 和支持 CUDA 的 PyTorch、torchvision。

```bash
python -m pip install -r requirements-server.txt
python -c 'import torch; print(torch.cuda.is_available())'
```

## 训练与评估

准备好私有数据目录 `data/full_v1/` 后，基线训练可使用以下命令。

```bash
MODEL=yolo11m BATCH=16 IMGSZ=960 EPOCHS=50 bash run_gpu.sh
```

- `scripts/train_manhole_11m.py` 使用本地 `weights/yolo11m.pt` 跑 3 轮分组基线并输出验证结果。
- `scripts/scan_v2.py` 需要两个已有试训模型，生成候选漏标，需另行复核。
- `scripts/prepare_v2.py` 需要私有增量包 `outputs/upgrade_v2/patch_v2.zip`，新建 `data/full_v2`。
- `scripts/audit_v2.py` 检查分组、框坐标和外部样本近重复。
- `scripts/train_v2.py` 需要原版 11m 基线输出、预训练权重和新版数据，完成短训对照、微调与选模后进行一次独立测试。

[数据划分与实验记录](docs/experiments.md)
