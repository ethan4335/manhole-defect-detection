# 数据划分与实验记录

| ID | 类别 |
|---|---|
| 0 | 井盖破损 |
| 1 | 井盖沉陷 |
| 2 | 井盖凸起 |
| 3 | 井盖缺失 |
| 4 | 井盖移位 |
| 5 | 井周破损 |
| 6 | 井盖正常 |

full_v1 使用 23,155 张训练图，2,433 张验证图和 2,442 张测试图。已按已知来源、增强血缘和相似性分组。主指标为七类等权 COCO mAP50。只在验证集选模，模型冻结后才使用测试集。

full_v2 保留原验证与测试分组。训练集补充 66 张破损图，为 118 张原图追加 119 个框，隔离 1 张存在歧义的图片，新增 338 张训练拼图。共 23,558 张、27,971 个框。拼图和重复采样不代表独立井盖数量增加。图片复核未经过现场高差测量，仍可能存在类别偏差。

外部训练素材来自 [wulucas / manholecover](https://www.kaggle.com/datasets/wulucas/manholecover) 和 [shengteng / manhole-4.1 v6](https://universe.roboflow.com/shengteng/manhole-4.1-8l9kp/dataset/6) 的 [liup93 镜像](https://huggingface.co/datasets/liup93/manhole)。后者标注为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，按项目类别重新映射。仓库不分发图片和样本级标注。

| 实验 | 验证 mAP50 | 验证 mAP50:95 |
|---|---:|---:|
| YOLO11n 试训，640 | 46.69% | 27.81% |
| YOLO11m 原版，960，3 轮 | 45.75% | 25.32% |

两次试训的初始化和取样不同，不能直接归因于模型大小。
