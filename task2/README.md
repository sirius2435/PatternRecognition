# Task 2

本目录用于模式识别课程大作业的 CUB-200 鸟类图像分类任务。

## 模型

`CustomResNet18` 直接接收 RGB 张量，默认尺寸为 `3 × 224 × 224`，训练参数 `--image-size` 可指定其他正方形输入尺寸（例如 256）。Stem 为 `3 × 3` 卷积（64 通道，stride 1）、BatchNorm 和 ReLU，省略初始 MaxPool。四个阶段各有两个 BasicBlock。每个块用两层 `3 × 3` 卷积，必要时用 `1 × 1` 卷积和 BatchNorm 投影残差支路。

| 阶段 | 输出通道 | 首块 stride | 输出尺寸 |
| --- | ---: | ---: | --- |
| Stage 1 | 64 | 1 | `224 × 224` |
| Stage 2 | 128 | 2 | `112 × 112` |
| Stage 3 | 256 | 2 | `56 × 56` |
| Stage 4 | 512 | 2 | `28 × 28` |

分类头依次为自适应全局平均池化、Flatten、Dropout（`p=0.2`）和 `Linear(512, 200)`，输出 200 维 logits。卷积使用 Kaiming 随机初始化，BatchNorm 的权重和偏置分别初始化为 1 和 0，线性层使用 Xavier 随机权重和零偏置。训练入口从头初始化全部模型参数，推理入口读取本项目训练产生的 checkpoint。

## 环境与数据

在同时含有 `task2/` 和 `data/` 的项目根目录执行以下命令。使用 Python 3.10 或更高版本，以及与现有 PyTorch 和 CUDA 匹配的 torchvision 版本。已有依赖时可直接执行 CPU 模型检查。

```bash
python -m pip install -r task2/requirements.txt
OMP_NUM_THREADS=2 python -m task2.smoke_test
```

```text
data/
├── train/<类别目录>/<图片>
└── val/<类别目录>/<图片>
```

`train/` 与 `val/` 必须包含名称完全一致的 200 个类别目录。`BirdDataset` 将 `.jpg`、`.jpeg`、`.png` 转为 RGB，并按训练目录名排序生成从 0 开始的类别编号。`.pt` 特征文件会被跳过。`--data-root` 可指定其他同时包含这两个分区的目录。

程序在 `data/train` 内按类别分层，默认使用 `--split-seed 42` 留出约 10% 样本作内部验证。正式测试在训练及选参完成后单独使用 `data/val`。

## 数据增强与预览

`--augmentation crop_only` 使用 `RandomResizedCrop`（面积比例 0.80–1.00、宽高比 0.90–1.10）、水平翻转（`p=0.5`）、颜色扰动（亮度、对比度和饱和度各 0.15）、张量转换和归一化。

`--augmentation crop_v2` 只将 `crop_only` 的随机裁剪候选面积下限从 0.80 调到 0.70，宽高比仍为 0.90–1.10。若连续 10 次都无法在原图内放下候选框，torchvision 会回退到中心裁剪，实际保留面积可能低于候选下限。

默认的 `--augmentation improved` 使用与 `crop_only` 相同的裁剪与翻转，将颜色扰动改为以 0.8 的概率执行并加入 0.02 的色调扰动。随后执行 ±10° 旋转、张量转换和归一化，最后执行 `RandomErasing`（`p=0.1`，面积比例 0.02–0.08，宽高比 0.3–3.3，填充值为归一化空间中的 0）。

内部验证、最终测试和单图推理均依据 checkpoint 中的输入尺寸使用确定性预处理。224 输入使用 `Resize(256) → CenterCrop(224)`；256 输入使用 `Resize(288) → CenterCrop(256)`。所有流程共享 RGB 均值和标准差 `(0.5, 0.5, 0.5)`。下列预览命令随机选取 4 张训练图片，每列展示同一张原图与增强结果。

```bash
python -m task2.dataset --data-root data --output task2/results/augmentation_preview.png
```

Experiment A 使用 `--augmentation baseline`。训练流程依次为 `Resize(256)`、`RandomCrop(224)`、水平翻转、亮度／对比度／饱和度各 `0.15` 的 `ColorJitter`、张量转换和归一化。原有增强流程可通过 `--augmentation improved` 选择。训练入口只访问 `data/train`，最终评估入口负责核对 `data/val` 与 checkpoint 的类别映射。

## 训练、测试与推理

正式训练时可使用以下命令。`config.py` 的训练默认值通过命令行覆盖，可用 `--help` 查看所有选项。默认设定为 80 个 epoch、batch size 16、4 个 worker、seed 42、AdamW（学习率 `3e-4`、weight decay `1e-4`）、CosineAnnealingLR 和带 `0.1` 标签平滑的交叉熵。`--amp` 在 CUDA 上启用混合精度，CPU 运行时使用 `--device cpu` 并省略 `--amp`。

```bash
python -m task2.train --data-root data --device cuda --amp
```

训练按内部验证 Top-1 Accuracy 保存最佳模型，准确率相同时保留较早的 epoch。使用 `--checkpoint-dir` 和 `--log-dir` 可为不同实验指定独立输出目录。

Experiment A 使用以下参数。`--experiment-dir` 将配置、类别映射、模型、逐轮指标和曲线保存到同一个实验目录。

```bash
python -m task2.train --data-root data --experiment-dir task2/experiments/baseline_seed42 \
  --augmentation baseline --seed 42 --val-fraction 0.1 --epochs 80 --batch-size 16 \
  --num-workers 4 --lr 3e-4 --weight-decay 1e-4 --label-smoothing 0.1 --device cuda:0 --amp
```

256 输入的 Baseline 实验示例（推理和评估会自动读取 checkpoint 中的输入尺寸）：

```bash
python -m task2.train --data-root data --experiment-dir task2/experiments/baseline_256_seed42 \
  --augmentation baseline --image-size 256 --seed 42 --val-fraction 0.1 --epochs 160 --batch-size 16 \
  --num-workers 4 --lr 3e-4 --weight-decay 1e-4 --label-smoothing 0.1 --device cuda:0 --amp
```

意外中断后，在原命令末尾加 `--resume`，保持原有参数，从 `checkpoints/last_checkpoint.pth` 中最后提交的 epoch 继续。每轮开始时根据种子和轮次重新设定随机状态。`logs/metrics.csv` 记录每轮损失、准确率、学习率、耗时和显存峰值。完整训练结束后，`results/` 中生成 `loss_curve.png` 和 `accuracy_curve.png`。

```bash
python -m task2.evaluate --data-root data --checkpoint task2/checkpoints/best_model.pth
python -m task2.predict /path/to/bird.jpg --checkpoint task2/checkpoints/best_model.pth
```

最终评估输出 `正确样本数 / 测试样本总数`。单图推理输出类别目录名、从 0 开始的类别编号和 Softmax 置信度。

## Crop V2 单模型对照

从项目根目录执行。第一条命令仅预览增强效果。第二条命令从头训练，沿用 `crop_ablation_rrc_256_seed42` 的分层划分、全局平均池化和训练参数。内部验证仍使用 `Resize(288) → CenterCrop(256)`。对比时使用同一划分上的最佳内部验证 Top-1 准确率。

```bash
python -m task2.dataset --data-root data --augmentation crop_v2 \
  --image-size 256 --seed 42 --output task2/results/crop_v2_preview.png

python -u -m task2.train --data-root data \
  --experiment-dir task2/experiments/crop_v2_256_seed42 \
  --augmentation crop_v2 --image-size 256 --seed 42 --split-seed 42 \
  --no-cbam --no-gem --no-hard-class-sampling \
  --val-fraction 0.1 --epochs 160 --batch-size 16 --num-workers 4 \
  --lr 3e-4 --weight-decay 1e-4 --label-smoothing 0.1 --device cuda:0 --amp
```

## CBAM 单模型对照

`--cbam` 在 Stage 3 和 Stage 4 各两个 BasicBlock 的第二次 BatchNorm 后、残差相加前启用注意力。通道注意力对空间均值和最大值使用共享的两层 1×1 卷积（通道缩减比 16），将两路结果相加后用 Sigmoid 加权。空间注意力沿通道取均值和最大值，将两张图拼接后用 7×7 卷积和 Sigmoid 生成位置权重。投影支路保持独立。

以下命令对应 `crop_ablation_rrc_256_seed42` 的单因素对照，使用全局平均池化，固定划分和训练随机种子。从项目根目录运行。

```bash
python -u -m task2.train --data-root data \
  --experiment-dir task2/experiments/cbam_crop_only_256_seed42 \
  --cbam --augmentation crop_only --image-size 256 --seed 42 --split-seed 42 \
  --val-fraction 0.1 --epochs 160 --batch-size 16 --num-workers 4 \
  --lr 3e-4 --weight-decay 1e-4 --label-smoothing 0.1 --device cuda:0 --amp
```

断点续训时保留 `--cbam` 并追加 `--resume`。测试和单图预测自动读取 checkpoint 的 `model_config`。旧 checkpoint 未指定 `cbam` 时默认关闭。训练结束后可单独评估最佳模型。

```bash
python -m task2.evaluate --data-root data --device cuda:0 \
  --checkpoint task2/experiments/cbam_crop_only_256_seed42/checkpoints/best_model.pth \
  --results-dir task2/experiments/cbam_crop_only_256_seed42/results/test
```

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `checkpoints/best_model.pth` | 最佳模型权重、优化器与调度器状态、epoch、内部验证准确率、类别映射及配置 |
| `checkpoints/class_to_idx.json` | 供人工查看和复用的类别映射，测试与推理直接使用 checkpoint 内的同一映射 |
| `logs/train_config.json` | 本次运行参数与实际设备 |
| `logs/training.csv` | 每轮训练和内部验证损失、准确率，以及该轮使用的学习率 |
| `results/per_class_accuracy.csv` | 各类别的正确数、总数和准确率 |
| `results/predictions.csv` | 每张最终测试图片的相对路径、真实类别、预测类别和置信度 |
| `results/confusion_matrix.png` | 最终测试混淆矩阵，行是真实类别，列是预测类别，编号可在逐类 CSV 中查阅 |
| `results/augmentation_preview.png` | 四组训练图片的原图与增强对照 |
