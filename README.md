# PatternRecognition

本项目使用 CUB-200 鸟类数据，分别研究基于特征的十分类和从 RGB 图片训练的 200 类分类。两个任务的类别数、输入和评估样本不同，准确率不能直接比较。

| 任务 | 输入 | 实现与运行说明 |
| --- | --- | --- |
| 任务一 | 384 维特征 | [一对一 SVM 与分层五折交叉验证](task1_svm/README.md) |
| 任务二 | RGB 图片 | [从头训练的 CustomResNet18](task2/README.md) |

## 下载与复现

[下载课程材料、数据集、实验结果和模型权重](https://github.com/sirius2435/PatternRecognition/releases/tag/course-2026-12-17)。建议在新的项目副本中解压，避免覆盖已有结果。

| 附件 | 内容 |
| --- | --- |
| `assignment.pdf` | 课程作业说明 |
| `cub-train.tar`、`cub-val.tar` | 按课程目录划分的 11,788 张鸟类图片和配套特征 |
| `experiment-results.tar.gz` | 实验配置、日志、逐图预测、图表、SVM 模型和依赖版本 |
| `weights-*.tar` | 14 组训练各自的最佳和末轮权重，可按需下载 |
| `source-snapshots.tar.gz` | 开发过程中的源码快照 |
| `SHA256SUMS.txt` | 19 个内容附件的文件校验值 |

下载全部附件后，在下载目录执行 `sha256sum -c SHA256SUMS.txt`。以下示例在仓库根目录复现 Crop V2 单模型评估，需要先安装任务二依赖并下载对应的三个压缩包。

```bash
tar -xf cub-train.tar
tar -xf cub-val.tar
tar -xf weights-crop_v2_256_seed42.tar
python -m task2.evaluate --data-root data --device cuda:0 \
  --checkpoint task2/experiments/crop_v2_256_seed42/checkpoints/best_model.pth \
  --results-dir task2/results/crop_v2_test
```

## 准备数据

请将有权使用的课程数据放在项目根目录的 `data/train/<类别>/` 和 `data/val/<类别>/` 中，两个分区使用相同的 200 个类别目录名。任务一需要与图片同名的 `.pt` 文件。任务二只使用图片，按类别从 `train` 中划出内部验证集，保留 `val` 用于最终测试。数据、模型权重和实验记录可在下方发布页下载。本地虚拟环境不随项目分发。

## 快速检查

建议为两个任务分别创建 Python 虚拟环境。从项目根目录执行相应的命令。以下检查无需下载数据集或模型权重。

```bash
# 任务一
python -m pip install -r task1_svm/requirements.txt
python -m unittest task1_svm.test_algorithms

# 任务二
python -m pip install -r task2/requirements.txt
python -m unittest task2.test_resume
OMP_NUM_THREADS=2 python -m task2.smoke_test
```

## 实验指标

[单模型训练汇总](reports/task2_runs.csv) 包含 14 组实验。验证准确率取最佳轮，训练准确率和损失取末轮。测试列只填写有逐图预测记录的单模型结果，空白表示没有独立测试记录。困难类别采样实验另外留出了 400 张图片，内部验证集与其他实验不同。

[三模型测试时增强汇总](reports/task2_tta.json) 记录了不同视图组合下的结果。集成模型使用三个训练种子，视图方案依据内部验证表现选择。多轮实验曾重复查看课程测试集，测试指标用于探索性比较。
