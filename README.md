# PatternRecognition

本项目使用 CUB-200 鸟类数据，分别研究基于特征的十分类和从 RGB 图片训练的 200 类分类。两个任务的类别数、输入和评估样本不同，准确率不能直接比较。

| 任务 | 输入 | 实现与运行说明 |
| --- | --- | --- |
| 任务一 | 384 维特征 | [一对一 SVM 与分层五折交叉验证](task1_svm/README.md) |
| 任务二 | RGB 图片 | [从头训练的 CustomResNet18](task2/README.md) |

## 准备数据

请将有权使用的课程数据放在项目根目录的 `data/train/<类别>/` 和 `data/val/<类别>/` 中，两个分区使用相同的 200 个类别目录名。任务一需要与图片同名的 `.pt` 文件。任务二只使用图片，按类别从 `train` 中划出内部验证集，保留 `val` 用于最终测试。仓库不含课程数据、模型权重和本地虚拟环境。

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
