# 任务一 · CUB-200 特征上的 SVM 十分类

## 运行方法

在含有 `data/` 和 `task1_svm/` 的项目根目录运行。实验使用 Python 3.10.21，所有计算在 CPU 上进行。已有相应环境时可省略安装命令。

```bash
python -m pip install -r task1_svm/requirements.txt
python -m unittest -v task1_svm.test_algorithms
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m task1_svm.main
```

限制 BLAS 线程可减少小矩阵运算的调度开销。默认将输出写入 `task1_svm/results/`。想保留本次结果时，可在实验命令末尾加上 `--output-dir task1_svm/results_reproduced`。数据放在其他位置时用 `--data-dir` 指定同时包含 `train/` 和 `val/` 的目录。

## 数据和类别

`data/train` 和 `data/val` 均有相同的 200 个类别，分别包含 10,597 和 1,191 个特征文件。核验了全部 `.pt` 文件，每个文件均为形状 `(384,)` 的 `torch.float32` Tensor。文件名配对、维度、类型和有限性检查均通过。图片仅用于检查同名文件是否齐全。样本读取、训练和预测都使用老师提供的特征。

完整 train 与 val 特征的观测值范围分别约为 `[-2.5030, 2.4426]` 和 `[-2.3900, 2.1266]`。十分类样本的观测值范围分别约为 `[-2.5030, 1.9953]` 和 `[-2.3636, 1.7587]`。数据读入后以 NumPy `float64` 进行计算。

将两个分区的共同类别按目录名排序，取前十个，依次映射到整数 0–9。十类共有 486 个训练样本和 57 个测试样本。完整映射及每类样本数见 `class_mapping.json` 和 `dataset_summary.json`。

## 实现与实验设计

| 模块 | 职责 |
| --- | --- |
| `data_loader.py` | 清点特征、检查缺失和空类、统一映射标签，读取并校验 Tensor |
| `preprocessing.py` | 校验维度和有限值，拟合训练均值与总体标准差，常数维的缩放因子取 1 |
| `kernels.py` | 用 NumPy 向量化计算线性和 RBF 核矩阵，将舍入导致的负平方距离截到 0 |
| `svm_ovo.py` | 训练成对二分类模型，提取并保存支持向量及参数，自行计算决策和投票 |
| `cross_validation.py` | 依类别打乱并均分索引，自行实现分层五折和网格搜索 |
| `metrics.py`、`visualization.py` | 计算准确率和混淆矩阵，用 Matplotlib 绘图 |
| `config.py`、`main.py` | 实验配置、训练和最终测试顺序、结果保存 |

每组 OvO 模型遍历 45 个类别对。每对的两个内部类别按升序分别编码为 `-1` 和 `+1`，用 `SVC(kernel="precomputed")` 求解对应核矩阵上的二分类对偶问题。推断时用保存的支持向量、含标签符号的对偶系数和截距自行计算决策值。每对向决策分数对应的类别投一票，零分约定投给 `+1`。最高票平局时比较累计带符号得分，得分也相同则取较小的标签。PyTorch 用于读取张量，Matplotlib 用于绘图。

用随机种子 42 在 train 内生成分层五折，留出折大小为 98、97、97、97、97。两种核各比较原特征与标准化特征，搜索 `C = 0.1, 1, 10, 100`。RBF 还搜索 `gamma_base` 的 0.1、1、10 倍。每折的预处理和 `gamma_base = 1 / (d × Var(X_train))` 都从该折训练部分计算，方差取当前预处理后矩阵全部元素的总体方差。方差为零时基准取 1。总共评估 32 组配置。按平均准确率选参，均值相同取折间总体标准差更小的一项，再相同则取网格中先出现的一项。

选出各核的最佳配置后，用完整 train 重新拟合预处理、重算 RBF 的 gamma 并训练两个模型，随后加载 val 特征进行一次最终评估。所有超参数选择依据均来自 train。

## 实验结果

| 模型 | 预处理 | 最佳 C | Gamma 倍率 | 五折 Accuracy（均值 ± 标准差） | 最终 val Accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear | 原特征 | 0.1 | — | 95.27% ± 2.02% | 98.25%（56/57） |
| Linear | 标准化 | 0.1 | — | 95.27% ± 2.31% | — |
| RBF | 原特征 | 10 | 0.1 | 96.51% ± 1.39% | 98.25%（56/57） |
| RBF | 标准化 | 10 | 0.1 | 96.51% ± 1.53% | — |

两个模型均选用原特征。RBF 在完整 train 上的 `gamma_base` 为 0.012135687814240173，最终 gamma 为 0.0012135687814240174。RBF 的五折均值比 Linear 高约 1.24 个百分点。两者在 val 上的预测完全相同，同一个 Rhinoceros Auklet 样本被预测为 Crested Auklet。Rhinoceros Auklet 的准确率为 80%（4/5），其余九类均为 100%。每类测试样本为 5 或 6 个，本次结果只支持对所选十类和给定拆分的比较。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `experiment_config.json` | 实验配置、随机种子、依赖版本 |
| `class_mapping.json` 和 `dataset_summary.json` | 类别映射、样本计数、特征形状、类型和范围 |
| `cv_results.csv` | 32 组配置、五折准确率与 gamma、均值和标准差 |
| `final_metrics.json` | 最佳参数、最终及逐类准确率、原始混淆矩阵 |
| `predictions.csv` | 每个测试文件的真实标签与两种模型的预测标签 |
| `Linear 混淆矩阵` 和 `RBF 混淆矩阵` | 行为真实类别，列为预测类别，单元格是样本数 |
| `Linear 参数` 和 `RBF 参数` | 可用 `numpy.load(..., allow_pickle=False)` 读取的模型参数 |
| `experiment.log` | 数据检查、交叉验证、重训与评估日志 |

模型文件的 `pair_labels` 按类别对索引排列，列顺序为负类、正类。`intercepts` 同序对应每对截距。各对的参数键以 `pair_00` 至 `pair_44` 开头，后缀分别为 `support_vectors`、`dual_coef` 和 `support_indices`。支持向量索引相对于该对类别的训练子集。若选择了标准化，模型文件还会写入完整训练集得到的 `mean` 和 `scale`。
