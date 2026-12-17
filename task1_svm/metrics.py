import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("真实与预测标签应为相同长度的非空一维数组")
    return float(np.count_nonzero(y_true == y_pred) / y_true.size)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    overall = accuracy(y_true, y_pred)
    count = len(class_names)
    for labels in (y_true, y_pred):
        if labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels >= count)):
            raise ValueError("标签超出类别映射范围")

    matrix = np.zeros((count, count), dtype=np.int64)
    # 每个样本给 (真实标签, 预测标签) 对应的格子加一。
    np.add.at(matrix, (y_true, y_pred), 1)
    per_class = {}
    for index, name in enumerate(class_names):
        total = int(matrix[index].sum())
        correct = int(matrix[index, index])
        per_class[name] = {
            "label": index,
            "sample_count": total,
            "correct_count": correct,
            "accuracy": correct / total if total else None,
        }
    return {
        "accuracy": overall,
        "sample_count": y_true.size,
        "correct_count": int(matrix.trace()),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }
