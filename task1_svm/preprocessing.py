from dataclasses import dataclass

import numpy as np


def feature_matrix(X: np.ndarray, expected_dimension: int | None = None) -> np.ndarray:
    array = np.asarray(X)
    if array.ndim != 2 or not all(array.shape):
        raise ValueError(f"特征矩阵应为非空二维数组，实际形状为 {array.shape}")
    if expected_dimension is not None and array.shape[1] != expected_dimension:
        raise ValueError(f"期望 {expected_dimension} 个特征，实际为 {array.shape[1]}")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"特征必须是实数，实际类型为 {array.dtype}")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("特征矩阵包含 NaN 或 Inf")
    return array


@dataclass(frozen=True)
class FeaturePreprocessor:
    n_features: int
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    @classmethod
    def fit(cls, X: np.ndarray, mode: str) -> "FeaturePreprocessor":
        X = feature_matrix(X)
        if mode == "none":
            return cls(X.shape[1])
        if mode != "standardize":
            raise ValueError(f"未知预处理方案 {mode}")

        # 均值与总体标准差仅从本次调用的训练样本计算。
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("标准化统计量出现非有限值")
        scale = np.where((std == 0) | (X.max(axis=0) == X.min(axis=0)), 1.0, std)
        return cls(X.shape[1], mean, scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = feature_matrix(X, self.n_features)
        if self.mean is None:
            return X
        return feature_matrix((X - self.mean) / self.scale, self.n_features)
