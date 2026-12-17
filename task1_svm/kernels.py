import numpy as np

from .preprocessing import feature_matrix


def kernel_matrix(
    X: np.ndarray, Z: np.ndarray, kernel: str, gamma: float | None = None
) -> np.ndarray:
    """返回形状为 (len(X), len(Z)) 的核矩阵。"""
    X = feature_matrix(X)
    Z = feature_matrix(Z, X.shape[1])
    if kernel == "linear":
        # 线性核：行向量两两内积。
        matrix = X @ Z.T
    elif kernel == "rbf":
        if gamma is None or not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("RBF gamma 必须是正有限数")
        # 利用 ||x-z||² = ||x||² + ||z||² - 2 xᵀz 向量化计算。
        # 先检查溢出，再将舍入误差产生的负距离截到零。
        norms_x = np.einsum("ij,ij->i", X, X)
        norms_z = np.einsum("ij,ij->i", Z, Z)
        distances = norms_x[:, None] + norms_z[None, :] - 2.0 * (X @ Z.T)
        if not np.isfinite(distances).all():
            raise ValueError("RBF 平方距离出现非有限值")
        np.maximum(distances, 0.0, out=distances)
        if X is Z:
            np.fill_diagonal(distances, 0.0)
        with np.errstate(over="ignore"):
            matrix = np.exp(-gamma * distances)
    else:
        raise ValueError(f"未知核函数 {kernel}")

    if matrix.shape != (len(X), len(Z)) or not np.isfinite(matrix).all():
        raise ValueError("核矩阵维度错误或出现非有限值")
    return matrix


def gamma_scale(X: np.ndarray) -> float:
    X = feature_matrix(X)
    variance = float(X.var())
    if not np.isfinite(variance):
        raise ValueError("训练特征总体方差出现非有限值")
    return 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0
