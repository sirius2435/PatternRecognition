from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.svm import SVC

from .config import SVC_TOLERANCE
from .kernels import kernel_matrix
from .preprocessing import feature_matrix


@dataclass(frozen=True)
class BinarySVM:
    negative_class: int
    positive_class: int
    support_indices: np.ndarray
    support_vectors: np.ndarray
    dual_coef: np.ndarray
    intercept: float
    kernel: str
    gamma: float | None

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        negative_class: int,
        positive_class: int,
        *,
        kernel: str,
        C: float,
        gamma: float | None,
    ) -> "BinarySVM":
        X = feature_matrix(X)
        y = np.asarray(y)
        if negative_class >= positive_class or y.shape != (len(X),):
            raise ValueError("二分类类别顺序或标签维度错误")
        if not np.array_equal(np.unique(y), [negative_class, positive_class]):
            raise ValueError("二分类训练需要包含且仅包含指定的两个类别")
        if not np.isfinite(C) or C <= 0:
            raise ValueError("C 必须是正有限数")

        binary_labels = np.where(y == positive_class, 1, -1)
        gram = kernel_matrix(X, X, kernel, gamma)
        solver = SVC(kernel="precomputed", C=C, tol=SVC_TOLERANCE)
        solver.fit(gram, binary_labels)
        if solver.fit_status_ != 0 or not np.array_equal(solver.classes_, [-1, 1]):
            raise RuntimeError("SVC 未正常收敛或二分类标签顺序异常")
        indices = solver.support_.copy()
        coefficients = solver.dual_coef_[0].copy()
        intercept = float(solver.intercept_[0])
        if (
            coefficients.shape != indices.shape
            or not np.isfinite(intercept)
            or not np.all(np.isfinite(coefficients) & (coefficients * binary_labels[indices] > 0))
        ):
            raise RuntimeError("二分类 SVM 的对偶系数或截距无效")
        return cls(
            negative_class, positive_class, indices, X[indices], coefficients,
            intercept, kernel, gamma,
        )

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        # dual_coef 已经包含 alpha_i * y_i，直接对支持向量的核值加权求和。
        # 分数为正对应 +1（positive_class），为负对应 -1（negative_class）。
        matrix = kernel_matrix(X, self.support_vectors, self.kernel, self.gamma)
        scores = matrix @ self.dual_coef + self.intercept
        if not np.isfinite(scores).all():
            raise ValueError("SVM 决策分数出现非有限值")
        return scores


class OneVsOneSVM:
    def __init__(self, kernel: str, C: float, gamma: float | None = None):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.classes_: np.ndarray | None = None
        self.pair_models_: tuple[BinarySVM, ...] = ()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OneVsOneSVM":
        X = feature_matrix(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or y.dtype.kind not in "iu":
            raise ValueError("类别标签应为与特征矩阵行数相同的一维整数数组")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("OvO 训练至少需要两个有样本的类别")

        models = []
        for negative, positive in combinations(classes.tolist(), 2):
            pair = (y == negative) | (y == positive)
            models.append(
                BinarySVM.fit(
                    X[pair], y[pair], negative, positive,
                    kernel=self.kernel, C=self.C, gamma=self.gamma,
                )
            )
        self.classes_ = classes
        self.pair_models_ = tuple(models)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("请先拟合 OvO SVM")
        X = feature_matrix(X, self.pair_models_[0].support_vectors.shape[1])
        columns = {label: index for index, label in enumerate(self.classes_)}
        votes = np.zeros((len(X), len(columns)), dtype=np.int32)
        scores = np.zeros(votes.shape, dtype=np.float64)
        for model in self.pair_models_:
            negative = columns[model.negative_class]
            positive = columns[model.positive_class]
            margin = model.decision_function(X)
            # 每对模型恰好投一票，零分约定投给 +1。
            votes[:, negative] += margin < 0
            votes[:, positive] += margin >= 0
            scores[:, negative] -= margin
            scores[:, positive] += margin

        # 只在最高票的类别中比较累计带符号得分。同分时取排序靠前的类别。
        if not np.isfinite(scores).all():
            raise ValueError("OvO 累计分数出现非有限值")
        most_votes = votes == votes.max(axis=1, keepdims=True)
        return self.classes_[np.argmax(np.where(most_votes, scores, -np.inf), axis=1)]
