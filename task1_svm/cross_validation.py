from dataclasses import dataclass
from itertools import product
import logging

import numpy as np

from .config import C_VALUES, GAMMA_MULTIPLIERS, KERNELS, PREPROCESSING
from .kernels import gamma_scale
from .metrics import accuracy
from .preprocessing import FeaturePreprocessor, feature_matrix
from .svm_ovo import OneVsOneSVM


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    kernel: str
    preprocessing: str
    C: float
    gamma_multiplier: float | None


@dataclass(frozen=True)
class CVResult:
    candidate: Candidate
    fold_accuracies: tuple[float, ...]
    fold_gammas: tuple[float | None, ...]
    mean_accuracy: float
    std_accuracy: float


def stratified_folds(y: np.ndarray, n_folds: int, seed: int):
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0 or n_folds < 2:
        raise ValueError("交叉验证需要非空一维标签及至少两折")
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(n_folds)]
    offset = 0
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        if indices.size < n_folds:
            raise ValueError(f"标签 {label} 只有 {indices.size} 个样本，无法分成 {n_folds} 折")
        # 每个类别先独立打乱再均分，轮转多余样本的起始折以平衡总折大小。
        for index, chunk in enumerate(np.array_split(indices, n_folds)):
            buckets[(offset + index) % n_folds].append(chunk)
        offset = (offset + indices.size % n_folds) % n_folds

    for chunks in buckets:
        holdout = np.sort(np.concatenate(chunks))
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[holdout] = False
        yield np.flatnonzero(train_mask), holdout


def search(X: np.ndarray, y: np.ndarray, n_folds: int, seed: int) -> list[CVResult]:
    X = feature_matrix(X)
    y = np.asarray(y)
    if y.shape != (len(X),):
        raise ValueError("交叉验证标签数量与训练特征行数不一致")
    candidates = [
        Candidate(kernel, mode, C, multiplier)
        for kernel, mode in product(KERNELS, PREPROCESSING)
        for C, multiplier in product(C_VALUES, (None,) if kernel == "linear" else GAMMA_MULTIPLIERS)
    ]
    fold_accuracies = {candidate: [] for candidate in candidates}
    fold_gammas = {candidate: [] for candidate in candidates}
    for fold, (train, holdout) in enumerate(stratified_folds(y, n_folds, seed), start=1):
        for mode in PREPROCESSING:
            preprocessor = FeaturePreprocessor.fit(X[train], mode)
            X_train = preprocessor.transform(X[train])
            X_holdout = preprocessor.transform(X[holdout])
            base = gamma_scale(X_train)
            for candidate in candidates:
                if candidate.preprocessing != mode:
                    continue
                multiplier = candidate.gamma_multiplier
                gamma = None if multiplier is None else base * multiplier
                model = OneVsOneSVM(candidate.kernel, candidate.C, gamma).fit(X_train, y[train])
                fold_accuracies[candidate].append(accuracy(y[holdout], model.predict(X_holdout)))
                fold_gammas[candidate].append(gamma)
        LOGGER.info("完成第 %d/%d 折，训练 %d，留出 %d", fold, n_folds, len(train), len(holdout))

    results = []
    for candidate in candidates:
        scores = tuple(fold_accuracies[candidate])
        results.append(
            CVResult(
                candidate,
                scores,
                tuple(fold_gammas[candidate]),
                float(np.mean(scores)),
                float(np.std(scores)),
            )
        )
    return results


def select_best(
    results: list[CVResult], kernel: str, preprocessing: str | None = None
) -> CVResult:
    matching = (
        row for row in results
        if row.candidate.kernel == kernel
        and (preprocessing is None or row.candidate.preprocessing == preprocessing)
    )
    # 先最大化未舍入的平均准确率，再最小化标准差。仍相同则保留网格中的首项。
    return max(matching, key=lambda row: (row.mean_accuracy, -row.std_accuracy))
