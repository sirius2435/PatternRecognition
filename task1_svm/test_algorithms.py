import math
import unittest

import numpy as np
from sklearn.svm import SVC

from .cross_validation import stratified_folds
from .kernels import gamma_scale, kernel_matrix
from .metrics import evaluate
from .preprocessing import FeaturePreprocessor
from .svm_ovo import BinarySVM, OneVsOneSVM


class KernelTests(unittest.TestCase):
    def test_linear_and_rbf_against_direct_calculation(self):
        X = np.array([[1.0, 2.0], [-1.0, 0.0]])
        Z = np.array([[1.0, 2.0], [2.0, 1.0], [0.0, 0.0]])
        np.testing.assert_allclose(
            kernel_matrix(X, Z, "linear"), [[5, 4, 0], [-1, -2, 0]]
        )
        expected = [[math.exp(-0.5 * np.sum((x - z) ** 2)) for z in Z] for x in X]
        np.testing.assert_allclose(kernel_matrix(X, Z, "rbf", 0.5), expected)
        np.testing.assert_array_equal(kernel_matrix(X, X, "rbf", 0.5).diagonal(), [1, 1])

    def test_invalid_kernel_inputs(self):
        with self.assertRaises(ValueError):
            kernel_matrix(np.zeros((2, 1)), np.zeros((2, 2)), "linear")
        with self.assertRaises(ValueError):
            kernel_matrix([[np.nan]], [[2]], "linear")
        with self.assertRaises(ValueError):
            kernel_matrix([[0]], [[1]], "rbf", 0)


class SVMTests(unittest.TestCase):
    def test_decision_function_and_sign_for_both_kernels(self):
        X = np.array([[-2.0, 1.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 1.0]])
        y = np.array([4, 4, 9, 9])
        query = np.array([[-1.5, 0.3], [0.0, 0.0], [1.5, 0.3]])
        for kernel, gamma in (("linear", None), ("rbf", 0.7)):
            with self.subTest(kernel=kernel):
                model = BinarySVM.fit(X, y, 4, 9, kernel=kernel, C=2, gamma=gamma)
                reference = SVC(kernel="precomputed", C=2).fit(
                    kernel_matrix(X, X, kernel, gamma), [-1, -1, 1, 1]
                )
                expected = reference.decision_function(kernel_matrix(query, X, kernel, gamma))
                actual = model.decision_function(query)
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                self.assertLess(actual[0], 0)
                self.assertGreater(actual[2], 0)
                np.testing.assert_array_equal(X[model.support_indices], model.support_vectors)

    def test_ten_classes_build_all_45_pairs(self):
        centers = np.eye(10) * 10
        X = np.repeat(centers, 2, axis=0)
        y = np.repeat(np.arange(10) + 10, 2)
        model = OneVsOneSVM("linear", 1).fit(X, y)
        self.assertEqual(len(model.pair_models_), 45)
        np.testing.assert_array_equal(model.predict(centers), np.arange(10) + 10)

    def test_tie_uses_signed_scores_and_then_sorted_labels(self):
        def constant_pair(negative, positive, score):
            # 支持向量项为零，以常量截距控制每一场投票。
            return BinarySVM(
                negative, positive, np.array([0]), np.zeros((1, 1)), np.ones(1),
                score, "linear", None,
            )

        model = OneVsOneSVM("linear", 1)
        model.classes_ = np.arange(3)
        for margins, expected in (
            ((1, -2, 4), 2),  # 每个类别一票，类别 2 的累计分最高。
            ((1, -1, 1), 0),  # 票数和得分均相同。
            ((1, 20, -5), 1),  # 类别 1 有两票，类别 2 虽分数更高仍落选。
        ):
            model.pair_models_ = (
                constant_pair(0, 1, margins[0]),
                constant_pair(0, 2, margins[1]),
                constant_pair(1, 2, margins[2]),
            )
            self.assertEqual(model.predict([[0]])[0], expected)


class EvaluationTests(unittest.TestCase):
    def test_standardization_uses_training_statistics(self):
        train = np.array([[1.0, 5.0], [3.0, 5.0]])
        held_out = np.array([[7.0, 6.0]])
        processor = FeaturePreprocessor.fit(train, "standardize")
        np.testing.assert_allclose(processor.transform(train), [[-1, 0], [1, 0]])
        np.testing.assert_allclose(processor.transform(held_out), [[5, 1]])
        np.testing.assert_allclose(FeaturePreprocessor.fit(train, "none").transform(train), train)
        self.assertEqual(gamma_scale(np.ones((2, 2))), 1)
        self.assertAlmostEqual(gamma_scale(train), 1 / (2 * np.var(train)))

    def test_folds_are_stratified_disjoint_and_reproducible(self):
        labels = np.repeat(np.arange(3), [7, 11, 13])
        folds = list(stratified_folds(labels, 5, 42))
        copy = list(stratified_folds(labels, 5, 42))
        per_fold_counts = []
        for (train, holdout), (same_train, same_holdout) in zip(folds, copy, strict=True):
            self.assertEqual(len(np.intersect1d(train, holdout)), 0)
            self.assertEqual(len(train) + len(holdout), len(labels))
            np.testing.assert_array_equal(train, same_train)
            np.testing.assert_array_equal(holdout, same_holdout)
            per_fold_counts.append(np.bincount(labels[holdout], minlength=3))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([holdout for _, holdout in folds])), np.arange(len(labels))
        )
        self.assertTrue(np.all(np.ptp(per_fold_counts, axis=0) <= 1))
        self.assertLessEqual(np.ptp([len(holdout) for _, holdout in folds]), 1)
        with self.assertRaises(ValueError):
            list(stratified_folds(labels, 8, 42))

    def test_confusion_matrix_orientation_and_per_class_accuracy(self):
        report = evaluate(np.array([0, 0, 1]), np.array([1, 0, 1]), ["first", "second"])
        self.assertEqual(report["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(report["accuracy"], 2 / 3)
        self.assertEqual(report["per_class"]["first"]["accuracy"], 0.5)
        self.assertEqual(report["per_class"]["second"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
