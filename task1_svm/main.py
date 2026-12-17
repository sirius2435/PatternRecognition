import argparse
import csv
from dataclasses import asdict
import json
import logging
import math
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import sklearn
import torch

from . import config
from .cross_validation import CVResult, search, select_best
from .data_loader import FeatureSplit, inspect_split, load_split, select_classes
from .kernels import gamma_scale
from .metrics import evaluate
from .preprocessing import FeaturePreprocessor
from .svm_ovo import OneVsOneSVM
from .visualization import save_confusion_matrix


LOGGER = logging.getLogger(__name__)


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_cv_csv(path: Path, results: list[CVResult], winners: dict[str, CVResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        folds = range(1, config.N_FOLDS + 1)
        writer.writerow([
            "kernel", "preprocessing", "C", "gamma_multiplier", "mean_accuracy", "std_accuracy",
            "selected", *(f"fold_{i}_accuracy" for i in folds), *(f"fold_{i}_gamma" for i in folds),
        ])
        for row in results:
            params = row.candidate
            writer.writerow([
                params.kernel, params.preprocessing, params.C, params.gamma_multiplier,
                row.mean_accuracy, row.std_accuracy, row == winners[params.kernel],
                *row.fold_accuracies, *row.fold_gammas,
            ])


def write_predictions(
    path: Path,
    data_dir: Path,
    val: FeatureSplit,
    predictions: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "feature_file", "true_label", "true_class",
            "linear_label", "linear_class", "rbf_label", "rbf_class",
        ])
        for index, (feature_path, true) in enumerate(zip(val.paths, val.y, strict=True)):
            linear, rbf = (predictions[kernel][index] for kernel in config.KERNELS)
            writer.writerow([
                feature_path.relative_to(data_dir).as_posix(), true, class_names[true],
                linear, class_names[linear], rbf, class_names[rbf],
            ])


def save_parameters(
    path: Path, model: OneVsOneSVM, processor: FeaturePreprocessor, preprocessing: str
) -> None:
    arrays = {
        "classes": model.classes_,
        "kernel": model.kernel,
        "C": model.C,
        "preprocessing": preprocessing,
        "feature_dimension": processor.n_features,
        "pair_labels": [(p.negative_class, p.positive_class) for p in model.pair_models_],
        "intercepts": [p.intercept for p in model.pair_models_],
    }
    if model.gamma is not None:
        arrays["gamma"] = model.gamma
    if processor.mean is not None:
        arrays["mean"] = processor.mean
        arrays["scale"] = processor.scale
    for index, pair in enumerate(model.pair_models_):
        prefix = f"pair_{index:02d}"
        arrays[f"{prefix}_support_indices"] = pair.support_indices
        arrays[f"{prefix}_support_vectors"] = pair.support_vectors
        arrays[f"{prefix}_dual_coef"] = pair.dual_coef
    np.savez_compressed(path, **arrays)


def run_experiment(data_dir: Path, output_dir: Path) -> None:
    train_files = inspect_split(data_dir / "train")
    val_files = inspect_split(data_dir / "val")
    train_only = sorted(train_files.features.keys() - val_files.features.keys())
    val_only = sorted(val_files.features.keys() - train_files.features.keys())
    if train_only or val_only:
        LOGGER.warning("分区类别差异，train 独有 %s，val 独有 %s", train_only, val_only)
    class_mapping = select_classes(train_files, val_files, config.N_CLASSES)
    class_names = list(class_mapping)
    for name in class_names:
        overlap = {p.stem for p in train_files.features[name]} & {
            p.stem for p in val_files.features[name]
        }
        if overlap:
            raise ValueError(f"类别 {name} 的样本出现在两个分区，例如 {min(overlap)}")
    LOGGER.info("数据根目录 %s，选定类别 %s", data_dir, class_mapping)
    train = load_split(train_files, class_mapping)
    LOGGER.info("train 检查结果 %s", train.summary)

    results = search(train.X, train.y, config.N_FOLDS, config.RANDOM_SEED)
    winners = {kernel: select_best(results, kernel) for kernel in config.KERNELS}
    comparison = {}
    fitted = {}
    for kernel, winner in winners.items():
        comparison[kernel] = {}
        for mode in config.PREPROCESSING:
            best_in_mode = select_best(results, kernel, mode)
            comparison[kernel][mode] = asdict(best_in_mode)
            LOGGER.info(
                "%s / %s 最佳 CV %.4f ± %.4f，C=%g，gamma 倍率=%s",
                kernel, mode, best_in_mode.mean_accuracy, best_in_mode.std_accuracy,
                best_in_mode.candidate.C, best_in_mode.candidate.gamma_multiplier,
            )
        params = winner.candidate
        processor = FeaturePreprocessor.fit(train.X, params.preprocessing)
        X_train = processor.transform(train.X)
        gamma_base = gamma_scale(X_train) if params.gamma_multiplier is not None else None
        gamma = None if gamma_base is None else gamma_base * params.gamma_multiplier
        model = OneVsOneSVM(kernel, params.C, gamma).fit(X_train, train.y)
        if len(model.pair_models_) != math.comb(len(class_mapping), 2):
            raise RuntimeError(f"{kernel} 二分类器数量不正确")
        fitted[kernel] = (processor, model, gamma_base)
        save_parameters(output_dir / f"model_{kernel}.npz", model, processor, params.preprocessing)
        LOGGER.info("完整 train 拟合 %s，二分类器 %d，gamma=%s", kernel, len(model.pair_models_), gamma)

    # 两个模型及其预处理均已固定，现在才加载测试向量。
    val = load_split(val_files, class_mapping, train.X.shape[1], train.summary["feature_dtype"])
    LOGGER.info("val 检查结果 %s", val.summary)
    predictions = {}
    final_metrics = {}
    for kernel, (processor, model, gamma_base) in fitted.items():
        winner = winners[kernel]
        predictions[kernel] = model.predict(processor.transform(val.X))
        metrics = evaluate(val.y, predictions[kernel], class_names)
        final_metrics[kernel] = {
            "best_parameters": {
                **asdict(winner.candidate), "gamma_base": gamma_base, "gamma": model.gamma,
            },
            "cv_mean_accuracy": winner.mean_accuracy,
            "cv_std_accuracy": winner.std_accuracy,
            "best_cv_by_preprocessing": comparison[kernel],
            "binary_classifier_count": len(model.pair_models_),
            **metrics,
        }
        save_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]), class_names,
            f"{kernel.upper()} SVM  |  Test accuracy {metrics['accuracy']:.2%}",
            output_dir / f"confusion_matrix_{kernel}.png",
        )
        LOGGER.info(
            "%s 测试准确率 %.2f%% (%d/%d)",
            kernel, 100 * metrics["accuracy"], metrics["correct_count"], metrics["sample_count"],
        )

    write_json(output_dir / "experiment_config.json", {
        "data_path_relative_to_project_root": os.path.relpath(data_dir, config.PROJECT_ROOT),
        "splits": {"train": "train", "test": "val"},
        "random_seed": config.RANDOM_SEED,
        "cv_folds": config.N_FOLDS,
        "class_count": config.N_CLASSES,
        "class_selection": "first shared folder names in lexicographic order",
        "kernels": config.KERNELS,
        "preprocessing": config.PREPROCESSING,
        "C_values": config.C_VALUES,
        "gamma_multipliers": config.GAMMA_MULTIPLIERS,
        "gamma_rule": "multiplier / (dimension * overall variance of preprocessed training partition)",
        "zero_variance_gamma_base": 1.0,
        "svc_tolerance": config.SVC_TOLERANCE,
        "cv_selection": "highest mean fold accuracy, then lowest population std, then grid order",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        },
    })
    write_json(output_dir / "dataset_summary.json", {
        "class_sets_match": not (train_only or val_only),
        "train_only_classes": train_only,
        "val_only_classes": val_only,
        "train": train.summary,
        "val": val.summary,
    })
    write_json(output_dir / "class_mapping.json", class_mapping)
    write_cv_csv(output_dir / "cv_results.csv", results, winners)
    write_json(output_dir / "final_metrics.json", final_metrics)
    write_predictions(output_dir / "predictions.csv", data_dir, val, predictions, class_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="CUB-200 任务一，Linear / RBF OvO SVM")
    parser.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    if output_dir == data_dir or data_dir in output_dir.parents:
        parser.error("输出目录不能位于数据目录内")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task1-", dir=output_dir.parent) as tmp:
        staging = Path(tmp)
        file_handler = logging.FileHandler(staging / "experiment.log", encoding="utf-8")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.StreamHandler(), file_handler],
        )
        try:
            run_experiment(data_dir, staging)
            LOGGER.info("实验完成，结果目录 %s", output_dir)
        finally:
            file_handler.close()

        output_dir.mkdir(exist_ok=True)
        for path in staging.iterdir():
            path.replace(output_dir / path.name)


if __name__ == "__main__":
    main()
