# -*- coding: utf-8 -*-
"""
Bank Marketing semi-supervised classification experiment.

This script reproduces the final semi-supervised experiment project:
1. load Bank Marketing data;
2. remove duration to avoid post-call information leakage;
3. split 20% independent test set with stratification;
4. construct 10%, 30%, 50% labeled subsets from the remaining 80%;
5. compare 3 classifiers x 2 semi-supervised strategies x 3 label ratios;
6. compare every setting with a full-label Random Forest baseline by paired t-test;
7. save CSV results, LaTeX table fragments, and PNG figures.
"""

from __future__ import annotations

import json
import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ttest_rel

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 2026
N_REPEATS = 10
TEST_SIZE = 0.20
LABEL_RATIOS = [0.10, 0.30, 0.50]
PSEUDO_THRESHOLD = 0.90
SELF_TRAIN_THRESHOLD = 0.90
SELF_TRAIN_MAX_ITER = 3

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bank-additional-full.csv"
FIG_DIR = BASE_DIR / "figures"
OUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = BASE_DIR / "tables"
TEMP_DIR = BASE_DIR / "temp_runs"
for directory in [FIG_DIR, OUT_DIR, TABLE_DIR, TEMP_DIR]:
    directory.mkdir(exist_ok=True)


def load_bank_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load Bank Marketing additional full data."""
    df = pd.read_csv(path, sep=";")
    if "y" not in df.columns:
        raise ValueError("Target column 'y' is not found. Please check the CSV file.")
    return df


def make_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, List[str]]]:
    """Build feature matrix and binary target. Duration is removed by design."""
    target = "y"
    drop_cols = [target]
    if "duration" in df.columns:
        drop_cols.append("duration")
    X = df.drop(columns=drop_cols).copy()
    y = (df[target].astype(str).str.lower() == "yes").astype(int)

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    feature_groups = {
        "categorical": categorical_cols,
        "numeric": numeric_cols,
        "dropped": [c for c in drop_cols if c != target],
        "target": [target],
    }
    return X, y, feature_groups


def make_preprocessor(feature_groups: Dict[str, List[str]]) -> ColumnTransformer:
    """One-hot encode categorical features and standardize numerical features."""
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older scikit-learn
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("cat", encoder, feature_groups["categorical"]),
            ("num", StandardScaler(), feature_groups["numeric"]),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def get_base_model(model_name: str, seed: int):
    """Return a compact but meaningful classifier for repeated experiments."""
    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=150,
            class_weight="balanced",
            solver="liblinear",
            random_state=seed,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=30,
            max_depth=10,
            min_samples_leaf=12,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed,
        )
    if model_name == "Gradient Boosting":
        # Fast boosting model used as the boosting-tree classifier in this report.
        # If runtime is not a concern, it can be replaced by HistGradientBoostingClassifier.
        return GradientBoostingClassifier(
            n_estimators=25,
            learning_rate=0.08,
            max_depth=3,
            random_state=seed,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Compute classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def evaluate_fitted_model(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    return metric_dict(y_test, y_pred, y_score)


def one_shot_pseudo_labeling(
    base_model,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    threshold: float = PSEUDO_THRESHOLD,
):
    """Single-round high-confidence pseudo-labeling."""
    initial_model = clone(base_model)
    initial_model.fit(X_labeled, y_labeled)
    proba = initial_model.predict_proba(X_unlabeled)
    confidence = proba.max(axis=1)
    pseudo_mask = confidence >= threshold

    if pseudo_mask.sum() == 0:
        return initial_model, 0, 0.0, 0

    pseudo_y = proba[pseudo_mask].argmax(axis=1)
    X_aug = np.vstack([X_labeled, X_unlabeled[pseudo_mask]])
    y_aug = np.concatenate([y_labeled, pseudo_y])

    final_model = clone(base_model)
    final_model.fit(X_aug, y_aug)
    return final_model, int(pseudo_mask.sum()), float(pseudo_mask.mean()), int(pseudo_y.sum())


def iterative_self_training(
    base_model,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    threshold: float = SELF_TRAIN_THRESHOLD,
    max_iter: int = SELF_TRAIN_MAX_ITER,
):
    """Iterative self-training with high-confidence pseudo-labels."""
    X_current = X_labeled.copy()
    y_current = y_labeled.copy()
    X_pool = X_unlabeled.copy()

    total_added = 0
    total_positive = 0
    n_iter_done = 0
    model = clone(base_model)

    for iteration in range(1, max_iter + 1):
        model = clone(base_model)
        model.fit(X_current, y_current)
        if len(X_pool) == 0:
            break

        proba = model.predict_proba(X_pool)
        confidence = proba.max(axis=1)
        selected = confidence >= threshold
        n_selected = int(selected.sum())
        if n_selected == 0:
            break

        pseudo_y = proba[selected].argmax(axis=1)
        X_current = np.vstack([X_current, X_pool[selected]])
        y_current = np.concatenate([y_current, pseudo_y])
        X_pool = X_pool[~selected]
        total_added += n_selected
        total_positive += int(pseudo_y.sum())
        n_iter_done = iteration

    final_model = clone(base_model)
    final_model.fit(X_current, y_current)
    pseudo_fraction = total_added / max(1, len(X_unlabeled))
    return final_model, int(total_added), float(pseudo_fraction), int(total_positive), int(n_iter_done)


def split_labeled_unlabeled(
    X_train: np.ndarray,
    y_train: np.ndarray,
    label_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the training part into labeled and unlabeled subsets using stratification."""
    all_idx = np.arange(len(y_train))
    labeled_idx, unlabeled_idx = train_test_split(
        all_idx,
        train_size=label_ratio,
        stratify=y_train,
        random_state=seed,
    )
    return X_train[labeled_idx], y_train[labeled_idx], X_train[unlabeled_idx], y_train[unlabeled_idx]


def run_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    feature_groups: Dict[str, List[str]],
    seed: int,
    repeat_id: int,
    return_predictions: bool = False,
):
    """Run baseline and all 18 semi-supervised settings for one random seed."""
    X_train_raw, X_test_raw, y_train_s, y_test_s = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )
    y_train = y_train_s.to_numpy()
    y_test = y_test_s.to_numpy()

    preprocessor = make_preprocessor(feature_groups)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    records = []
    predictions = {}

    baseline = get_base_model("Random Forest", seed)
    baseline.fit(X_train, y_train)
    baseline_score = baseline.predict_proba(X_test)[:, 1]
    baseline_pred = (baseline_score >= 0.5).astype(int)
    baseline_metrics = metric_dict(y_test, baseline_pred, baseline_score)
    records.append({
        "repeat": repeat_id,
        "seed": seed,
        "method_key": "Baseline | Random Forest full-label | 100%",
        "model": "Random Forest",
        "strategy": "Full-label baseline",
        "label_ratio": 1.00,
        "labeled_size": len(y_train),
        "unlabeled_size": 0,
        "pseudo_count": 0,
        "pseudo_fraction": 0.0,
        "pseudo_positive": 0,
        "self_train_iterations": 0,
        **baseline_metrics,
    })
    if return_predictions:
        predictions["Baseline | Random Forest full-label | 100%"] = {
            "y_test": y_test,
            "y_pred": baseline_pred,
            "y_score": baseline_score,
        }

    model_names = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    strategies = ["Pseudo-Labeling", "Self-Training"]

    for label_ratio in LABEL_RATIOS:
        X_labeled, y_labeled, X_unlabeled, _ = split_labeled_unlabeled(
            X_train, y_train, label_ratio, seed + int(label_ratio * 1000)
        )
        for model_name in model_names:
            for strategy in strategies:
                base_model = get_base_model(model_name, seed)
                if strategy == "Pseudo-Labeling":
                    fitted, pseudo_count, pseudo_fraction, pseudo_positive = one_shot_pseudo_labeling(
                        base_model, X_labeled, y_labeled, X_unlabeled, PSEUDO_THRESHOLD
                    )
                    self_iters = 0
                else:
                    fitted, pseudo_count, pseudo_fraction, pseudo_positive, self_iters = iterative_self_training(
                        base_model, X_labeled, y_labeled, X_unlabeled,
                        SELF_TRAIN_THRESHOLD,
                        SELF_TRAIN_MAX_ITER,
                    )

                y_score = fitted.predict_proba(X_test)[:, 1]
                y_pred = (y_score >= 0.5).astype(int)
                metrics = metric_dict(y_test, y_pred, y_score)
                method_key = f"{strategy} | {model_name} | {int(label_ratio * 100)}%"
                records.append({
                    "repeat": repeat_id,
                    "seed": seed,
                    "method_key": method_key,
                    "model": model_name,
                    "strategy": strategy,
                    "label_ratio": label_ratio,
                    "labeled_size": len(y_labeled),
                    "unlabeled_size": len(X_unlabeled),
                    "pseudo_count": pseudo_count,
                    "pseudo_fraction": pseudo_fraction,
                    "pseudo_positive": pseudo_positive,
                    "self_train_iterations": self_iters,
                    **metrics,
                })
                if return_predictions:
                    predictions[method_key] = {
                        "y_test": y_test,
                        "y_pred": y_pred,
                        "y_score": y_score,
                    }

    results = pd.DataFrame(records)
    if return_predictions:
        return results, predictions
    return results


def build_summary(repeated_df: pd.DataFrame) -> pd.DataFrame:
    semi = repeated_df[repeated_df["strategy"] != "Full-label baseline"].copy()
    summary = semi.groupby(["strategy", "model", "label_ratio"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        precision_mean=("precision", "mean"),
        precision_std=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        pseudo_count_mean=("pseudo_count", "mean"),
        pseudo_count_std=("pseudo_count", "std"),
        pseudo_positive_mean=("pseudo_positive", "mean"),
        self_train_iterations_mean=("self_train_iterations", "mean"),
    )
    return summary.sort_values(["label_ratio", "model", "strategy"]).reset_index(drop=True)


def build_baseline_summary(repeated_df: pd.DataFrame) -> pd.DataFrame:
    base = repeated_df[repeated_df["strategy"] == "Full-label baseline"].copy()
    return base.agg({
        "accuracy": ["mean", "std"],
        "balanced_accuracy": ["mean", "std"],
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "roc_auc": ["mean", "std"],
    }).T.reset_index(names="metric").rename(columns={"mean": "baseline_mean", "std": "baseline_std"})


def paired_ttests(repeated_df: pd.DataFrame) -> pd.DataFrame:
    base = repeated_df[repeated_df["strategy"] == "Full-label baseline"]
    base_by_repeat = base.set_index("repeat")
    semi = repeated_df[repeated_df["strategy"] != "Full-label baseline"].copy()
    rows = []
    metrics = ["f1", "roc_auc", "balanced_accuracy"]
    for method_key, group in semi.groupby("method_key"):
        group = group.set_index("repeat").sort_index()
        matched_repeats = group.index.intersection(base_by_repeat.index)
        info = group.iloc[0]
        row = {
            "method_key": method_key,
            "strategy": info["strategy"],
            "model": info["model"],
            "label_ratio": info["label_ratio"],
            "n_pairs": len(matched_repeats),
        }
        for metric in metrics:
            method_values = group.loc[matched_repeats, metric].to_numpy()
            base_values = base_by_repeat.loc[matched_repeats, metric].to_numpy()
            diff = method_values - base_values
            test = ttest_rel(method_values, base_values)
            row[f"{metric}_method_mean"] = float(method_values.mean())
            row[f"{metric}_baseline_mean"] = float(base_values.mean())
            row[f"{metric}_mean_diff"] = float(diff.mean())
            row[f"{metric}_t_stat"] = float(test.statistic)
            row[f"{metric}_p_value"] = float(test.pvalue)
            row[f"{metric}_significant_0.05"] = bool(test.pvalue < 0.05)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["label_ratio", "model", "strategy"]).reset_index(drop=True)


def save_class_distribution_figure(df: pd.DataFrame):
    counts = df["y"].value_counts().reindex(["no", "yes"])
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("Target y")
    plt.ylabel("Number of samples")
    plt.title("Class distribution of Bank Marketing target")
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=200)
    plt.close()


def make_figures(df: pd.DataFrame, summary: pd.DataFrame, main_df: pd.DataFrame, predictions: Dict[str, Dict]):
    save_class_distribution_figure(df)

    summary = summary.copy()
    summary["label_percent"] = (summary["label_ratio"] * 100).astype(int)
    summary["method"] = summary["strategy"] + " + " + summary["model"]

    # F1 line chart
    plt.figure(figsize=(9, 5.2))
    for method, group in summary.groupby("method"):
        group = group.sort_values("label_percent")
        plt.errorbar(
            group["label_percent"],
            group["f1_mean"],
            yerr=group["f1_std"],
            marker="o",
            capsize=3,
            label=method,
        )
    plt.xlabel("Labeled data percentage in the training part (%)")
    plt.ylabel("F1 score over repeated splits")
    plt.title("F1 comparison under different labeled ratios")
    plt.xticks([10, 30, 50])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "f1_by_label_ratio.png", dpi=200)
    plt.close()

    # ROC-AUC line chart
    plt.figure(figsize=(9, 5.2))
    for method, group in summary.groupby("method"):
        group = group.sort_values("label_percent")
        plt.errorbar(
            group["label_percent"],
            group["roc_auc_mean"],
            yerr=group["roc_auc_std"],
            marker="o",
            capsize=3,
            label=method,
        )
    plt.xlabel("Labeled data percentage in the training part (%)")
    plt.ylabel("ROC-AUC over repeated splits")
    plt.title("ROC-AUC comparison under different labeled ratios")
    plt.xticks([10, 30, 50])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "auc_by_label_ratio.png", dpi=200)
    plt.close()

    # Balanced accuracy line chart
    plt.figure(figsize=(9, 5.2))
    for method, group in summary.groupby("method"):
        group = group.sort_values("label_percent")
        plt.errorbar(
            group["label_percent"],
            group["balanced_accuracy_mean"],
            yerr=group["balanced_accuracy_std"],
            marker="o",
            capsize=3,
            label=method,
        )
    plt.xlabel("Labeled data percentage in the training part (%)")
    plt.ylabel("Balanced accuracy over repeated splits")
    plt.title("Balanced accuracy comparison")
    plt.xticks([10, 30, 50])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "balanced_accuracy_by_label_ratio.png", dpi=200)
    plt.close()

    # Heatmap of 18 settings: rows are method, columns are label ratios.
    pivot = summary.pivot(index="method", columns="label_percent", values="f1_mean")
    plt.figure(figsize=(7.8, 5.6))
    im = plt.imshow(pivot.to_numpy(), aspect="auto")
    plt.colorbar(im, label="Mean F1")
    plt.xticks(np.arange(len(pivot.columns)), [f"{c}%" for c in pivot.columns])
    plt.yticks(np.arange(len(pivot.index)), pivot.index, fontsize=8)
    plt.title("Mean F1 heatmap of 18 semi-supervised settings")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            plt.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "f1_heatmap_18_settings.png", dpi=200)
    plt.close()

    # Pseudo count figure.
    plt.figure(figsize=(9, 5.2))
    for method, group in summary.groupby("method"):
        group = group.sort_values("label_percent")
        plt.plot(group["label_percent"], group["pseudo_count_mean"], marker="o", label=method)
    plt.xlabel("Labeled data percentage in the training part (%)")
    plt.ylabel("Mean number of pseudo-labeled samples")
    plt.title("Pseudo-labeled sample counts")
    plt.xticks([10, 30, 50])
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pseudo_count_by_label_ratio.png", dpi=200)
    plt.close()

    # Confusion matrices for baseline and best semi-supervised model in main split.
    best_semi = main_df[main_df["strategy"] != "Full-label baseline"].sort_values("f1", ascending=False).iloc[0]
    keys_to_plot = ["Baseline | Random Forest full-label | 100%", best_semi["method_key"]]
    output_names = ["confusion_matrix_rf_baseline.png", "confusion_matrix_best_semisupervised.png"]
    for key, filename in zip(keys_to_plot, output_names):
        pred_info = predictions[key]
        cm = confusion_matrix(pred_info["y_test"], pred_info["y_pred"], labels=[0, 1])
        plt.figure(figsize=(5.2, 4.4))
        im = plt.imshow(cm)
        plt.colorbar(im, label="Count")
        plt.xticks([0, 1], ["no", "yes"])
        plt.yticks([0, 1], ["no", "yes"])
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title(key)
        for i in range(2):
            for j in range(2):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")
        plt.tight_layout()
        plt.savefig(FIG_DIR / filename, dpi=200)
        plt.close()


def format_float_columns(df: pd.DataFrame, cols: List[str], ndigits: int = 4) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(lambda x: f"{x:.{ndigits}f}" if pd.notnull(x) else "")
    return out


def save_latex_tables(main_df: pd.DataFrame, summary: pd.DataFrame, ttest_df: pd.DataFrame, baseline_summary: pd.DataFrame):
    # Main split table, semi-supervised only with compact metrics.
    main_compact = main_df[main_df["strategy"] != "Full-label baseline"][[
        "strategy", "model", "label_ratio", "labeled_size", "pseudo_count",
        "accuracy", "balanced_accuracy", "f1", "roc_auc"
    ]].copy()
    main_compact["label_ratio"] = (main_compact["label_ratio"] * 100).astype(int).astype(str) + "\\%"
    main_compact = format_float_columns(main_compact, ["accuracy", "balanced_accuracy", "f1", "roc_auc"])
    main_compact.columns = ["策略", "模型", "有标签比例", "有标签数", "伪标签数", "Accuracy", "Balanced Acc.", "F1", "ROC-AUC"]
    (TABLE_DIR / "main_split_results.tex").write_text(
        main_compact.to_latex(index=False, escape=False, longtable=True), encoding="utf-8"
    )

    # Repeated summary table.
    summary_compact = summary[[
        "strategy", "model", "label_ratio", "f1_mean", "f1_std",
        "roc_auc_mean", "roc_auc_std", "balanced_accuracy_mean", "balanced_accuracy_std",
        "pseudo_count_mean"
    ]].copy()
    summary_compact["label_ratio"] = (summary_compact["label_ratio"] * 100).astype(int).astype(str) + "\\%"
    summary_compact = format_float_columns(summary_compact, [
        "f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std", "balanced_accuracy_mean", "balanced_accuracy_std", "pseudo_count_mean"
    ])
    summary_compact.columns = ["策略", "模型", "有标签比例", "F1均值", "F1标准差", "AUC均值", "AUC标准差", "平衡准确率均值", "平衡准确率标准差", "平均伪标签数"]
    (TABLE_DIR / "repeated_summary_results.tex").write_text(
        summary_compact.to_latex(index=False, escape=False, longtable=True), encoding="utf-8"
    )

    # t-test table, p-values for F1 only, compact.
    ttest_compact = ttest_df[[
        "strategy", "model", "label_ratio", "f1_method_mean", "f1_baseline_mean",
        "f1_mean_diff", "f1_t_stat", "f1_p_value", "f1_significant_0.05"
    ]].copy()
    ttest_compact["label_ratio"] = (ttest_compact["label_ratio"] * 100).astype(int).astype(str) + "\\%"
    ttest_compact = format_float_columns(ttest_compact, [
        "f1_method_mean", "f1_baseline_mean", "f1_mean_diff", "f1_t_stat", "f1_p_value"
    ])
    ttest_compact["f1_significant_0.05"] = ttest_compact["f1_significant_0.05"].map({True: "是", False: "否"})
    ttest_compact.columns = ["策略", "模型", "有标签比例", "方法F1均值", "Baseline F1均值", "均值差", "t值", "p值", "是否显著"]
    (TABLE_DIR / "paired_ttest_f1.tex").write_text(
        ttest_compact.to_latex(index=False, escape=False, longtable=True), encoding="utf-8"
    )

    baseline_compact = baseline_summary.copy()
    baseline_compact = format_float_columns(baseline_compact, ["baseline_mean", "baseline_std"])
    baseline_compact.columns = ["指标", "Baseline均值", "Baseline标准差"]
    (TABLE_DIR / "baseline_summary.tex").write_text(
        baseline_compact.to_latex(index=False, escape=False), encoding="utf-8"
    )



def predictions_to_dataframe(predictions: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for method_key, info in predictions.items():
        n = len(info["y_test"])
        rows.append(pd.DataFrame({
            "method_key": [method_key] * n,
            "sample_no": np.arange(n),
            "y_test": info["y_test"],
            "y_pred": info["y_pred"],
            "y_score": info["y_score"],
        }))
    return pd.concat(rows, ignore_index=True)


def predictions_from_dataframe(pred_df: pd.DataFrame) -> Dict[str, Dict]:
    predictions = {}
    for method_key, group in pred_df.groupby("method_key"):
        group = group.sort_values("sample_no")
        predictions[method_key] = {
            "y_test": group["y_test"].to_numpy(),
            "y_pred": group["y_pred"].to_numpy(),
            "y_score": group["y_score"].to_numpy(),
        }
    return predictions


def save_config(df: pd.DataFrame, feature_groups: Dict[str, List[str]]) -> None:
    data_description = {
        "data_path": str(DATA_PATH.relative_to(BASE_DIR)),
        "shape": list(df.shape),
        "target_counts": df["y"].value_counts().to_dict(),
        "feature_groups": feature_groups,
        "test_size": TEST_SIZE,
        "label_ratios": LABEL_RATIOS,
        "pseudo_threshold": PSEUDO_THRESHOLD,
        "self_train_threshold": SELF_TRAIN_THRESHOLD,
        "self_train_max_iter": SELF_TRAIN_MAX_ITER,
        "n_repeats": N_REPEATS,
        "random_state": RANDOM_STATE,
        "note": "This report uses GradientBoostingClassifier as the third boosting-tree model for runtime stability in repeated semi-supervised experiments.",
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(data_description, f, indent=2, ensure_ascii=False)


def worker(seed: int, repeat_id: int, save_predictions: bool = False) -> None:
    """Run one seed in a separate process and save its outputs."""
    df = load_bank_data()
    X, y, feature_groups = make_xy(df)
    result = run_experiment(X, y, feature_groups, seed, repeat_id=repeat_id, return_predictions=save_predictions)
    if save_predictions:
        results_df, predictions = result
        predictions_to_dataframe(predictions).to_csv(
            TEMP_DIR / f"predictions_repeat_{repeat_id}.csv", index=False, encoding="utf-8-sig"
        )
    else:
        results_df = result
    results_df.to_csv(TEMP_DIR / f"results_repeat_{repeat_id}.csv", index=False, encoding="utf-8-sig")


def orchestrate() -> None:
    print("Loading data...", flush=True)
    df = load_bank_data()
    X, y, feature_groups = make_xy(df)
    print("Data shape:", df.shape, flush=True)
    print("Feature groups:", feature_groups, flush=True)
    save_config(df, feature_groups)

    # Clean previous temporary files but keep directory structure.
    for p in TEMP_DIR.glob("*.csv"):
        p.unlink()

    print("Running main split in a separate worker process...", flush=True)
    subprocess.run([
        sys.executable, str(Path(__file__).resolve()), "worker", "--seed", str(RANDOM_STATE),
        "--repeat", "0", "--save-predictions"
    ], check=True)
    main_df = pd.read_csv(TEMP_DIR / "results_repeat_0.csv")
    main_df.to_csv(OUT_DIR / "main_results.csv", index=False, encoding="utf-8-sig")
    pred_df = pd.read_csv(TEMP_DIR / "predictions_repeat_0.csv")
    predictions = predictions_from_dataframe(pred_df)

    print(f"Running repeated experiments in separate worker processes: {N_REPEATS} repeats...", flush=True)
    repeated_paths = []
    for i in range(N_REPEATS):
        seed = RANDOM_STATE + i
        repeat_id = i + 1
        print(f"  repeat {repeat_id}/{N_REPEATS}, seed={seed}", flush=True)
        subprocess.run([
            sys.executable, str(Path(__file__).resolve()), "worker", "--seed", str(seed),
            "--repeat", str(repeat_id)
        ], check=True)
        repeated_paths.append(TEMP_DIR / f"results_repeat_{repeat_id}.csv")

    repeated_df = pd.concat([pd.read_csv(p) for p in repeated_paths], ignore_index=True)
    repeated_df.to_csv(OUT_DIR / "repeated_results.csv", index=False, encoding="utf-8-sig")

    summary = build_summary(repeated_df)
    summary.to_csv(OUT_DIR / "repeated_summary.csv", index=False, encoding="utf-8-sig")

    baseline_summary = build_baseline_summary(repeated_df)
    baseline_summary.to_csv(OUT_DIR / "baseline_summary.csv", index=False, encoding="utf-8-sig")

    ttests = paired_ttests(repeated_df)
    ttests.to_csv(OUT_DIR / "paired_ttest.csv", index=False, encoding="utf-8-sig")

    print("Generating figures...", flush=True)
    make_figures(df, summary, main_df, predictions)

    print("Generating LaTeX table fragments...", flush=True)
    save_latex_tables(main_df, summary, ttests, baseline_summary)

    best_repeated = summary.sort_values("f1_mean", ascending=False).iloc[0].to_dict()
    best_main = main_df[main_df["strategy"] != "Full-label baseline"].sort_values("f1", ascending=False).iloc[0].to_dict()
    final_info = {
        "best_repeated_by_f1_mean": best_repeated,
        "best_main_split_by_f1": best_main,
        "all_output_files": sorted([str(p.relative_to(BASE_DIR)) for p in OUT_DIR.glob("*")]),
        "all_figure_files": sorted([str(p.relative_to(BASE_DIR)) for p in FIG_DIR.glob("*")]),
        "all_table_files": sorted([str(p.relative_to(BASE_DIR)) for p in TABLE_DIR.glob("*")]),
    }
    with open(OUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_info, f, indent=2, ensure_ascii=False)

    print("Done.", flush=True)
    print("Best repeated setting by F1 mean:")
    print(json.dumps(best_repeated, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bank Marketing semi-supervised experiment")
    subparsers = parser.add_subparsers(dest="command")
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--seed", type=int, required=True)
    worker_parser.add_argument("--repeat", type=int, required=True)
    worker_parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    if args.command == "worker":
        worker(args.seed, args.repeat, args.save_predictions)
    else:
        orchestrate()

if __name__ == "__main__":
    main()
