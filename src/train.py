"""Adult Income Classification (>50K vs <=50K) using LightGBM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", palette="deep")


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "adult_income_dataset.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["income"]).copy()
    y = (df["income"] == ">50K").astype(int)

    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    for col in cat_cols:
        X[col] = X[col].astype("category")

    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
    )

    # 1. Logistic Regression Baseline (One-Hot Encoded)
    lr_prep = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )
    lr_pipe = Pipeline([("prep", lr_prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    lr_pipe.fit(X_train_full, y_train_full)
    lr_prob = lr_pipe.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_binary(y_test.to_numpy(), lr_prob)

    # 2. LightGBM Hyperparameter Search with native categorical support
    base_lgb = lgb.LGBMClassifier(
        objective="binary", random_state=42, n_jobs=1, num_threads=1, force_col_wise=True, verbose=-1
    )
    param_dist = {
        "n_estimators": [150, 250, 350],
        "num_leaves": [15, 25, 31],
        "max_depth": [-1, 5, 7],
        "learning_rate": [0.03, 0.05, 0.08],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
        "min_child_samples": [25, 40],
    }
    search = RandomizedSearchCV(
        base_lgb,
        param_distributions=param_dist,
        n_iter=8,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,
    )
    search.fit(X_train_full, y_train_full)

    # 3. Fit tuned LightGBM with early stopping for diagnostic logloss curve
    best_params = dict(search.best_params_)
    best_params["n_estimators"] = 600
    evals_result: dict[str, Any] = {}
    lgb_es = lgb.LGBMClassifier(
        **best_params, objective="binary", random_state=42, n_jobs=1, num_threads=1, force_col_wise=True, verbose=-1
    )
    lgb_es.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False), lgb.record_evaluation(evals_result)],
    )

    lgb_prob = lgb_es.predict_proba(X_test)[:, 1]
    lgb_metrics = evaluate_binary(y_test.to_numpy(), lgb_prob)

    # Split and Gain feature importances
    booster = lgb_es.booster_
    imp_df = pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "split_importance": booster.feature_importance(importance_type="split"),
            "gain_importance": np.round(booster.feature_importance(importance_type="gain"), 2),
        }
    ).sort_values("gain_importance", ascending=False)
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    # Plot 1: ROC & Precision-Recall Curves (LightGBM vs Logistic Regression)
    fpr_lgb, tpr_lgb, _ = roc_curve(y_test, lgb_prob)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
    prec_lgb, rec_lgb, _ = precision_recall_curve(y_test, lgb_prob)
    prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_prob)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(fpr_lgb, tpr_lgb, linewidth=2.1, label=f"LightGBM (AUC = {lgb_metrics['roc_auc']:.3f})")
    axes[0].plot(fpr_lr, tpr_lr, linewidth=1.8, linestyle="--", label=f"Logistic Regression (AUC = {lr_metrics['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1)
    axes[0].set_title("ROC Curve Comparison")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec_lgb, prec_lgb, linewidth=2.1, label=f"LightGBM (PR-AUC = {lgb_metrics['pr_auc']:.3f})")
    axes[1].plot(rec_lr, prec_lr, linewidth=1.8, linestyle="--", label=f"Logistic Regression (PR-AUC = {lr_metrics['pr_auc']:.3f})")
    axes[1].set_title("Precision-Recall Curve Comparison")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Early Stopping Logloss Curve & Gain Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(evals_result["training"]["binary_logloss"], label="Train Logloss", linewidth=1.8)
    axes[0].plot(evals_result["valid_1"]["binary_logloss"], label="Validation Logloss", linewidth=1.8)
    axes[0].axvline(lgb_es.best_iteration_, color="red", linestyle="--", label=f"Best Iter = {lgb_es.best_iteration_}")
    axes[0].set_title("LightGBM Training vs Validation Logloss")
    axes[0].set_xlabel("Boosting Iteration")
    axes[0].set_ylabel("Binary Logloss")
    axes[0].legend()

    top_imp = imp_df.head(12).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["gain_importance"], color="#2ca02c")
    axes[1].set_title("Top Features by Total Split Gain (LightGBM)")
    axes[1].set_xlabel("Gain Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "lightgbm_learning_and_importance.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion Matrix
    cm = confusion_matrix(y_test, (lgb_prob >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"], ax=ax)
    ax.set_title("LightGBM Confusion Matrix (Threshold = 0.50)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "positive_class_rate": round(float(y.mean()), 4),
        "best_params": search.best_params_,
        "best_iteration_early_stopping": int(lgb_es.best_iteration_),
        "cv_best_roc_auc": round(float(search.best_score_), 4),
        "logistic_regression_baseline": lr_metrics,
        "lightgbm_test_metrics": lgb_metrics,
        "top_5_features": imp_df.head(5)["feature"].tolist(),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
