"""Metrics, EDA plots, comparison plots and feature-importance helpers."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import preprocessing as prep

PALETTE = {"Retained": "#4C78A8", "Churned": "#E45756"}
LABELS = ["Retained", "Churned"]


def _save(fig: plt.Figure, filename: str | None) -> None:
    if filename:
        prep.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(prep.FIGURES_DIR / filename, dpi=150, bbox_inches="tight")


def _with_status(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(status=df[prep.TARGET].map({0: "Retained", 1: "Churned"}))


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """Metrics with churned=1 as the positive class. Undefined ratios become 0 (zero_division=0)."""
    roc_auc = np.nan
    if y_proba is not None and len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_proba)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def evaluate_models(models: dict[str, Any], X, y):
    """Evaluate fitted pipelines. Returns (metrics_df, confusion_matrices, reports, outputs)."""
    rows, cms, reports, outputs = {}, {}, {}, {}
    for name, model in models.items():
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
        rows[name] = compute_metrics(y, y_pred, y_proba)
        cms[name] = confusion_matrix(y, y_pred, labels=[0, 1])
        reports[name] = classification_report(
            y, y_pred, labels=[0, 1], target_names=LABELS, zero_division=0
        )
        outputs[name] = {"y_pred": y_pred, "y_proba": y_proba}
    return pd.DataFrame(rows).T, cms, reports, outputs


# ----------------------------------------------------------------------------- EDA plots
def plot_class_distribution(df: pd.DataFrame, filename: str | None = "class_distribution.png"):
    data = _with_status(df)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=data, x="status", order=LABELS, hue="status", palette=PALETTE, legend=False, ax=ax)
    for patch in ax.patches:
        ax.annotate(int(patch.get_height()), (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                    ha="center", va="bottom")
    ax.set_title("Target class distribution (churned)")
    ax.set_xlabel("Customer status")
    ax.set_ylabel("Number of customers")
    _save(fig, filename)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, filename: str | None = "correlation_heatmap.png"):
    corr = df[prep.NUMERIC_FEATURES + [prep.TARGET]].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation heatmap (numerical features and target)")
    _save(fig, filename)
    return fig


def plot_numeric_distributions(df: pd.DataFrame, filename: str | None = "numeric_distributions.png"):
    data = _with_status(df)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.ravel(), prep.NUMERIC_FEATURES):
        sns.histplot(data=data, x=col, hue="status", hue_order=LABELS, palette=PALETTE,
                     multiple="stack", bins=6, ax=ax)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Customers")
    fig.suptitle("Numerical feature distributions", y=1.01)
    fig.tight_layout()
    _save(fig, filename)
    return fig


def plot_categorical_distribution(df: pd.DataFrame, filename: str | None = "plan_type_distribution.png"):
    data = _with_status(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=data, x="plan_type", hue="status", hue_order=LABELS, palette=PALETTE, ax=ax)
    ax.set_title("Customers per subscription plan")
    ax.set_xlabel("Plan type")
    ax.set_ylabel("Number of customers")
    ax.legend(title="Status")
    _save(fig, filename)
    return fig


def plot_churn_vs_features(df: pd.DataFrame, filename: str | None = "churn_vs_features.png"):
    data = _with_status(df)
    titles = {
        "tenure_months": "Churn vs tenure (months)",
        "support_tickets": "Churn vs support tickets",
        "monthly_spend_inr": "Churn vs monthly spend (INR)",
        "last_login_days": "Churn vs days since last login",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.ravel(), prep.NUMERIC_FEATURES):
        sns.boxplot(data=data, x="status", y=col, order=LABELS, hue="status", palette=PALETTE,
                    legend=False, ax=ax, width=0.5)
        sns.stripplot(data=data, x="status", y=col, order=LABELS, color="black", size=5, ax=ax)
        ax.set_title(titles[col])
        ax.set_xlabel("Customer status")
        ax.set_ylabel(col)
    fig.tight_layout()
    _save(fig, filename)
    return fig


def plot_churn_rate_by_plan(df: pd.DataFrame, filename: str | None = "churn_rate_by_plan.png"):
    summary = df.groupby("plan_type")[prep.TARGET].agg(["mean", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=summary, x="plan_type", y="mean", hue="plan_type", palette="viridis", legend=False, ax=ax)
    for i, row in summary.iterrows():
        ax.annotate(f"{row['mean']:.0%}\n(n={int(row['count'])})", (i, row["mean"]),
                    ha="center", va="bottom")
    ax.set_ylim(0, 1.2)
    ax.set_title("Churn rate by subscription plan")
    ax.set_xlabel("Plan type")
    ax.set_ylabel("Churn rate")
    _save(fig, filename)
    return fig


# ----------------------------------------------------------------------------- model plots
def plot_model_comparison(baseline_cv: pd.DataFrame, tuned_cv: pd.DataFrame, comparison: pd.DataFrame,
                          filename: str | None = "model_comparison.png"):
    """Dashboard of CV-based comparisons (no test-set information is used)."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))

    def grouped(ax, table, title):
        table[[f"cv_{m}" for m in metrics]].rename(columns=lambda c: c[3:]).plot.bar(ax=ax, rot=20)
        ax.set_title(title)
        ax.set_ylabel("Mean CV score")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8, loc="lower right")

    grouped(axes[0, 0], baseline_cv.set_index("model"), "1. Baseline models (CV mean)")
    grouped(axes[0, 1], tuned_cv.set_index("model"), "2. Tuned models (CV mean)")

    tuned = comparison[comparison["Tuned CV F1-score"].notna()]
    axes[0, 2].bar(tuned["Model Name"], tuned["Tuned CV F1-score"], yerr=tuned["CV Standard Deviation"],
                   capsize=5, color="#4C78A8")
    axes[0, 2].set_title("3. Tuned CV F1-score (± std across folds)")
    axes[0, 2].set_ylabel("F1-score")
    axes[0, 2].set_ylim(0, 1.15)
    axes[0, 2].tick_params(axis="x", rotation=20)

    x = np.arange(len(comparison))
    axes[1, 0].bar(x - 0.2, comparison["Baseline CV F1-score"], 0.4, label="Baseline", color="#9ecae9")
    axes[1, 0].bar(x + 0.2, comparison["Tuned CV F1-score"], 0.4, label="Tuned", color="#E45756")
    axes[1, 0].set_xticks(x, comparison["Model Name"], rotation=20)
    axes[1, 0].set_title("4. Baseline vs tuned CV F1-score")
    axes[1, 0].set_ylabel("F1-score")
    axes[1, 0].set_ylim(0, 1.15)
    axes[1, 0].legend()

    axes[1, 1].bar(x - 0.2, comparison["Training Time (s)"], 0.4, label="Training (baseline fit)", color="#72B7B2")
    axes[1, 1].bar(x + 0.2, comparison["Tuning Time (s)"].fillna(0), 0.4, label="Grid-search tuning", color="#F58518")
    axes[1, 1].set_xticks(x, comparison["Model Name"], rotation=20)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("5. Training vs tuning time (log scale)")
    axes[1, 1].set_ylabel("Seconds")
    axes[1, 1].legend()
    axes[1, 2].axis("off")
    axes[1, 2].text(0.0, 0.5, "Dummy baseline is a reference only\n(not eligible as champion).\n\n"
                    "All scores come from stratified CV on the\ntraining split; the test set is not used.",
                    fontsize=11, va="center")
    fig.suptitle("Model comparison dashboard (cross-validation on training data)", fontsize=15)
    fig.tight_layout()
    _save(fig, filename)
    return fig


def plot_test_metrics(test_df: pd.DataFrame, filename: str | None = "test_metrics.png"):
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 5))
    test_df[cols].plot.bar(ax=ax, rot=20)
    ax.set_title("Final test-set metrics (tiny test set - interpret with great caution)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right")
    _save(fig, filename)
    return fig


def plot_roc_curves(outputs: dict[str, dict], y_true, title: str, filename: str | None = None):
    """Combined ROC curves from stored probabilities."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, out in outputs.items():
        if out["y_proba"] is None:
            continue
        fpr, tpr, _ = roc_curve(y_true, out["y_proba"])
        auc = roc_auc_score(y_true, out["y_proba"])
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.50)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    _save(fig, filename)
    return fig


def plot_confusion_matrices(cms: dict[str, np.ndarray], title: str, filename: str | None = None):
    fig, axes = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    _save(fig, filename)
    return fig


# ----------------------------------------------------------------------------- interpretability
def get_feature_names(pipeline) -> list[str]:
    """Transformed feature names from the fitted ColumnTransformer."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in names]


def get_feature_importance(pipeline) -> pd.DataFrame:
    """feature_importances_ for tree models, coefficients for linear models."""
    model = pipeline.named_steps["model"]
    names = get_feature_names(pipeline)
    if hasattr(model, "feature_importances_"):
        return (pd.DataFrame({"feature": names, "importance": model.feature_importances_,
                              "coefficient": np.nan, "method": "feature_importances_"})
                .sort_values("importance", ascending=False).reset_index(drop=True))
    if hasattr(model, "coef_"):
        coef = np.ravel(model.coef_)
        return (pd.DataFrame({"feature": names, "importance": np.abs(coef), "coefficient": coef,
                              "method": "logistic coefficient"})
                .sort_values("importance", ascending=False).reset_index(drop=True))
    raise ValueError(f"{type(model).__name__} exposes neither feature_importances_ nor coef_.")


def get_permutation_importance(pipeline, X, y, scoring: str = "accuracy", n_repeats: int = 30) -> pd.DataFrame:
    """Permutation importance on the ORIGINAL (pre-encoding) features, computed on training data."""
    result = permutation_importance(pipeline, X, y, scoring=scoring, n_repeats=n_repeats,
                                    random_state=prep.RANDOM_STATE)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def plot_feature_importance(importance: pd.DataFrame, model_name: str, permutation: pd.DataFrame | None = None,
                            filename: str | None = "feature_importance.png"):
    ncols = 2 if permutation is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
    axes = np.atleast_1d(axes)
    method = importance["method"].iloc[0]
    ordered = importance.sort_values("importance")
    colors = "#4C78A8"
    if ordered["coefficient"].notna().all():
        colors = ["#E45756" if c > 0 else "#4C78A8" for c in ordered["coefficient"]]
    axes[0].barh(ordered["feature"], ordered["importance"], color=colors)
    axes[0].set_title(f"{model_name}: {method}")
    axes[0].set_xlabel("Importance" if method == "feature_importances_" else "|coefficient| (red = raises churn odds)")
    if permutation is not None:
        perm = permutation.sort_values("importance_mean")
        axes[1].barh(perm["feature"], perm["importance_mean"], xerr=perm["importance_std"], color="#72B7B2")
        axes[1].set_title("Permutation importance (training data, accuracy drop)")
        axes[1].set_xlabel("Mean decrease in accuracy")
    fig.suptitle("Feature importance of the champion model (tiny dataset: unstable, not causal)", y=1.02)
    fig.tight_layout()
    _save(fig, filename)
    return fig
