"""Model training, hyperparameter tuning, champion selection and artifact saving.

Run end-to-end from the project root:  python -m src.train
"""
from __future__ import annotations

import json
import platform
from datetime import date
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import evaluate as ev
from src import preprocessing as prep

RS = prep.RANDOM_STATE
DUMMY_NAME = "Dummy Baseline"
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
# Used only as the LAST tie-breaker (simpler / more interpretable model wins).
COMPLEXITY = {"Logistic Regression": 1, "Decision Tree": 2, "Random Forest": 3, "XGBoost": 4}
F1_TIE_TOLERANCE = 0.01

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
}
METRICS = list(SCORING)

MODEL_DESCRIPTIONS = {
    DUMMY_NAME: ("Always predicts from the class priors, ignoring all features.",
                 "Reference floor: any real model must beat it to be useful."),
    "Logistic Regression": ("Learns a weighted sum of the features and squashes it into a 0-1 churn probability.",
                            "Fast, stable on tiny data, and its coefficients are easy to explain."),
    "Decision Tree": ("Asks a chain of yes/no questions about the features (e.g. 'last login > 10 days?').",
                      "Captures non-linear rules and is fully readable, but overfits easily."),
    "Random Forest": ("Averages many decision trees trained on random subsets of rows and features.",
                      "Reduces single-tree variance and handles mixed feature types without scaling."),
    "XGBoost": ("Builds trees one after another, each correcting the mistakes of the previous ones.",
                "Often strongest on tabular data, but has many knobs and can overfit tiny samples."),
}


def get_models() -> dict[str, Any]:
    """Fresh, unfitted estimators with fixed seeds and CPU-only settings."""
    return {
        DUMMY_NAME: DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RS),
        "Decision Tree": DecisionTreeClassifier(random_state=RS),
        "Random Forest": RandomForestClassifier(random_state=RS, n_jobs=1),
        "XGBoost": XGBClassifier(random_state=RS, n_jobs=1, tree_method="hist",
                                 eval_metric="logloss", verbosity=0),
    }


def make_pipeline(estimator) -> Pipeline:
    """Preprocessing + estimator, so preprocessing is re-fitted inside every CV fold."""
    return Pipeline([("preprocessor", prep.build_preprocessor()), ("model", estimator)])


def get_param_grids() -> dict[str, dict[str, list]]:
    """Compact grids. Both LR solvers use the default L2 penalty, so they are compatible."""
    return {
        "Logistic Regression": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
            "model__solver": ["lbfgs", "liblinear"],
        },
        "Decision Tree": {
            "model__max_depth": [1, 2, 3, None],
            "model__min_samples_split": [2, 4],
            "model__min_samples_leaf": [1, 2],
            "model__criterion": ["gini", "entropy"],
        },
        "Random Forest": {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [2, 3, None],
            "model__min_samples_leaf": [1, 2],
            "model__class_weight": [None, "balanced"],
        },
        "XGBoost": {
            "model__n_estimators": [25, 50, 100],
            "model__max_depth": [1, 2, 3],
            "model__learning_rate": [0.01, 0.1, 0.2],
            "model__subsample": [0.8, 1.0],
            # With ~5 rows per fold the default min_child_weight=1 forbids every split, so
            # XGBoost would just predict the class prior. 0 is added so splits are possible.
            "model__min_child_weight": [0, 1],
        },
    }


# ----------------------------------------------------------------------------- cross-validation
def make_cv(y_train: pd.Series) -> StratifiedKFold:
    """Stratified CV with the largest fold count the minority class allows (max 5)."""
    return StratifiedKFold(n_splits=prep.max_valid_folds(y_train), shuffle=True, random_state=RS)


def verify_folds(cv: StratifiedKFold, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Confirm every training AND validation fold contains both classes."""
    rows = []
    for i, (tr, va) in enumerate(cv.split(X_train, y_train), start=1):
        ytr, yva = y_train.iloc[tr], y_train.iloc[va]
        if ytr.nunique() < 2 or yva.nunique() < 2:
            raise ValueError(f"Fold {i} is missing a class; reduce the number of folds.")
        rows.append({"fold": i, "train_size": len(tr), "train_churned": int(ytr.sum()),
                     "val_size": len(va), "val_churned": int(yva.sum()),
                     "val_retained": int((yva == 0).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- baselines
def fit_baselines(X_train, y_train):
    """Fit default-parameter pipelines on training data only and time each fit."""
    fitted, times = {}, {}
    for name, estimator in get_models().items():
        pipe = make_pipeline(estimator)
        start = perf_counter()
        pipe.fit(X_train, y_train)
        times[name] = perf_counter() - start
        fitted[name] = pipe
    return fitted, times


def cross_validate_baselines(X_train, y_train, cv, train_times: dict[str, float]) -> pd.DataFrame:
    """Mean CV metrics for each default-parameter pipeline."""
    rows = []
    for name, estimator in get_models().items():
        res = cross_validate(make_pipeline(estimator), X_train, y_train, cv=cv, scoring=SCORING,
                             n_jobs=1, error_score="raise")
        row = {"model": name, "train_time_s": train_times[name]}
        for metric in METRICS:
            row[f"cv_{metric}"] = res[f"test_{metric}"].mean()
            row[f"cv_{metric}_std"] = res[f"test_{metric}"].std()
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tuning
def tie_aware_refit(cv_results: dict) -> int:
    """Pick the best grid candidate: highest mean F1, then highest ROC-AUC, then lowest F1 std,
    then the first candidate in grid order. Uses CV results only (never the test set)."""
    f1 = np.round(np.asarray(cv_results["mean_test_f1"], dtype=float), 10)
    auc = np.round(np.nan_to_num(np.asarray(cv_results["mean_test_roc_auc"], dtype=float)), 10)
    std = np.round(np.asarray(cv_results["std_test_f1"], dtype=float), 10)
    order = np.lexsort((np.arange(len(f1)), std, -auc, -f1))  # last key is the primary key
    return int(order[0])


def tune_models(X_train, y_train, cv):
    """GridSearchCV (multi-metric, refit with tie-aware rule) for the four main models."""
    grids = get_param_grids()
    searches: dict[str, GridSearchCV] = {}
    rows = []
    for name in MODEL_NAMES:
        search = GridSearchCV(make_pipeline(get_models()[name]), grids[name], scoring=SCORING,
                              refit=tie_aware_refit, cv=cv, n_jobs=1, error_score="raise")
        start = perf_counter()
        search.fit(X_train, y_train)
        elapsed = perf_counter() - start
        idx = search.best_index_
        res = search.cv_results_
        row = {
            "model": name,
            "best_params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "n_candidates": len(res["params"]),
            "tuning_time_s": elapsed,
        }
        for metric in METRICS:
            row[f"cv_{metric}"] = float(res[f"mean_test_{metric}"][idx])
            row[f"cv_{metric}_std"] = float(res[f"std_test_{metric}"][idx])
        rows.append(row)
        searches[name] = search
    return searches, pd.DataFrame(rows)


def cv_predictions(searches: dict[str, GridSearchCV], X_train, y_train, cv) -> dict[str, dict]:
    """Out-of-fold predictions of each tuned pipeline (training data only)."""
    out = {}
    for name, search in searches.items():
        est = clone(search.best_estimator_)
        proba = cross_val_predict(est, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        pred = cross_val_predict(clone(search.best_estimator_), X_train, y_train, cv=cv)
        out[name] = {"y_pred": pred, "y_proba": proba}
    return out


# ----------------------------------------------------------------------------- champion
def select_champion(tuned_df: pd.DataFrame) -> dict[str, Any]:
    """Select the champion from CV results only.

    Rule (fixed BEFORE any test-set evaluation):
      1. Keep models whose mean CV F1 is within F1_TIE_TOLERANCE of the best mean CV F1.
      2. Among them prefer higher mean CV ROC-AUC, then lower CV F1 std (more stable),
         then lower model complexity (simpler / more interpretable).
    """
    best_f1 = tuned_df["cv_f1"].max()
    tied = tuned_df[tuned_df["cv_f1"] >= best_f1 - F1_TIE_TOLERANCE].copy()
    tied["complexity"] = tied["model"].map(COMPLEXITY)
    tied["auc_key"] = -tied["cv_roc_auc"].round(4)
    tied["std_key"] = tied["cv_f1_std"].round(4)
    ranked = tied.sort_values(["auc_key", "std_key", "complexity"])
    winner = ranked.iloc[0]["model"]
    reasons = [f"Highest mean CV F1 = {best_f1:.3f}; {len(tied)} model(s) within {F1_TIE_TOLERANCE} of it: "
               f"{', '.join(tied['model'])}."]
    if len(tied) > 1:
        reasons.append("Tie-break order: higher CV ROC-AUC, then lower CV F1 std, then lower complexity.")
    reasons.append(f"Selected: {winner}.")
    return {"name": winner, "candidates": tied["model"].tolist(), "explanation": " ".join(reasons)}


# ----------------------------------------------------------------------------- comparison
def build_comparison(baseline_cv: pd.DataFrame, tuned_df: pd.DataFrame, test_df: pd.DataFrame,
                     champion: str) -> pd.DataFrame:
    """One row per model with CV, test, timing and hyperparameter information."""
    base = baseline_cv.set_index("model")
    tuned = tuned_df.set_index("model")
    rows = []
    for name in [DUMMY_NAME, *MODEL_NAMES]:
        is_tuned = name in tuned.index
        rows.append({
            "Model Name": name,
            "Baseline CV F1-score": base.loc[name, "cv_f1"],
            "Tuned CV F1-score": tuned.loc[name, "cv_f1"] if is_tuned else np.nan,
            "CV Standard Deviation": tuned.loc[name, "cv_f1_std"] if is_tuned else base.loc[name, "cv_f1_std"],
            "Test Accuracy": test_df.loc[name, "accuracy"],
            "Test Precision": test_df.loc[name, "precision"],
            "Test Recall": test_df.loc[name, "recall"],
            "Test F1-score": test_df.loc[name, "f1"],
            "Test ROC-AUC": test_df.loc[name, "roc_auc"],
            "Test Balanced Accuracy": test_df.loc[name, "balanced_accuracy"],
            "Training Time (s)": base.loc[name, "train_time_s"],
            "Tuning Time (s)": tuned.loc[name, "tuning_time_s"] if is_tuned else np.nan,
            "Best Hyperparameters": json.dumps(tuned.loc[name, "best_params"]) if is_tuned else "N/A (reference)",
            "Champion": name == champion,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- artifacts
def _builtin(obj):
    """JSON-friendly conversion of numpy / pandas scalars."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


LIMITATIONS = [
    "Only 12 customer records (8 train / 4 test): all metrics have very high variance.",
    "Test-set scores on 4 customers cannot prove reliability; a single customer changes accuracy by 25 points.",
    "Provenance of the dataset is unverified; it may be synthetic or illustrative.",
    "plan_type separates churners from non-churners almost perfectly in this sample, so perfect scores "
    "are likely to reflect the tiny, easy sample rather than real-world performance.",
    "Feature importance reflects association in 12 rows, not causation.",
    "Educational proof of concept - not validated for production use or business decisions.",
]


def build_metadata(champion: str, tuned_df: pd.DataFrame, test_df: pd.DataFrame, n_records: int,
                   n_train: int, n_test: int, n_folds: int, explanation: str) -> dict[str, Any]:
    row = tuned_df.set_index("model").loc[champion]
    return {
        "champion_model": champion,
        "selection_rule": explanation,
        "best_hyperparameters": row["best_params"],
        "expected_input_features": {
            "numerical": prep.NUMERIC_FEATURES,
            "categorical": prep.CATEGORICAL_FEATURES,
        },
        "excluded_columns": [prep.ID_COLUMN],
        "target": prep.TARGET,
        "target_mapping": {str(k): v for k, v in prep.TARGET_MAPPING.items()},
        "cross_validation": {
            "folds": n_folds,
            "metrics_mean": {m: float(row[f"cv_{m}"]) for m in METRICS},
            "metrics_std": {m: float(row[f"cv_{m}_std"]) for m in METRICS},
        },
        "test_metrics": {k: (None if pd.isna(v) else float(v)) for k, v in test_df.loc[champion].items()},
        "dataset_size": {"records": n_records, "train": n_train, "test": n_test},
        "random_seed": RS,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "training_date": date.today().isoformat(),
        "known_limitations": LIMITATIONS,
    }


def save_artifacts(champion_pipeline: Pipeline, metadata: dict, comparison: pd.DataFrame) -> dict[str, Any]:
    """Save model, metadata and comparison table; reload the model and verify identical predictions."""
    prep.ensure_output_dirs()
    model_path = prep.MODELS_DIR / "champion_model.joblib"
    joblib.dump(champion_pipeline, model_path)
    (prep.MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=_builtin), encoding="utf-8")
    comparison.to_csv(prep.REPORTS_DIR / "model_comparison.csv", index=False)
    return {"model_path": model_path}


def verify_serialization(original: Pipeline, X) -> dict[str, bool]:
    """Reload the saved pipeline and compare labels and probabilities with the in-memory one."""
    reloaded = joblib.load(prep.MODELS_DIR / "champion_model.joblib")
    return {
        "labels_identical": bool(np.array_equal(original.predict(X), reloaded.predict(X))),
        "probabilities_identical": bool(np.array_equal(original.predict_proba(X), reloaded.predict_proba(X))),
    }


# ----------------------------------------------------------------------------- orchestration
def main() -> None:
    """Run the full workflow and write every artifact (same logic as the notebook)."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    prep.ensure_output_dirs()
    df = prep.load_data()
    prep.validate_data(df)
    X_train, X_test, y_train, y_test = prep.split_data(df)
    cv = make_cv(y_train)
    folds = verify_folds(cv, X_train, y_train)
    print(f"Train={len(X_train)} Test={len(X_test)} | {cv.n_splits}-fold stratified CV\n{folds}\n")

    fitted, times = fit_baselines(X_train, y_train)
    baseline_cv = cross_validate_baselines(X_train, y_train, cv, times)
    searches, tuned_df = tune_models(X_train, y_train, cv)
    champion = select_champion(tuned_df)  # locked BEFORE touching the test set
    print(champion["explanation"])

    # ---- test set is used for the first time below (reporting only)
    final_models = {DUMMY_NAME: fitted[DUMMY_NAME], **{n: s.best_estimator_ for n, s in searches.items()}}
    test_df, cms, _, test_out = ev.evaluate_models(final_models, X_test, y_test)
    comparison = build_comparison(baseline_cv, tuned_df, test_df, champion["name"])
    print(comparison.drop(columns=["Best Hyperparameters"]).round(3).to_string(index=False))

    oof = cv_predictions(searches, X_train, y_train, cv)
    ev.plot_class_distribution(df)
    ev.plot_correlation_heatmap(df)
    ev.plot_model_comparison(baseline_cv, tuned_df, comparison)
    ev.plot_test_metrics(test_df.loc[MODEL_NAMES])
    ev.plot_roc_curves({n: test_out[n] for n in MODEL_NAMES}, y_test, "ROC curves - test set", "roc_auc_curves.png")
    ev.plot_roc_curves(oof, y_train, "ROC curves - out-of-fold CV (training data)", "roc_auc_curves_cv.png")
    ev.plot_confusion_matrices({n: cms[n] for n in MODEL_NAMES}, "Confusion matrices - test set",
                               "confusion_matrices.png")
    champ_pipe = searches[champion["name"]].best_estimator_
    ev.plot_feature_importance(ev.get_feature_importance(champ_pipe), champion["name"],
                               ev.get_permutation_importance(champ_pipe, X_train, y_train))
    plt.close("all")

    metadata = build_metadata(champion["name"], tuned_df, test_df, len(df), len(X_train), len(X_test),
                              cv.n_splits, champion["explanation"])
    save_artifacts(champ_pipe, metadata, comparison)
    print("Serialization check:", verify_serialization(champ_pipe, X_test))


if __name__ == "__main__":
    main()
