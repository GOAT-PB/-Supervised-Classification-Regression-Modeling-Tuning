"""Data loading, validation, splitting and the leak-free preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.33

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "customer-churn-training.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

ID_COLUMN = "customer_id"
TARGET = "churned"
NUMERIC_FEATURES = ["tenure_months", "support_tickets", "monthly_spend_inr", "last_login_days"]
CATEGORICAL_FEATURES = ["plan_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_MAPPING = {0: "Customer retained", 1: "Customer churned"}


def ensure_output_dirs() -> None:
    """Create every output directory the project writes to."""
    for folder in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the churn CSV with a clear error if it is missing or empty."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place 'customer-churn-training.csv' in the data/ folder."
        )
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return df


def validate_data(df: pd.DataFrame) -> dict[str, Any]:
    """Check columns, missing values, duplicates, invalid values and class balance.

    Raises ValueError for problems that make modelling impossible (missing columns,
    non-binary target). Everything else is reported in the returned dictionary.
    """
    expected = [ID_COLUMN, *FEATURES, TARGET]
    missing_columns = [c for c in expected if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    invalid_target = int((~df[TARGET].isin([0, 1])).sum())
    if invalid_target:
        raise ValueError(f"Target '{TARGET}' must contain only 0/1; found {invalid_target} invalid values.")

    invalid_values: dict[str, int] = {}
    for col in NUMERIC_FEATURES:
        numeric = pd.to_numeric(df[col], errors="coerce")
        not_numeric = int((numeric.isna() & df[col].notna()).sum())
        negative = int((numeric < 0).sum())
        invalid_values[col] = not_numeric + negative

    counts = df[TARGET].value_counts().sort_index()
    minority, majority = int(counts.min()), int(counts.max())
    return {
        "shape": df.shape,
        "unexpected_columns": [c for c in df.columns if c not in expected],
        "missing_values": df[expected].isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=FEATURES + [TARGET]).sum()),
        "invalid_numeric_values": invalid_values,
        "class_counts": {int(k): int(v) for k, v in counts.items()},
        "class_percent": {int(k): round(100 * v / len(df), 1) for k, v in counts.items()},
        "imbalance_ratio_majority_to_minority": round(majority / minority, 2),
        "plan_types": sorted(df[CATEGORICAL_FEATURES[0]].dropna().unique().tolist()),
    }


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing: median-impute + scale numerics, mode-impute + one-hot categoricals."""
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def split_data(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split; `customer_id` is dropped (identifier, not a feature)."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    for name, part in (("training", y_train), ("testing", y_test)):
        if part.nunique() < 2:
            raise ValueError(f"The {name} set contains only one class; change test_size.")
    return X_train, X_test, y_train, y_test


def max_valid_folds(y_train: pd.Series, upper: int = 5) -> int:
    """Largest stratified fold count where every validation fold can hold both classes."""
    folds = min(upper, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Minority class has fewer than 2 training samples; cross-validation is impossible.")
    return folds
