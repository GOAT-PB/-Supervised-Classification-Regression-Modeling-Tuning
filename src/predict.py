"""Predict customer churn with the serialized champion pipeline.

Examples (run from the project root):
    python -m src.predict --tenure_months 12 --support_tickets 3 --monthly_spend_inr 999 \
        --last_login_days 15 --plan_type Standard
    python -m src.predict --json customer.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # allow `python src/predict.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from src import preprocessing as prep

DEFAULT_MODEL_PATH = prep.MODELS_DIR / "champion_model.joblib"
EXAMPLE_CUSTOMER = {"tenure_months": 12, "support_tickets": 3, "monthly_spend_inr": 999,
                    "last_login_days": 15, "plan_type": "Standard"}


def load_model(path: Path = DEFAULT_MODEL_PATH):
    """Load the serialized preprocessing + estimator pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Train first with `python -m src.train`.")
    return joblib.load(path)


def known_plan_types(model) -> list[str]:
    """Plan categories the encoder saw during training."""
    encoder = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    return [str(c) for c in encoder.categories_[0]]


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, str) and value.strip() == "")


def validate_customer(record: dict[str, Any], plans: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Validate one customer record. Returns (clean_record, warnings); raises ValueError if invalid."""
    if not isinstance(record, dict):
        raise ValueError("Customer input must be a dictionary of feature names to values.")
    unknown = sorted(set(record) - set(prep.FEATURES))
    if unknown:
        raise ValueError(f"Unknown field(s): {unknown}. Expected fields: {prep.FEATURES}")

    clean: dict[str, Any] = {}
    warnings: list[str] = []
    for col in prep.NUMERIC_FEATURES:
        value = record.get(col)
        if _is_missing(value):
            clean[col] = np.nan
            warnings.append(f"'{col}' is missing; the training median will be used.")
            continue
        if isinstance(value, bool):
            raise ValueError(f"'{col}' must be a number, got a boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"'{col}' must be numeric, got {value!r}.") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"'{col}' must be a finite, non-negative number, got {value!r}.")
        clean[col] = number

    plan = record.get("plan_type")
    if _is_missing(plan):
        clean["plan_type"] = np.nan
        warnings.append("'plan_type' is missing; the most frequent training plan will be used.")
    else:
        text = str(plan).strip()
        match = next((p for p in plans if p.lower() == text.lower()), None)
        if match is None:
            warnings.append(f"Unseen plan_type {text!r} (known: {plans}); it is encoded as all zeros.")
            clean["plan_type"] = text
        else:
            clean["plan_type"] = match

    if all(isinstance(clean[c], float) and math.isnan(clean[c]) for c in prep.NUMERIC_FEATURES) \
            and not isinstance(clean["plan_type"], str):
        raise ValueError("All features are missing; provide at least one customer attribute.")
    return clean, warnings


def predict_customers(records: list[dict[str, Any]], model=None) -> list[dict[str, Any]]:
    """Predict churn for several customers. Probabilities come from model.predict_proba."""
    model = model or load_model()
    plans = known_plan_types(model)
    cleaned, all_warnings = [], []
    for i, record in enumerate(records):
        try:
            clean, warns = validate_customer(record, plans)
        except ValueError as exc:
            raise ValueError(f"Customer #{i + 1}: {exc}") from exc
        cleaned.append(clean)
        all_warnings.append(warns)

    frame = pd.DataFrame(cleaned, columns=prep.FEATURES)
    frame["plan_type"] = frame["plan_type"].astype(object).where(frame["plan_type"].notna(), np.nan)
    labels = model.predict(frame)
    probabilities = model.predict_proba(frame)[:, 1] if hasattr(model, "predict_proba") else [None] * len(frame)
    return [
        {
            "prediction": int(label),
            "label": "Customer likely to churn" if int(label) == 1 else "Customer likely to stay",
            "churn_probability": None if proba is None else float(proba),
            "warnings": warns,
        }
        for label, proba, warns in zip(labels, probabilities, all_warnings)
    ]


def predict_customer(record: dict[str, Any], model=None) -> dict[str, Any]:
    """Predict churn for one customer."""
    return predict_customers([record], model)[0]


def format_result(result: dict[str, Any]) -> str:
    lines = [f"Prediction: {result['label']}"]
    if result["churn_probability"] is not None:
        lines.append(f"Churn Probability: {result['churn_probability']:.4f}")
    lines += [f"Warning: {w}" for w in result["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict customer churn.")
    for col in prep.NUMERIC_FEATURES:
        parser.add_argument(f"--{col}", type=str, default=None)
    parser.add_argument("--plan_type", type=str, default=None)
    parser.add_argument("--json", type=Path, default=None, help="JSON file with one customer or a list.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    try:
        if args.json:
            data = json.loads(args.json.read_text(encoding="utf-8"))
            records = data if isinstance(data, list) else [data]
        else:
            record = {c: getattr(args, c) for c in prep.FEATURES if getattr(args, c) is not None}
            if not record:
                print("No customer supplied - using the built-in example customer:", EXAMPLE_CUSTOMER)
                record = dict(EXAMPLE_CUSTOMER)
            records = [record]
        for result in predict_customers(records, load_model(args.model)):
            print(format_result(result), end="\n\n")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
