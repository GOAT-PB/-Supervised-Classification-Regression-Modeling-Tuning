# Customer Churn Prediction – Supervised Classification Modeling & Tuning

> **RabTech Academy Internship – Task 04.** Educational proof of concept built on a **12-record** dataset. Results are *not* evidence of production readiness.

## Project overview
End-to-end, reproducible ML project: validate and explore a small churn dataset, build leak-free scikit-learn pipelines, train and compare four classifiers (plus a dummy baseline), tune them with `GridSearchCV` + stratified CV, pick a champion from **validation metrics only**, evaluate once on an untouched test set, serialize the full pipeline with Joblib, and expose a validated prediction script.

## Problem statement
Predict whether a customer churns (`churned = 1`) or stays (`0`) from `tenure_months`, `support_tickets`, `monthly_spend_inr`, `last_login_days` and `plan_type`. F1-score is the primary selection metric because both missed churners (false negatives) and wasted retention offers (false positives) are costly.

## Internship task objective
Train ≥ 4 distinct architectures on a preprocessed training set, optimise hyperparameters with GridSearchCV/Optuna and stratified K-fold, evaluate with precision, recall, F1, ROC-AUC and confusion matrix, choose the champion on validation metrics, and submit a notebook with a comparison table, ROC-AUC curves and a serialized model.

## Dataset description
`data/customer-churn-training.csv`: 12 customers, 7 retained / 5 churned, no missing values or duplicates. `customer_id` is dropped (identifier). Provenance is unverified. See [DATA_CARD.md](DATA_CARD.md). The supplied "data card template" HTML turned out to be a generic RabTech Academy web page, so a standard data card was written.

## Technologies used
Python 3.11+, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib, Jupyter.

## Machine learning workflow
```mermaid
flowchart TD
    A[Load CSV] --> B[Validate: columns, NaN, duplicates, target, imbalance]
    B --> C[EDA and plots]
    C --> D[Drop customer_id, split X / y]
    D --> E[Stratified train/test split 67/33, seed 42]
    E --> F[Training set]
    E --> G[Test set - locked]
    F --> H[Pipeline: ColumnTransformer + estimator]
    H --> I[Baseline CV for 5 models]
    H --> J[GridSearchCV, 3-fold stratified, multi-metric, F1 refit]
    I --> K[CV comparison and out-of-fold ROC / confusion matrices]
    J --> K
    K --> L[Champion selection rule on CV only]
    L --> M[Final one-time test evaluation]
    G --> M
    M --> N[Feature importance]
    N --> O[Joblib pipeline + metadata JSON]
    O --> P[predict.py with input validation]
```

## Model architectures
| Model | Idea |
|---|---|
| Dummy (reference) | Predicts from class priors; the floor every model must beat |
| Logistic Regression | Weighted sum of features → probability; interpretable coefficients |
| Decision Tree | Chain of yes/no rules; readable but overfits |
| Random Forest | Average of many randomised trees; lower variance |
| XGBoost | Sequentially boosted shallow trees; powerful but many knobs |

Every model is a `Pipeline([ColumnTransformer, estimator])`, so preprocessing (median imputation + scaling for numerics, mode imputation + one-hot for `plan_type`) is re-fitted inside every CV fold – no leakage.

## Hyperparameter tuning methodology
- `GridSearchCV` with `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`. With 8 training rows (3 churned) the minority-class count caps the folds at 3; every fold contains both classes (verified in code).
- Scoring: accuracy, precision, recall, F1, ROC-AUC, balanced accuracy (`zero_division=0`). Refit on F1; ties broken by ROC-AUC, then lower F1 std, then grid order.
- Grids follow the task suggestions. Adjustment: Logistic Regression uses `lbfgs`/`liblinear` (both L2); XGBoost adds `min_child_weight ∈ {0, 1}` because the default (1) blocks all splits on ~5 rows per fold, which made default XGBoost predict only the class prior (baseline F1 = 0).
- The test set is never used for tuning, selection or thresholds.

## Model comparison (actual results)
| Model | Baseline CV F1 | Tuned CV F1 (± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Train time (s) | Tuning time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Dummy Baseline | 0.00 | — (± 0.00) | 0.50 | 0.00 | 0.00 | 0.00 | 0.50 | 0.011 | — |
| Logistic Regression 🏆 | 1.00 | 1.00 (± 0.00) | 0.75 | 0.67 | 1.00 | 0.80 | 1.00 | 0.009 | 1.5 |
| Decision Tree | 1.00 | 1.00 (± 0.00) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.008 | 2.5 |
| Random Forest | 1.00 | 1.00 (± 0.00) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.075 | 15.3 |
| XGBoost | 0.00 | 0.83 (± 0.24) | 0.75 | 0.67 | 1.00 | 0.80 | 1.00 | 0.015 | 11.1 |

*Training time = fit of the default pipeline; tuning time = whole grid search. Test set = 4 customers.*

Best hyperparameters:

| Model | Best parameters |
|---|---|
| Logistic Regression | `{"C": 0.01, "class_weight": null, "solver": "liblinear"}` |
| Decision Tree | `{"criterion": "gini", "max_depth": 1, "min_samples_leaf": 1, "min_samples_split": 2}` |
| Random Forest | `{"class_weight": null, "max_depth": 2, "min_samples_leaf": 1, "n_estimators": 50}` |
| XGBoost | `{"learning_rate": 0.1, "max_depth": 1, "min_child_weight": 0, "n_estimators": 25, "subsample": 0.8}` |

## Evaluation visualizations
| | |
|---|---|
| ![](reports/figures/model_comparison.png) | ![](reports/figures/roc_auc_curves.png) |
| ![](reports/figures/confusion_matrices.png) | ![](reports/figures/feature_importance.png) |
| ![](reports/figures/correlation_heatmap.png) | ![](reports/figures/class_distribution.png) |

Extra figures: `roc_auc_curves_cv.png`, `confusion_matrices_cv.png` (out-of-fold, training data), `test_metrics.png`, and EDA plots.

## Champion model details
- **Selected:** Logistic Regression (best observed in this experiment – not necessarily best for deployment).
- **Rule (fixed before test evaluation):** keep models within 0.01 of the best mean CV F1, then prefer higher CV ROC-AUC → lower F1 std → lower complexity. Logistic Regression, Decision Tree and Random Forest tied at CV F1 = 1.00 and Logistic Regression won on simplicity/interpretability.
- **Hyperparameters:** `{"C": 0.01, "class_weight": null, "solver": "liblinear"}`
- **CV (3-fold):** F1 1.00, ROC-AUC 1.00.
- **Test (n=4):** accuracy 0.75, precision 0.67, recall 1.00, F1 0.80, ROC-AUC 1.00 (one false positive).
- The Decision Tree and Random Forest scored higher on the 4-row test set, but the champion was **not** changed after seeing test results – differences on 4 customers are noise.
- **Strengths:** simple, stable, interpretable. **Limitations:** strong regularisation (C = 0.01) pushes probabilities close to 0.5 (poorly calibrated). **Overfitting risk:** high; 8 training rows.

## Folder structure
```
customer-churn-prediction/
├── data/customer-churn-training.csv
├── notebooks/customer_churn_modeling.ipynb
├── src/ (__init__.py, preprocessing.py, train.py, evaluate.py, predict.py)
├── models/ (champion_model.joblib, model_metadata.json)
├── reports/ (model_comparison.csv, figures/*.png)
├── README.md  DATA_CARD.md  requirements.txt  .gitignore
```

## Installation
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
**Google Colab:** upload/unzip the project, then in a cell run `%cd customer-churn-prediction` and `!pip install -r requirements.txt`.

## Notebook execution
Open `notebooks/customer_churn_modeling.ipynb` in VS Code or Jupyter and choose *Run All*. The first cell finds the project root automatically. Executing the notebook regenerates the figures, `reports/model_comparison.csv`, the model and the metadata.

## Model training (script)
```bash
python -m src.train        # run from the project root
```
The saved `.joblib` was created with scikit-learn 1.9.1; if you use another version and see a version warning, simply re-run training.

## Prediction
```bash
python -m src.predict --tenure_months 12 --support_tickets 3 --monthly_spend_inr 999 --last_login_days 15 --plan_type Standard
python -m src.predict --json customer.json
```
```python
from src.predict import predict_customer
predict_customer({"tenure_months": 12, "support_tickets": 3, "monthly_spend_inr": 999,
                  "last_login_days": 15, "plan_type": "Standard"})
```
Output: `Prediction: Customer likely to churn / stay` and the real `Churn Probability` from `predict_proba`. Unknown plan names are ignored by the encoder (with a warning), missing values are imputed with training statistics, and invalid input raises a clear error.

## Responsible AI considerations
Do not use this model for real customer decisions. No demographic data exists, so fairness cannot be assessed; features such as spend or plan could proxy for sensitive factors. Dataset provenance is unverified. Predictions are uncalibrated probabilities. See [DATA_CARD.md](DATA_CARD.md).

## Limitations
- 12 rows: 3-fold CV, 4-row test set; all metrics are highly unstable.
- Classes are almost perfectly separable in this sample (e.g. every Basic customer churned), so perfect CV scores do not imply real-world skill.
- Tuned CV scores are optimistic (best-of-many on the same folds); nested CV was not used.
- Feature importance shows association, not causation.

## Future improvements
More (real, documented) data; nested/repeated CV; probability calibration and cost-based threshold selection; richer features; drift monitoring; a fairness audit.

## Conclusion
The project delivers a complete, leak-free, reproducible workflow and a serialized champion pipeline (**Logistic Regression**). The honest takeaway is about the *method*: with 12 customers the numbers illustrate the process but cannot demonstrate reliable churn prediction.
