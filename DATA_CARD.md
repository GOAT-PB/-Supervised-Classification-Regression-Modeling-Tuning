# Data Card – Customer Churn Training Data

## Template check
The attached file `responsible-data-card-template(1).htm` was inspected. It is **not a data-card template**: it is a saved marketing web page for RabTech Academy's free online internship programmes (enrolment text, list of internship tracks). It contains no data-card fields, so a standard responsible data card was written instead.

## Dataset name
`customer-churn-training.csv` (supplied as `customer-churn-training (1).csv`)

## Dataset source
**Not verified.** No provenance, collection method, licence or owner was supplied. It may be synthetic or illustrative; this is not confirmed either way.

## Dataset description
A small table with one row per customer, describing usage/support behaviour and whether the customer churned.

## Number of records
12 customers (7 retained = 58.3 %, 5 churned = 41.7 %). Imbalance ratio 1.4 : 1. No missing values, no duplicate rows, no duplicate customer IDs, no negative or non-numeric values (checked in the notebook).

## Feature descriptions
| Column | Type | Description | Used as feature |
|---|---|---|---|
| `customer_id` | string | Customer identifier (C001–C012) | No (identifier) |
| `tenure_months` | integer | Months the customer has been subscribed | Yes |
| `support_tickets` | integer | Number of support tickets raised | Yes |
| `monthly_spend_inr` | integer | Monthly spend in Indian rupees | Yes |
| `last_login_days` | integer | Days since last login | Yes |
| `plan_type` | categorical | Subscription plan: Basic (5 customers), Standard (4), Pro (3) | Yes |
| `churned` | binary | **Target.** 0 = customer retained, 1 = customer churned | Target |

Exact definitions (e.g. time window for tickets, how "churn" is defined) were not provided.

## Target variable
`churned` (0 = retained, 1 = churned). Positive class for all metrics: churned = 1.

## Intended use
- Educational demonstration of a supervised-classification workflow (preprocessing pipelines, stratified cross-validation, hyperparameter tuning, model comparison, serialization) for the RabTech Academy internship task.

## Inappropriate uses
- Making real retention, pricing, marketing or customer-treatment decisions.
- Claiming general churn-prediction accuracy or publishing the metrics as evidence of model quality.
- Any decision about an individual person, or any use that treats the model output as fact.

## Data quality limitations
- Only 12 rows; 8 used for training and 4 for testing.
- In this sample every Basic customer churned and every Pro/Standard customer was retained, and all numerical features differ sharply between groups, so the classes are almost perfectly separable. This is unusual for real churn data.
- Unknown collection period, definitions, and labelling process.

## Privacy considerations
- Contains only pseudonymous IDs and behavioural attributes; no names, contact details or demographics.
- Real customer data would require consent, a lawful basis, minimisation and access controls. Drop the identifier column before modelling (as done here).
- Re-identification risk cannot be assessed because provenance is unknown.

## Potential bias
- No demographic or protected attributes are present, so group fairness **cannot be assessed**; absence of those columns does not mean the model is unbiased (e.g. `monthly_spend_inr` or `plan_type` could proxy for income or region).
- Selection bias is unknown: it is not stated how the 12 customers were chosen.
- No claim is made about any demographic group.

## Small-sample limitations
- Cross-validation is limited to 3 folds (minority class has 3 training samples); each validation fold holds 2–3 customers.
- One test customer changes test accuracy by 25 percentage points; metrics have very wide uncertainty.
- Tuned CV scores are optimistic because they are the best of many candidates evaluated on the same folds.
- No synthetic or duplicated rows were created to inflate performance.

## Recommendations for future data collection
- Collect hundreds to thousands of customers over a defined time window, with documented source, licence and churn definition.
- Record snapshot dates so features are measured *before* the churn outcome (avoid leakage).
- Add features such as contract type, payment failures, usage trends and acquisition channel; collect fairness-relevant attributes only where lawful and with consent.
- Maintain a time-based hold-out set and monitor drift after deployment.
