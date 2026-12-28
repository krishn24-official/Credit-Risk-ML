# Credit Risk Prediction

[![tests](https://github.com/krishn24-official/Credit-Risk-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/krishn24-official/Credit-Risk-ML/actions/workflows/tests.yml)

Predicts the probability that a loan applicant will default, using an XGBoost model served
by a FastAPI backend with a small web UI.

**Live demo:** https://credit-risk-ml-hih2.onrender.com
(free hosting, so the first request after a quiet period can take up to a minute while the
server starts)

## Results

Measured on a held-out test set of 6,482 applicants that the model never saw during
training or tuning:

| Metric | XGBoost | Logistic regression baseline |
|---|---|---|
| ROC-AUC | **0.934** (95% CI 0.926–0.942) | 0.873 |
| PR-AUC | **0.888** (95% CI 0.876–0.901) | 0.722 |
| Gini | 0.868 | 0.746 |
| KS | 0.736 | 0.613 |
| Brier score (lower is better) | 0.056 | 0.102 |

The confidence intervals come from 1,000 bootstrap resamples of the test set. All numbers
are in [`models/model_card.json`](models/model_card.json) and at
[`/model-info`](https://credit-risk-ml-hih2.onrender.com/model-info).

## What makes it more than a notebook model

- **Monotonic constraints.** Risk can only go up with a worse loan grade, a higher interest
  rate, a larger loan, a lower income or a previous default. An unconstrained first version
  scored grade E as safer than grade D. A second version constrained the loan-to-income ratio
  but not the loan amount or income: asking for a 10% larger loan made 49% of test applicants
  look safer. Closing that gap cost 0.015 ROC-AUC (0.949 to 0.934). It is a deliberate trade:
  credit models are expected to behave in a way that can be explained.
- **Reasons for every score.** The API returns the factors that moved the score most, using
  SHAP values computed by XGBoost itself. Loan amount, income and their ratio are reported as
  one factor, because the model splits the credit between them almost arbitrarily.
- **Honest probabilities.** Scores are kept between 0.1% and 99.9%. An earlier version
  used class weights plus isotonic calibration and returned exactly 0% or 100% for 15.7% of
  applicants. Sigmoid calibration is now tested on a validation set and applied only if it
  improves log loss by at least 1% (it didn't, so none is applied).
- **Cost-based decision threshold.** The threshold is set from a business assumption:
  approving an applicant who defaults costs 5× as much as rejecting one who would have
  repaid, so threshold = 1 / (1 + 5) = 0.167. The trade-off for other cost ratios:

  | Cost ratio | Threshold | Precision | Recall | Approval rate |
  |---|---|---|---|---|
  | 1 | 0.500 | 0.973 | 0.734 | 83.5% |
  | 3 | 0.250 | 0.777 | 0.792 | 77.7% |
  | **5 (used)** | **0.167** | **0.642** | **0.826** | **71.9%** |
  | 8 | 0.111 | 0.532 | 0.877 | 63.9% |

- **No training/serving mismatch.** The API and the training code compute
  `loan_percent_income` with the same function, and apply the same data-validity rules.
- **Missing data kept, not dropped.** 887 applicants have no employment length, and they
  default more often (32% vs 22%). Dropping them would have made the test set easier than
  reality. They are imputed and flagged instead.
- **Reproducible.** One command retrains the model with a fixed seed. Two runs give
  identical results.
- **Validated API input.** Impossible values (negative age, unknown categories, a loan
  larger than income) are rejected with a clear error instead of producing a confident
  but meaningless score.

## Project structure

```
main.py                  FastAPI app: /predict, /health, /model-info, web UI
static/                  Web UI (HTML, CSS, JavaScript)
credit_risk/             Training package
  data.py                loading, cleaning, stratified 64/16/20 split
  features.py            feature lists, categories, monotonic constraints, preprocessing
  train.py               hyperparameter search, calibration check, threshold, model card
  evaluate.py            ROC-AUC, PR-AUC, KS, Brier, bootstrap confidence intervals
  model.py               probability clipping wrapper
  explain.py             reasons for a score (SHAP values)
models/                  Trained model and model card
tests/                   API and explanation tests (run on every push by GitHub Actions)
credit_risk.ipynb        First exploration: EDA and the original model
credit_risk_dataset.csv  Training data
```

## Run it locally

Python 3.13:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 for the web UI, or http://127.0.0.1:8000/docs for the API.

Retrain the model (about 2 minutes) and run the tests:

```bash
python -m credit_risk.train
pip install -r requirements-dev.txt
pytest
```

## API

```bash
curl -X POST https://credit-risk-ml-hih2.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 27, "person_income": 45000, "person_home_ownership": "RENT",
    "person_emp_length": 3, "loan_intent": "MEDICAL", "loan_grade": "C",
    "loan_amnt": 12000, "loan_int_rate": 13.5,
    "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 4
  }'
```

```json
{"default_probability": 0.104, "default_prediction": 0, "threshold": 0.1667, "result": "Low Risk",
 "reasons": [
   {"factor": "Loan size compared with income", "effect": "lowers", "impact": -0.59},
   {"factor": "Loan grade", "effect": "lowers", "impact": -0.46},
   {"factor": "Home ownership", "effect": "raises", "impact": 0.22},
   {"factor": "Employment length", "effect": "lowers", "impact": -0.15}]}
```

`impact` is in log-odds, before clipping. It explains the model, not the cause of a default.

`loan_percent_income` is computed by the server from `loan_amnt / person_income`.

## Data

The public [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
from Kaggle: 32,581 loans with applicant details and whether the loan defaulted (21.9%
did).

## Limitations

- `loan_grade` and `loan_int_rate` come from the lender's own risk assessment, so the
  model partly reuses that judgement. They are also its strongest features.
- Age is an input. In many countries, using age in lending decisions needs a fair-lending
  review.
- The training data covers ages 20–94. The API accepts 18–100, so scores for ages 18–19
  are an extrapolation.
- Every renter in the data with a loan above 30% of income defaulted. Real borrowers do not
  behave like that, so the data is probably partly synthetic and the scores are optimistic.
- The dataset's origin and time period are unknown, and the model has not been validated
  on real applicants. This is a portfolio project, not a lending tool.
