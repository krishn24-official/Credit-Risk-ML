"""Why the model gave an applicant this score."""

import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV

from credit_risk.features import FEATURES

# Loan amount, income and their ratio describe one thing, and the trees split the credit
# between them almost arbitrarily. They are reported as one factor.
FACTORS = {
    "loan_amnt": "Loan size compared with income",
    "person_income": "Loan size compared with income",
    "loan_percent_income": "Loan size compared with income",
    "loan_grade": "Loan grade",
    "loan_int_rate": "Interest rate",
    "loan_intent": "Loan purpose",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "person_age": "Age",
    "cb_person_default_on_file": "Previous default",
    "cb_person_cred_hist_length": "Credit history length",
}


def _pipeline(model):
    """The fitted preprocessing + XGBoost pipeline inside the deployed model."""
    estimator = model.estimator
    if isinstance(estimator, CalibratedClassifierCV):
        estimator = estimator.calibrated_classifiers_[0].estimator
        estimator = getattr(estimator, "estimator", estimator)  # inside a FrozenEstimator
    return estimator


def _source_feature(column: str) -> str:
    """Input feature behind a model column, e.g. loan_intent_MEDICAL -> loan_intent."""
    name = column.removeprefix("missingindicator_")
    return next(f for f in FEATURES if name == f or name.startswith(f + "_"))


def contributions(model, row) -> tuple[dict[str, float], float]:
    """Effect of each factor on one applicant's score, and the model's starting score.

    These are SHAP values computed by XGBoost itself, in log-odds. Together with the
    starting score they add up exactly to the model's score before calibration and clipping.
    """
    pipeline = _pipeline(model)
    columns = pipeline[:-1].transform(row)
    values = pipeline[-1].get_booster().predict(xgb.DMatrix(columns), pred_contribs=True)[0]
    totals = dict.fromkeys(FACTORS.values(), 0.0)
    for column, value in zip(columns.columns, values[:-1]):
        totals[FACTORS[_source_feature(column)]] += float(value)
    return totals, float(values[-1])


def reasons(model, row, limit: int = 4) -> list[dict]:
    """The factors that moved this score most, largest first."""
    totals, _ = contributions(model, row)
    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return [
        {"factor": factor, "effect": "raises" if value > 0 else "lowers", "impact": round(value, 2)}
        for factor, value in ranked[:limit]
        if abs(value) >= 0.01
    ]
