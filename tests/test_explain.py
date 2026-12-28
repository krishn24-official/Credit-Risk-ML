"""Reasons for a score, against the real trained model."""

import joblib
import numpy as np
import pandas as pd
import pytest

from credit_risk.data import clean, load_raw
from credit_risk.explain import _pipeline, contributions, reasons
from credit_risk.features import FEATURES
from main import MODEL_PATH


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)["model"]


@pytest.fixture(scope="module")
def applicants():
    df = clean(load_raw("credit_risk_dataset.csv"))
    missing = df[df["person_emp_length"].isna()].head(5)
    return pd.concat([df.sample(20, random_state=0), missing])[FEATURES]


def test_contributions_add_up_to_the_score(model, applicants):
    for i in range(len(applicants)):
        row = applicants.iloc[[i]]
        totals, start = contributions(model, row)
        p = 1 / (1 + np.exp(-(sum(totals.values()) + start)))
        assert p == pytest.approx(_pipeline(model).predict_proba(row)[0, 1], abs=1e-4)


def test_reasons_are_ordered_and_signed(model, applicants):
    found = reasons(model, applicants.iloc[[0]])
    impacts = [abs(r["impact"]) for r in found]
    assert impacts == sorted(impacts, reverse=True)
    assert all(r["effect"] == ("raises" if r["impact"] > 0 else "lowers") for r in found)
