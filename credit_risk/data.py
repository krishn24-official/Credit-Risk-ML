"""Loading, cleaning and splitting the credit risk dataset."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.features import FEATURES, TARGET, loan_percent_income


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same rules as the API, and keep rows with missing values.

    The original notebook filtered with `person_emp_length <= person_age`, which is
    False for missing values, so it silently dropped all 887 applicants with no
    employment length. They default more often than average (about 32% vs 22%), so
    dropping them biased both training and test data. Missing values are now kept
    and imputed by the model pipeline.
    """
    df = df.drop_duplicates()
    df = df[df["person_age"].between(18, 100)]

    emp = df["person_emp_length"]
    plausible_emp = (emp <= df["person_age"] - 14) & (emp <= 60)
    df = df[emp.isna() | plausible_emp]

    df = df[df["loan_amnt"] > 0]

    # Recompute the ratio exactly as the API does, so training and serving use the
    # same definition (the raw column disagrees with it in about 3% of rows).
    df = df.assign(
        loan_percent_income=[
            loan_percent_income(a, i) for a, i in zip(df["loan_amnt"], df["person_income"])
        ]
    )
    return df.reset_index(drop=True)


@dataclass
class Splits:
    X_fit: pd.DataFrame  # trains the model and runs the hyperparameter search
    y_fit: pd.Series
    X_val: pd.DataFrame  # never seen by the model: calibration check and threshold comparison
    y_val: pd.Series
    X_test: pd.DataFrame  # final evaluation only
    y_test: pd.Series


def split(df: pd.DataFrame, seed: int, test_size: float = 0.2, val_size: float = 0.2) -> Splits:
    """Stratified split into fit / validation / test sets.

    With the defaults: 64% fit, 16% validation, 20% test.
    """
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=val_size, stratify=y_train, random_state=seed
    )
    return Splits(X_fit, y_fit, X_val, y_val, X_test, y_test)
