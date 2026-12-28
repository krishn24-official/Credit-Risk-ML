"""Feature definitions and preprocessing shared by training and serving."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "loan_status"

NUMERIC = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

# Allowed values, in a meaningful order. The same lists are enforced by the API.
CATEGORIES = {
    "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "loan_intent": [
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],  # best -> worst
    "cb_person_default_on_file": ["N", "Y"],
}

# Ordered categories are encoded as numbers (A=0 ... G=6, N=0/Y=1) so XGBoost can
# apply monotonic constraints to them. One-hot encoding would split grade across
# seven columns, where "risk rises with grade" cannot be expressed.
ORDINAL = ["loan_grade", "cb_person_default_on_file"]
NOMINAL = ["person_home_ownership", "loan_intent"]

FEATURES = NUMERIC + ORDINAL + NOMINAL

# Predicted risk may only go up (+1) or only go down (-1) as these features go up.
# Standard practice in credit scoring: a worse grade, a higher rate or a larger loan
# relative to income should never make an applicant look safer.
#
# Loan amount and income need their own constraints. Constraining only their ratio is not
# enough: asking for a larger loan changes loan_amnt as well as loan_percent_income, and
# an unconstrained loan_amnt could lower the score by more than the ratio raised it.
MONOTONE_CONSTRAINTS = {
    "loan_grade": 1,
    "loan_int_rate": 1,
    "loan_percent_income": 1,
    "cb_person_default_on_file": 1,
    "loan_amnt": 1,
    "person_income": -1,
}


def loan_percent_income(loan_amnt: float, person_income: float) -> float:
    """Loan amount as a share of annual income, rounded like the original dataset.

    The API computes this with the same expression, so training and serving agree.
    """
    return round(loan_amnt / person_income, 2)


def build_preprocessor(kind: str) -> ColumnTransformer:
    """Return the column preprocessing for a model type.

    kind="tree":   median imputation, ordinal grade/default flag, one-hot for the rest.
    kind="linear": the same, plus scaling, and one-hot for every category.

    Missing-value indicators are added for numeric columns that have gaps in the
    training data (employment length, interest rate). Missing employment length is
    itself a risk signal: those applicants default more often.
    """
    if kind not in {"tree", "linear"}:
        raise ValueError(f"kind must be 'tree' or 'linear', got {kind!r}")

    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if kind == "linear":
        numeric_steps.append(("scale", StandardScaler()))

    def one_hot(columns):
        return OneHotEncoder(
            categories=[CATEGORIES[c] for c in columns],
            handle_unknown="ignore",
            sparse_output=False,
        )

    if kind == "tree":
        categorical = [
            ("ordinal", OrdinalEncoder(categories=[CATEGORIES[c] for c in ORDINAL]), ORDINAL),
            ("nominal", one_hot(NOMINAL), NOMINAL),
        ]
    else:
        categorical = [("nominal", one_hot(ORDINAL + NOMINAL), ORDINAL + NOMINAL)]

    return ColumnTransformer(
        [("numeric", Pipeline(numeric_steps), NUMERIC), *categorical],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
