"""API tests against the real trained model in models/."""

import pytest
from fastapi.testclient import TestClient

from main import app

AVERAGE = {
    "person_age": 27,
    "person_income": 45000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3,
    "loan_intent": "MEDICAL",
    "loan_grade": "C",
    "loan_amnt": 12000,
    "loan_int_rate": 13.5,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def predict(client, **changes):
    response = client.post("/predict", json={**AVERAGE, **changes})
    assert response.status_code == 200, response.text
    return response.json()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_home_page_and_static_files(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/script.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_home_page_answers_head_requests(client):
    assert client.head("/").status_code == 200


def test_model_info(client):
    card = client.get("/model-info").json()
    assert card["metrics"]["test"]["deployed_model"]["roc_auc"] > 0.9
    assert card["limitations"]


def test_predict_response(client):
    body = predict(client)
    assert set(body) == {"default_probability", "default_prediction", "threshold", "result", "reasons"}
    assert 0.001 <= body["default_probability"] <= 0.999
    assert body["default_prediction"] == int(body["default_probability"] >= body["threshold"])
    assert body["result"] == ("High Risk" if body["default_prediction"] else "Low Risk")


def test_strong_and_risky_applicants(client):
    strong = predict(
        client, person_age=35, person_income=90000, person_emp_length=8,
        cb_person_cred_hist_length=10, person_home_ownership="MORTGAGE",
        loan_amnt=5000, loan_intent="HOMEIMPROVEMENT", loan_int_rate=7.5, loan_grade="A",
    )
    risky = predict(
        client, person_age=22, person_income=25000, person_emp_length=1,
        cb_person_cred_hist_length=2, cb_person_default_on_file="Y",
        loan_amnt=20000, loan_intent="VENTURE", loan_int_rate=21, loan_grade="F",
    )
    assert strong["result"] == "Low Risk"
    assert risky["result"] == "High Risk"
    assert risky["default_probability"] < 1.0  # clipped, never a false certainty


def test_reasons_name_what_drives_a_risky_score(client):
    body = predict(client, loan_amnt=20000, person_income=30000, loan_grade="F")
    raising = {r["factor"] for r in body["reasons"] if r["effect"] == "raises"}
    assert {"Loan size compared with income", "Loan grade"} <= raising


def test_risk_never_falls_as_grade_worsens(client):
    probs = [predict(client, loan_grade=g)["default_probability"] for g in "ABCDEFG"]
    assert probs == sorted(probs)


def test_risk_never_falls_as_interest_rate_rises(client):
    probs = [predict(client, loan_int_rate=r)["default_probability"] for r in (6, 10, 14, 18, 22)]
    assert probs == sorted(probs)


def test_risk_never_falls_as_the_loan_grows(client):
    probs = [predict(client, loan_amnt=a)["default_probability"] for a in range(1000, 35001, 2000)]
    assert probs == sorted(probs)


def test_risk_never_falls_as_income_falls(client):
    probs = [predict(client, person_income=i)["default_probability"] for i in range(150000, 14000, -9000)]
    assert probs == sorted(probs)


def test_previous_default_never_lowers_risk(client):
    assert (
        predict(client, cb_person_default_on_file="Y")["default_probability"]
        >= predict(client, cb_person_default_on_file="N")["default_probability"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"person_age": 17},
        {"person_age": -5},
        {"person_income": 0},
        {"person_home_ownership": "rent"},
        {"loan_grade": "Z"},
        {"loan_amnt": 40000, "person_income": 100000},
        {"loan_amnt": 30000, "person_income": 10000},
        {"person_emp_length": 20},
        {"loan_percent_income": 0.1},
    ],
    ids=[
        "under-18", "negative-age", "zero-income", "lowercase-category", "unknown-grade",
        "loan-over-max", "loan-over-income", "emp-longer-than-possible", "client-sent-ratio",
    ],
)
def test_invalid_input_is_rejected(client, changes):
    assert client.post("/predict", json={**AVERAGE, **changes}).status_code == 422


def test_missing_field_is_rejected(client):
    payload = {k: v for k, v in AVERAGE.items() if k != "loan_grade"}
    assert client.post("/predict", json=payload).status_code == 422
