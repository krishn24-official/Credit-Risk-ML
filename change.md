# Changes

## Step 1: Input safety (2026-11-21)

Goal: stop the API from returning wrong predictions for bad input, and remove the
training/serving mismatch on `loan_percent_income`. The model file
(`credit_risk_model.pkl`) is unchanged.

### `main.py`: request validation

| Where | What changed | Why |
|---|---|---|
| [main.py:3](main.py#L3), [main.py:11](main.py#L11) | Imported `Literal`, `ConfigDict`, `Field`, `computed_field`, `model_validator`. | Needed for the new validation. |
| [main.py:45-95](main.py#L45-L95) | `LoanApplication` rewritten with constraints (table below). | Before, any value was accepted. Example: age `-5` with income `-1` returned a default probability of 1.0. |
| [main.py:47](main.py#L47) | `extra="forbid"`: unknown fields are rejected with 422. | Typos in field names are no longer silently ignored. |
| [main.py:47](main.py#L47) | Added an example request to the schema. | `/docs` now has a ready-to-run example. |
| [main.py:82-86](main.py#L82-L86) | `check_emp_length_vs_age` rejects `person_emp_length > person_age - 14`. | Same rule as the frontend. It only rejects the 2 impossible rows in the dataset (employment length of 123 years). |
| [main.py:88-95](main.py#L88-L95) | `loan_percent_income` is now a **computed field**: `round(loan_amnt / person_income, 2)`. | It used to come from the client. A client could send any value, and that alone moved the prediction from 4.8% to 25.8% for the same applicant. The server now derives it the same way the training data does. |

Field constraints:

| Field | Rule |
|---|---|
| `person_age` | integer, 18–100 |
| `person_income` | > 0, ≤ 10,000,000, no NaN/Infinity |
| `person_home_ownership` | one of `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | 0–60, and ≤ age − 14 |
| `loan_intent` | one of `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | one of `A`–`G` |
| `loan_amnt` | > 0, ≤ 35,000 (the dataset maximum) |
| `loan_int_rate` | > 0, ≤ 40 |
| `cb_person_default_on_file` | `Y` or `N` |
| `cb_person_cred_hist_length` | integer, 0–60 |

Categories are now exact matches. Before, `"rent"` (lowercase) was accepted. The model's
`OneHotEncoder(handle_unknown="ignore")` turned it into "no category" and returned a
plausible-looking but wrong score.

### `static/script.js`: frontend

| Where | What changed | Why |
|---|---|---|
| [static/script.js:198](static/script.js#L198) | `buildPayload()` no longer sends `loan_percent_income`. | The server computes it now, and would reject it with 422 because of `extra="forbid"`. The ratio bar in the form still works; it is display-only. |
| [static/script.js:288-290](static/script.js#L288-L290) | Added `REQUEST_TIMEOUT_MS` (60 s), `SLOW_HINT_MS` (5 s) and an `inFlight` flag. | Settings for the submit fixes below. |
| [static/script.js:293-309](static/script.js#L293-L309) | New `describeError()` turns FastAPI error bodies (422 `detail` lists) into readable text, e.g. `loan_grade: Input should be 'A', …`. | Before, every error said "server may be waking up", even validation errors. |
| [static/script.js:313](static/script.js#L313) | Submit handler returns early while a request is in flight. Button gets `disabled = true`. | Before, pressing Enter in a field sent duplicate requests. The CSS `pointer-events: none` only blocked mouse clicks. |
| [static/script.js:330-332](static/script.js#L330-L332) | `AbortController` cancels the request after 60 s. After 5 s the button reads "Waking up the server…". | Render free-tier cold starts could leave the spinner running indefinitely with no explanation. |
| [static/script.js:341-357](static/script.js#L341-L357) | Separate messages for validation errors (422), other server errors, timeouts and network failures. | Users see what actually went wrong. |
| [static/script.js:358-365](static/script.js#L358-L365) | `finally` clears both timers and re-enables the button. | Clean reset after every outcome. |

### `static/style.css`

| Where | What changed | Why |
|---|---|---|
| [static/style.css:601](static/style.css#L601) | `.primary:disabled { cursor: progress; }` | Visual cue now that the button is really disabled during a request. |

### Breaking change for API clients

Any client that sends `loan_percent_income` in `POST /predict` now gets **422 "Extra inputs are
not permitted"**. Remove the field from the request; the server calculates it. The response
format is unchanged.

### Verified

Tested with FastAPI `TestClient` against the real model:

- Valid request: 200, probability 0.0481. Same as before the change, so the server-side
  ratio matches what the frontend used to send.
- Rejected with 422: negative age, zero income, lowercase `rent`, grade `Z`, a client-sent
  `loan_percent_income`, employment length longer than possible for the age, loan amount
  over 35,000, and a missing field.
- `node --check static/script.js` passes.

Not done in this step: automated tests in the repo (step 2), and the browser UI was not
clicked through manually.

### Known issue left for later

The "Risky" preset returns a probability of exactly 1.0. That comes from the isotonic
calibration in the model, not from these changes. It's fixed in step 4 (retraining).

## Step 1b: Loan-to-income limit (2026-11-21)

Found after step 1 by sending edge cases to the API. A loan of 3× income was accepted and
scored, although the model had never seen anything like it.

| Where | What changed | Why |
|---|---|---|
| `main.py`, `check_loan_vs_income` | New rule: `loan_amnt` may not be more than `person_income`. | The largest loan-to-income ratio in the training data is 0.83. A loan of 3× income was accepted and returned a probability of 1.0. |
| `static/script.js`, `validate()` | Same rule, plus the 35,000 loan maximum, checked in the form before sending. | The user sees the problem next to the field instead of after a round trip. |

The minimum age stays at **18**, because that is the legal age for a loan in most countries.
The youngest applicant in the training data is 20, so scores for ages 18–19 are an
extrapolation. Mention this under limitations in the README.

### Verified

`TestClient` against the real model: a loan of 3× income returns 422 with a clear message.
Age 18 is accepted. The "Average" form values (0.0481) and the "Strong" preset (0.0029) return
the same results as before. `node --check static/script.js` passes.

Loans between 0.84× and 1× income are still accepted. A ratio of 1.0 returns 1.0, because of
the isotonic calibration noted above.

## Step 3: Reproducible training script (2026-11-21)

Goal: rebuild the model with one command instead of a notebook that was run out of order,
and fix the modelling problems found in the audit. **The live app still uses the old
`credit_risk_model.pkl`.** The new model is saved in `models/` and is not deployed yet.

```
python -m credit_risk.train            # full run, about 2 minutes
python -m credit_risk.train --help     # options: --seed, --n-iter, --cost-ratio, --bootstrap
```

### New package `credit_risk/`

| File | Contents |
|---|---|
| `features.py` | Feature lists, allowed category values, monotonic constraints, `loan_percent_income()` and the preprocessing for tree and linear models. |
| `data.py` | `load_raw()`, `clean()`, and a stratified fit / validation / test split (64 / 16 / 20%). |
| `evaluate.py` | ROC-AUC, PR-AUC, Gini, KS, Brier, log loss, metrics at a threshold, bootstrap confidence intervals. |
| `model.py` | `ClippedProbabilityModel`: keeps every probability between 0.1% and 99.9%. |
| `train.py` | The command above. Writes `models/credit_risk_model.joblib` and `models/model_card.json`. |

### Fixes compared with the notebook

| Problem | Fix |
|---|---|
| `person_emp_length <= person_age` silently dropped all 887 applicants with missing employment length (31.5% default rate vs 21.9%). | Missing values are kept, imputed, and flagged with a "was missing" column. |
| Training used the dataset's `loan_percent_income`, which disagrees with `amount / income` in ~3% of rows. The API computes it. | Training recomputes it with the same function as the API. |
| Cleaning rules differed from the API (`emp <= age` vs `emp <= age - 14`). | Training uses the API's rules. Only the 2 rows with 123 years of employment are removed. |
| The model was not monotonic: grade D scored 0.435 but grade E scored 0.178; lowering the loan-to-income ratio from 0.27 to 0.01 raised risk from 4.8% to 25.8%. | Monotonic constraints: risk can only rise with grade, interest rate, loan-to-income ratio and a previous default. Grade is encoded A=0 … G=6 so the constraint applies. |
| Class weighting (`scale_pos_weight=3.6`) inflated probabilities, then isotonic calibration corrected them and produced exact 0% and 100% for 15.7% of applicants. | No class weighting. Calibration is tested on the validation set and used only if it improves log loss by ≥1%. It didn't (0.1925 none vs 0.1924 sigmoid vs 0.1920 isotonic), so none is applied. Probabilities are clipped to [0.001, 0.999]. |
| Threshold chosen by F1, which treats a missed defaulter and a rejected good applicant as equally costly. | Cost-based threshold `1 / (1 + cost_ratio)`. Default `--cost-ratio 5`: approving a defaulter costs 5× as much as rejecting a good applicant. |
| Search had no seed, sampled learning rate uniformly (82% of samples above 0.1), 150 iterations. | Fixed seed, log-scale learning rate and regularisation, 40 iterations. Same data and libraries give the same model (checked: two runs gave identical results). |
| 5 calibrated copies of the model: 5.6 MB file, ~71 ms per prediction. | One model: 0.19 MB, ~17 ms per prediction. |

### Results on the test set (6,482 applicants, includes those with missing employment length)

| Metric | New model | Old deployed model* |
|---|---|---|
| ROC-AUC | 0.949 (95% CI 0.942–0.956) | 0.953 |
| PR-AUC | 0.908 (95% CI 0.897–0.919) | 0.910 |
| Brier score (lower is better) | 0.051 | 0.050 |
| KS / Gini | 0.767 / 0.899 | not measured |
| Exactly 0% or 100% | none | 15.7% of applicants |
| Monotonic in grade and loan-to-income | yes | no |
| Logistic regression baseline ROC-AUC | 0.873 | 0.875 |

\* The old model's numbers come from its own test set, which excluded the higher-risk
applicants with missing employment length, so it was an easier test. Ranking quality is
essentially unchanged; the new model is honest about its probabilities and behaves sensibly.

Decision threshold trade-off on the test set (1,418 defaulters):

| Cost ratio | Threshold | Precision | Recall | Approval rate | Missed defaulters | Good applicants rejected |
|---|---|---|---|---|---|---|
| 1 | 0.500 | 0.951 | 0.757 | 82.6% | 344 | 55 |
| 2 | 0.333 | 0.876 | 0.794 | 80.2% | 292 | 159 |
| 3 | 0.250 | 0.796 | 0.824 | 77.4% | 250 | 299 |
| **5 (default)** | **0.167** | **0.673** | **0.854** | **72.2%** | **207** | **589** |
| 8 | 0.111 | 0.579 | 0.893 | 66.2% | 152 | 922 |

### Verified

- The new artifact works with the current API unchanged: Strong 0.0025, Average 0.0427,
  Risky 0.999 (no longer exactly 1.0).
- Two full runs with the same seed produced identical metrics.

### Not done yet

The app does not use the new model yet (`main.py` still loads `credit_risk_model.pkl`).
Switching it, adding a `/model-info` endpoint and tests come in later steps.

## Step 4: Deploy the retrained model, tests and README (2026-11-30)

| Where | What changed | Why |
|---|---|---|
| `main.py` | Loads `models/credit_risk_model.joblib` instead of `credit_risk_model.pkl`. | The live app now uses the monotonic model from step 3. |
| `main.py` | `loan_percent_income` uses `credit_risk.features.loan_percent_income`. | One function for training and serving, so they cannot drift apart. |
| `main.py` | New `GET /model-info` returns the model card. `/health` also returns `model_version`. | The metrics and limitations can be checked on the live app. |
| `credit_risk_model.pkl` | Removed from the repo (still in git history). | Replaced by the new model, and the old one had the problems listed in step 3. |
| `static/index.html` | "Calibrated XGBoost" changed to "Monotonic XGBoost". | No calibration is applied to the new model. |
| `tests/test_api.py`, `pytest.ini`, `requirements-dev.txt` | 18 API tests against the real model: responses, input validation, monotonicity in grade, interest rate and previous default, probabilities never exactly 0 or 1. | Step 2 from the plan. Two of these tests fail against the old model. |
| `.github/workflows/tests.yml` | Runs the tests on every push to `main` and `dev` and on pull requests. | |
| `README.md` | New. | The repo had no README. |

The decision threshold changes from 0.411 (F1-based) to 0.167 (cost-based, see step 3), so
more applicants are marked High Risk. The UI reads the threshold from the API.
