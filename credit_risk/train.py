"""Train, calibrate and evaluate the credit risk model, then save it with a model card.

Usage (from the project root):

    python -m credit_risk.train
    python -m credit_risk.train --n-iter 10 --bootstrap 100   # quick run

Outputs, in --out-dir (default: models/):
    credit_risk_model.joblib   {"model", "threshold", "features", "version", ...}
    model_card.json            data, parameters, test metrics and limitations

Every random step uses --seed, so the same data and library versions give the
same model.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from joblib import parallel_config
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_risk import data as data_mod
from credit_risk.evaluate import (
    bootstrap_ci,
    f1_optimal_threshold,
    ranking_metrics,
    threshold_metrics,
)
from credit_risk.features import (
    CATEGORIES,
    FEATURES,
    MONOTONE_CONSTRAINTS,
    TARGET,
    build_preprocessor,
)
from credit_risk.model import ClippedProbabilityModel

# Calibrate only if it improves validation log loss by at least this much (relative).
CALIBRATION_MIN_GAIN = 0.01

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Search space. Learning rate and regularisation strengths are scale parameters,
# so they are sampled on a log scale.
PARAM_DISTRIBUTIONS = {
    "classifier__n_estimators": randint(200, 800),
    "classifier__max_depth": randint(3, 7),
    "classifier__learning_rate": loguniform(0.02, 0.2),
    "classifier__subsample": uniform(0.6, 0.4),         # 0.6 - 1.0
    "classifier__colsample_bytree": uniform(0.6, 0.4),  # 0.6 - 1.0
    "classifier__min_child_weight": randint(1, 10),
    "classifier__gamma": uniform(0, 2),
    "classifier__reg_lambda": loguniform(0.1, 10),
    "classifier__reg_alpha": loguniform(1e-3, 1),
}


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def to_builtin(value):
    """Make numpy scalars JSON-serialisable."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_xgb_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor("tree")),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            # No class weighting: weighting inflates probabilities, which would then
            # need correcting. The decision threshold handles the 78/22 class balance.
            scale_pos_weight=1,
            monotone_constraints=MONOTONE_CONSTRAINTS,
            n_jobs=1,  # parallelism comes from the search instead
            random_state=seed,
        )),
    ])


def choose_calibration(model, X_val, y_val, seed: int) -> dict:
    """Compare no calibration, sigmoid and isotonic on the validation set.

    Each calibrator is fitted and scored with 5-fold cross-validation inside the
    validation set, so the choice never looks at the test set. Calibration is used
    only if it beats the raw model's log loss by CALIBRATION_MIN_GAIN.
    """
    y = np.asarray(y_val)
    p = np.clip(model.predict_proba(X_val)[:, 1].astype(float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)

    oof = {name: np.empty_like(p) for name in ("none", "sigmoid", "isotonic")}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(logit, y):
        oof["none"][te] = p[te]
        oof["sigmoid"][te] = (
            LogisticRegression(C=1e6).fit(logit[tr], y[tr]).predict_proba(logit[te])[:, 1]
        )
        oof["isotonic"][te] = (
            IsotonicRegression(out_of_bounds="clip").fit(p[tr], y[tr]).predict(p[te])
        )

    # Score every option with the same clipping the deployed model applies.
    cv_log_loss = {
        name: round(float(log_loss(y, np.clip(v, 0.001, 0.999))), 4) for name, v in oof.items()
    }
    best = min(("sigmoid", "isotonic"), key=cv_log_loss.get)
    gain = (cv_log_loss["none"] - cv_log_loss[best]) / cv_log_loss["none"]
    return {
        "method": best if gain >= CALIBRATION_MIN_GAIN else "none",
        "cv_log_loss_on_validation": cv_log_loss,
        "rule": f"calibrate only if log loss improves by >= {CALIBRATION_MIN_GAIN:.0%}",
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "credit_risk_dataset.csv")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=40, help="hyperparameter search iterations")
    parser.add_argument(
        "--cost-ratio", type=float, default=5.0,
        help="cost of approving a defaulter / cost of rejecting a good applicant (default 5)",
    )
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples for confidence intervals")
    args = parser.parse_args(argv)

    started = time.time()
    log = lambda msg: print(f"[{time.time() - started:6.1f}s] {msg}", flush=True)  # noqa: E731

    # ---------- Data ----------
    raw = data_mod.load_raw(args.data)
    df = data_mod.clean(raw)
    s = data_mod.split(df, seed=args.seed)
    log(f"data: {len(raw)} raw rows -> {len(df)} clean rows, default rate {df[TARGET].mean():.3f}; "
        f"fit {len(s.X_fit)} / validation {len(s.X_val)} / test {len(s.X_test)}")

    # ---------- Baseline: logistic regression ----------
    baseline = Pipeline([
        ("preprocessor", build_preprocessor("linear")),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]).fit(s.X_fit, s.y_fit)
    log("baseline logistic regression trained")

    # ---------- XGBoost hyperparameter search ----------
    search = RandomizedSearchCV(
        build_xgb_pipeline(args.seed),
        PARAM_DISTRIBUTIONS,
        n_iter=args.n_iter,
        scoring="average_precision",  # PR-AUC: focuses on the minority (default) class
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed),
        random_state=args.seed,
        n_jobs=-1,
        refit=True,
    )
    # Threads instead of worker processes: XGBoost releases the GIL while training,
    # and on Windows spawning processes was slow and occasionally failed to start.
    with parallel_config(backend="threading"):
        search.fit(s.X_fit, s.y_fit)
    xgb_model = search.best_estimator_
    log(f"search: {args.n_iter} candidates x 5 folds, best CV PR-AUC {search.best_score_:.4f}")

    # ---------- Calibration ----------
    # Without class weighting, XGBoost's log-loss objective already produces
    # probabilities close to real default rates. Calibration is added only if it
    # measurably helps on the validation set (the frozen model is not refitted).
    calibration = choose_calibration(xgb_model, s.X_val, s.y_val, args.seed)
    if calibration["method"] == "none":
        estimator = xgb_model
    else:
        estimator = CalibratedClassifierCV(
            FrozenEstimator(xgb_model), method=calibration["method"]
        ).fit(s.X_val, s.y_val)
    model = ClippedProbabilityModel(estimator)
    log(f"calibration: {calibration['method']} "
        f"(validation log loss {calibration['cv_log_loss_on_validation']})")

    # ---------- Decision threshold ----------
    # With well-calibrated probabilities, rejecting is worth it when
    #   p * cost_missed_default > (1 - p) * cost_rejected_good
    # which gives threshold = 1 / (1 + cost_ratio).
    threshold = 1.0 / (1.0 + args.cost_ratio)
    f1_threshold = f1_optimal_threshold(s.y_val, model.predict_proba(s.X_val)[:, 1])

    # ---------- Test-set evaluation ----------
    p_test = model.predict_proba(s.X_test)[:, 1]
    p_test_raw = xgb_model.predict_proba(s.X_test)[:, 1]
    p_test_lr = baseline.predict_proba(s.X_test)[:, 1]

    deployed = {
        **ranking_metrics(s.y_test, p_test),
        "roc_auc_ci95": bootstrap_ci(s.y_test, p_test, roc_auc_score, args.bootstrap, args.seed),
        "pr_auc_ci95": bootstrap_ci(s.y_test, p_test, average_precision_score, args.bootstrap, args.seed),
        "at_threshold": threshold_metrics(s.y_test, p_test, threshold),
        "at_f1_optimal_threshold": threshold_metrics(s.y_test, p_test, f1_threshold),
        "min_probability": round(float(p_test.min()), 6),
        "max_probability": round(float(p_test.max()), 6),
    }
    train_auc = roc_auc_score(s.y_fit, model.predict_proba(s.X_fit)[:, 1])
    log(f"evaluated on {len(s.X_test)} test rows")

    # ---------- Save ----------
    trained_at = datetime.now(timezone.utc)
    sha = git_sha()
    version = f"{trained_at:%Y%m%d-%H%M%S}-{sha[:7]}"
    lib_versions = {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    metrics = {
        "test": {
            "deployed_model": deployed,
            "xgboost_raw_unclipped": ranking_metrics(s.y_test, p_test_raw),
            "logistic_regression_baseline": ranking_metrics(s.y_test, p_test_lr),
        },
        "fit_roc_auc": round(float(train_auc), 4),
        "cv_pr_auc": round(float(search.best_score_), 4),
    }

    card = {
        "model": "XGBoost with monotonic constraints"
                 + ("" if calibration["method"] == "none" else f", {calibration['method']} calibration")
                 + f", probabilities clipped to [{model.low}, {model.high}]",
        "version": version,
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "git_sha": sha,
        "intended_use": "Portfolio demonstration of probability-of-default modelling. "
                        "Not for real lending decisions.",
        "data": {
            "source": args.data.name,
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(df)),
            "default_rate": round(float(df[TARGET].mean()), 4),
            "fit_rows": int(len(s.X_fit)),
            "validation_rows": int(len(s.X_val)),
            "test_rows": int(len(s.X_test)),
            "missing_emp_length_rows_kept": int(df["person_emp_length"].isna().sum()),
            "age_range": [int(df["person_age"].min()), int(df["person_age"].max())],
        },
        "features": FEATURES,
        "monotone_constraints": MONOTONE_CONSTRAINTS,
        "calibration": calibration,
        "probability_bounds": [model.low, model.high],
        "decision": {
            "threshold": round(threshold, 4),
            "method": "cost-based: threshold = 1 / (1 + cost_ratio)",
            "cost_ratio": args.cost_ratio,
            "assumption": f"Approving an applicant who defaults costs {args.cost_ratio:g}x as much "
                          "as rejecting an applicant who would have repaid.",
            "f1_optimal_threshold_for_comparison": round(f1_threshold, 4),
        },
        "hyperparameters": {k.removeprefix("classifier__"): to_builtin(v)
                            for k, v in search.best_params_.items()},
        "search": {"n_iter": args.n_iter, "cv_folds": 5, "scoring": "average_precision",
                   "seed": args.seed},
        "metrics": metrics,
        "library_versions": lib_versions,
        "limitations": [
            "loan_grade and loan_int_rate come from the lender's own risk assessment, so the "
            "model partly reuses that judgement.",
            "person_age is an input; in many jurisdictions age needs a fair-lending review.",
            f"Training data covers ages {int(df['person_age'].min())}-{int(df['person_age'].max())}; "
            "the API accepts 18-100.",
            "Public dataset of unknown origin and time period; not validated on real applicants.",
        ],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "threshold": float(threshold),
        "features": FEATURES,
        "categories": CATEGORIES,
        "version": version,
        "trained_at": card["trained_at"],
        "git_sha": sha,
        "library_versions": lib_versions,
        "metrics": metrics,
    }
    joblib.dump(artifact, args.out_dir / "credit_risk_model.joblib", compress=3)
    (args.out_dir / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    log(f"saved model {version} to {args.out_dir}")

    # ---------- Summary ----------
    d, at = deployed, deployed["at_threshold"]
    print(
        f"\nTest set ({len(s.X_test)} applicants)\n"
        f"  ROC-AUC  {d['roc_auc']:.4f}  95% CI {d['roc_auc_ci95']}\n"
        f"  PR-AUC   {d['pr_auc']:.4f}  95% CI {d['pr_auc_ci95']}\n"
        f"  Brier    {d['brier']:.4f}   KS {d['ks']:.4f}   Gini {d['gini']:.4f}\n"
        f"  At threshold {at['threshold']:.4f}: precision {at['precision']:.4f}, recall {at['recall']:.4f}, "
        f"approval rate {at['approval_rate']:.1%}\n"
        f"  Baseline logistic regression ROC-AUC "
        f"{metrics['test']['logistic_regression_baseline']['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
