"""Evaluation metrics for probability-of-default models."""

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_statistic(y_true, proba) -> float:
    """Kolmogorov-Smirnov: largest gap between the score distributions of defaulters
    and non-defaulters. A standard credit-scoring metric (higher is better)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    return float(ks_2samp(proba[y_true == 1], proba[y_true == 0]).statistic)


def ranking_metrics(y_true, proba) -> dict:
    """Threshold-free metrics: how well the model ranks and how well-calibrated it is."""
    auc = roc_auc_score(y_true, proba)
    return {
        "roc_auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "ks": round(ks_statistic(y_true, proba), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "log_loss": round(float(log_loss(y_true, proba)), 4),
    }


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    """Metrics for the decisions made at one probability cutoff."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "approval_rate": round(float((pred == 0).mean()), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y_true, proba, metric, n_resamples: int = 1000, seed: int = 0,
                 level: float = 0.95) -> list[float]:
    """Percentile bootstrap confidence interval for a metric(y_true, proba)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():  # resample with one class only
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.percentile(scores, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [round(float(lo), 4), round(float(hi), 4)]


def f1_optimal_threshold(y_true, proba) -> float:
    """Cutoff with the highest F1 score. Reported for comparison only."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])
