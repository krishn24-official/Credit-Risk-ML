"""The object that is saved as the deployed model."""

import numpy as np


class ClippedProbabilityModel:
    """Wraps a fitted classifier and keeps its default probabilities within bounds.

    Gradient-boosted trees can output probabilities like 0.000007 or 0.9999988 for
    very clear cases. Shown to a user, those read as "0%" or "100%", a certainty
    the model does not have. Clipping to [low, high] keeps every score honest
    without changing how applicants are ranked.
    """

    def __init__(self, estimator, low: float = 0.001, high: float = 0.999):
        self.estimator = estimator
        self.low = low
        self.high = high

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict_proba(self, X) -> np.ndarray:
        p_default = self.estimator.predict_proba(X)[:, 1].astype(float)
        p_default = np.clip(p_default, self.low, self.high)
        return np.column_stack([1.0 - p_default, p_default])
