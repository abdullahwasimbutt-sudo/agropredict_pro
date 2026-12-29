"""Two Naive Bayes baselines, so the network has something real to beat."""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def filling_naive_bayes(X, y):
    """The usual approach: a missing value is filled with the training median."""
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianNB(var_smoothing=1e-9))
    return pipe.fit(X, y).predict_proba


def skipping_naive_bayes(X, y):
    """Naive Bayes that leaves unknown inputs out of the product instead of guessing them.
    Its independence assumption fits this dataset unusually well, so it is the toughest baseline."""
    nb = GaussianNB().fit(X, y)

    def predict(Z):
        log_p = -0.5 * np.log(2 * np.pi * nb.var_) - (Z[:, None, :] - nb.theta_) ** 2 / (2 * nb.var_)
        total = np.nansum(log_p, axis=2) + np.log(nb.class_prior_)
        total -= total.max(axis=1, keepdims=True)
        p = np.exp(total)
        return p / p.sum(axis=1, keepdims=True)
    return predict


BASELINES = {
    "naive-bayes-fill-median": (filling_naive_bayes, "Naive Bayes, gaps filled with the median"),
    "naive-bayes-skip-missing": (skipping_naive_bayes, "Naive Bayes that skips missing values"),
}
