"""Locked bootstrap estimators for Tables 4–5 and resolution comparisons."""

import numpy as np
from scipy.optimize import minimize

LABELS = ("Accuracy", "QWK", "Mild recall", "Mild to 0", "Any-DR AUC",
          "Ref. AUC", "Ref. sens.", "Ref. spec.")
BOOTSTRAPS = 2000


def ratio(numerator, denominator):
    return np.divide(numerator, denominator,
                     out=np.full_like(numerator, np.nan, dtype=float), where=denominator != 0)


def auc(weights, labels, scores):
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ordered = weights[:, order]
    positive = np.add.reduceat(ordered * labels[order], starts, axis=1)
    negative = np.add.reduceat(ordered * ~labels[order], starts, axis=1)
    wins = np.sum(positive * (np.cumsum(negative, axis=1) - .5 * negative), axis=1)
    return ratio(wins, positive.sum(axis=1) * negative.sum(axis=1))


def qwk(weights, grades, predictions):
    n = weights.sum(axis=1)
    marginal_error = ((weights @ (grades ** 2 + predictions ** 2)) * n
                      - 2 * (weights @ grades) * (weights @ predictions))
    return 1 - ratio((weights @ ((grades - predictions) ** 2)) * n, marginal_error)


def evaluate(weights, grades, scores, predictions):
    mild = grades == 1
    referable = grades >= 2
    called = predictions >= 2
    return np.column_stack([
        ratio(weights @ (grades == predictions), weights.sum(axis=1)),
        qwk(weights, grades, predictions),
        ratio(weights @ (mild & (predictions == 1)), weights @ mild),
        ratio(weights @ (mild & (predictions == 0)), weights @ mild),
        auc(weights, grades >= 1, scores),
        auc(weights, referable, scores),
        ratio(weights @ (referable & called), weights @ referable),
        ratio(weights @ (~referable & ~called), weights @ ~referable),
    ])


def calibration(grades, scores):
    initial = np.arange(4) + .5
    simplex = np.vstack([initial, initial + .16 * np.eye(4)])
    weights = np.ones((1, len(grades)), dtype=np.int32)

    def loss(cutoffs):
        predictions = np.searchsorted(np.sort(cutoffs), scores, side="right")
        return -qwk(weights, grades, predictions)[0]

    result = minimize(loss, initial, method="Nelder-Mead",
                      options={"initial_simplex": simplex, "maxiter": 500})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"MAPLES train optimization failed: {result.message}")
    return np.sort(result.x)


def summarize(values):
    finite = values[1:][np.isfinite(values[1:])]
    limits = np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None]
    point = float(values[0]) if np.isfinite(values[0]) else None
    return dict(point=point, ci=limits, finite=len(finite))


def resamples(n):
    rng = np.random.default_rng(42)
    indexes = rng.integers(n, size=(BOOTSTRAPS, n))
    return np.vstack([np.ones(n, dtype=np.int32),
                      np.array([np.bincount(row, minlength=n) for row in indexes], dtype=np.int32)])


def holm(records):
    ordered = sorted(records, key=lambda record: record["p"])
    adjusted = 0
    for i, record in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered) - i) * record["p"]))
        record["holm_p"] = adjusted
