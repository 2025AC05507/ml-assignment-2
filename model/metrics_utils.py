"""
metrics_utils.py
----------------
Shared evaluation helpers used by both the training script (train.py) and the
Streamlit app (app.py) so that the numbers are computed identically everywhere.

Metrics implemented (as required by the assignment):
    Accuracy, AUC, Precision, Recall, F1, MCC (Matthews Correlation Coefficient)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_auc(estimator, X, y_true, classes) -> float:
    """AUC that works for both binary and multi-class targets.

    Binary   -> ROC AUC on the positive-class probability.
    Multi    -> One-vs-Rest macro ROC AUC.
    Returns np.nan if the estimator cannot produce probabilities/scores.
    """
    classes = list(classes)

    # Get probability-like scores.
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X)
    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
    else:
        return float("nan")

    try:
        if len(classes) == 2:
            proba = scores[:, 1] if getattr(scores, "ndim", 1) == 2 else scores
            return float(roc_auc_score((y_true == classes[1]).astype(int), proba))
        y_bin = label_binarize(y_true, classes=classes)
        return float(roc_auc_score(y_bin, scores, average="macro", multi_class="ovr"))
    except Exception:
        return float("nan")


def evaluate_model(estimator, X, y_true, classes) -> dict:
    """Return the six required metrics as a dict of floats."""
    y_pred = estimator.predict(X)
    average = "binary" if len(classes) == 2 else "macro"
    pos_label = classes[1] if len(classes) == 2 else 1

    kwargs = {"average": average, "zero_division": 0}
    if average == "binary":
        kwargs["pos_label"] = pos_label

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "AUC": compute_auc(estimator, X, y_true, classes),
        "Precision": float(precision_score(y_true, y_pred, **kwargs)),
        "Recall": float(recall_score(y_true, y_pred, **kwargs)),
        "F1": float(f1_score(y_true, y_pred, **kwargs)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }
