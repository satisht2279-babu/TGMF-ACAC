"""The six evaluation metrics of manuscript Tables 3 and 4.

Each is a one-vs-rest value averaged over the 20 classes. The definitions were
recovered from the manuscript's confusion matrices (Figs. 4 and 6) and are
checked in tests/test_metrics.py. "Accuracy" is therefore the mean per-class
binary accuracy, not the share of advertisements classified correctly, and
"AUROC" is computed from the predicted classes: (sensitivity + specificity) / 2.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def _safe_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def metrics_from_confusion(cm: np.ndarray) -> dict[str, float]:
    """Metrics in percent from a confusion matrix (rows = actual)."""
    cm = np.asarray(cm, dtype=float)
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    f_score = _safe_divide(2 * precision * recall, precision + recall)
    mcc = _safe_divide(
        tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    values = {
        "accuracy": ((tp + tn) / total).mean(),
        "precision": precision.mean(),
        "recall": recall.mean(),
        "f_score": f_score.mean(),
        "auroc": ((recall + specificity) / 2).mean(),
        "mcc": mcc.mean(),
    }
    return {k: float(v * 100) for k, v in values.items()}


def evaluate(y_true, y_pred, num_classes: int) -> tuple[dict[str, float], np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return metrics_from_confusion(cm), cm
