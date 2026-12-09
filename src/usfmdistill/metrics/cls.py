from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(pred: np.ndarray, target: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(target * n + pred, minlength=n * n).reshape(n, n)


def macro_f1(pred: np.ndarray, target: np.ndarray, n: int) -> float:
    """Macro F1 over classes present in target or prediction (absent classes are skipped)."""
    cm = confusion(pred, target, n)
    tp = np.diag(cm).astype(float)
    sup, pr = cm.sum(1), cm.sum(0)
    present = (sup + pr) > 0
    f1 = 2 * tp / np.maximum(sup + pr, 1)
    return float(f1[present].mean())


def macro_auc_ovr(probs: np.ndarray, target: np.ndarray) -> float:
    """Macro one-vs-rest AUC over classes having both positives and negatives in target."""
    n = probs.shape[1]
    aucs = []
    for c in range(n):
        y = target == c
        if y.any() and (~y).any():
            aucs.append(roc_auc_score(y, probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def cls_metrics(probs: np.ndarray, target: np.ndarray) -> dict:
    n = probs.shape[1]
    pred = probs.argmax(1)
    return {"acc": float((pred == target).mean()), "f1": macro_f1(pred, target, n), "auc": macro_auc_ovr(probs, target)}
