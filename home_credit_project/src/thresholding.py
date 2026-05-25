from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, fbeta_score, precision_score, recall_score


def candidate_thresholds(y_proba) -> np.ndarray:
    probabilities = np.asarray(y_proba, dtype=float)
    grid = np.linspace(0.01, 0.99, 99)
    return np.unique(np.concatenate(([0.0], grid, np.unique(probabilities), [1.0])))


def find_best_threshold(y_true, y_proba, metric: str = "f1") -> float:
    metric = metric.lower().replace("max_", "")
    if metric not in {"f1", "f2"}:
        raise ValueError("metric must be f1 or f2.")
    beta = 1.0 if metric == "f1" else 2.0
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidate_thresholds(y_proba_arr):
        pred = (y_proba_arr >= threshold).astype(int)
        score = fbeta_score(y_true_arr, pred, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def find_top_k_threshold(y_proba, k: float) -> float:
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1].")
    values = np.asarray(y_proba, dtype=float)
    cutoff = max(1, int(np.ceil(len(values) * k)))
    return float(np.sort(values)[-cutoff])


def evaluate_at_threshold(y_true, y_proba, threshold: float) -> dict[str, float | int]:
    y_true_arr = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_proba, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": float(precision_score(y_true_arr, pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, pred, zero_division=0)),
        "f1": float(fbeta_score(y_true_arr, pred, beta=1.0, zero_division=0)),
        "f2": float(fbeta_score(y_true_arr, pred, beta=2.0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, pred)),
    }

