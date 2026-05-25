from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .thresholding import evaluate_at_threshold


METRIC_COLUMNS = [
    "run_id",
    "model",
    "feature_set",
    "split",
    "selection_metric",
    "threshold_policy",
    "threshold",
    "roc_auc",
    "average_precision",
    "brier_score",
    "f1",
    "f2",
    "precision",
    "recall",
    "balanced_accuracy",
    "top_10pct_capture_rate",
    "top_20pct_capture_rate",
    "top_30pct_capture_rate",
    "tp",
    "fp",
    "tn",
    "fn",
    "train_roc_auc",
    "validation_roc_auc",
    "roc_auc_generalization_gap",
    "fit_diagnostic",
]


def predict_positive_proba(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if getattr(proba, "ndim", 1) == 2:
            return np.asarray(proba)[:, 1]
        return np.asarray(proba, dtype=float)
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(model.predict(X), dtype=float).reshape(-1)


def compute_binary_metrics(y_true, y_proba, threshold: float) -> dict[str, float | int]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true_arr, y_proba_arr)),
        "average_precision": float(average_precision_score(y_true_arr, y_proba_arr)),
        "brier_score": float(brier_score_loss(y_true_arr, y_proba_arr)),
    }
    metrics.update(evaluate_at_threshold(y_true_arr, y_proba_arr, threshold))
    metrics.update(top_k_capture_rates(y_true_arr, y_proba_arr))
    return metrics


def top_k_capture_rates(y_true, y_proba, ks: tuple[float, ...] = (0.10, 0.20, 0.30)) -> dict[str, float]:
    frame = pd.DataFrame({"y": np.asarray(y_true).astype(int), "proba": np.asarray(y_proba, dtype=float)})
    frame = frame.sort_values("proba", ascending=False).reset_index(drop=True)
    total_pos = max(float(frame["y"].sum()), 1.0)
    out = {}
    for k in ks:
        n = max(1, int(np.ceil(len(frame) * k)))
        out[f"top_{int(k * 100)}pct_capture_rate"] = float(frame.iloc[:n]["y"].sum() / total_pos)
    return out


def decile_lift_table(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y_true).astype(int), "proba": np.asarray(y_proba, dtype=float)})
    frame = frame.sort_values("proba", ascending=False).reset_index(drop=True)
    frame["decile"] = pd.qcut(frame.index + 1, q=n_bins, labels=False) + 1
    total_pos = max(float(frame["y"].sum()), 1.0)
    overall = float(frame["y"].mean())
    table = frame.groupby("decile", as_index=False).agg(
        count=("y", "size"),
        mean_score=("proba", "mean"),
        target_count=("y", "sum"),
        target_rate=("y", "mean"),
    )
    table["cumulative_target_count"] = table["target_count"].cumsum()
    table["cumulative_capture_rate"] = table["cumulative_target_count"] / total_pos
    table["lift"] = table["target_rate"] / overall if overall > 0 else np.nan
    return table


def bootstrap_metric_intervals(y_true, y_proba, n_bootstrap: int = 1000, seed: int = 42) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_proba, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    if n_bootstrap <= 0:
        return pd.DataFrame(columns=["metric", "mean", "ci_low", "ci_high", "n_bootstrap"])
    for metric_name, scorer in [("roc_auc", roc_auc_score), ("average_precision", average_precision_score)]:
        values = []
        attempts = 0
        while len(values) < n_bootstrap and attempts < n_bootstrap * 3:
            attempts += 1
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) < 2:
                continue
            values.append(float(scorer(y[idx], p[idx])))
        if values:
            arr = np.asarray(values, dtype=float)
            rows.append(
                {
                    "metric": metric_name,
                    "mean": float(arr.mean()),
                    "ci_low": float(np.quantile(arr, 0.025)),
                    "ci_high": float(np.quantile(arr, 0.975)),
                    "n_bootstrap": int(len(arr)),
                }
            )
    return pd.DataFrame(rows)


def cost_threshold_table(y_true, y_proba, cost_ratios: tuple[tuple[float, float], ...] = ((1, 1), (1, 5), (1, 10))) -> pd.DataFrame:
    rows = []
    for cost_fp, cost_fn in cost_ratios:
        threshold = float(cost_fp / (cost_fp + cost_fn))
        metrics = evaluate_at_threshold(y_true, y_proba, threshold)
        expected_cost = metrics["fp"] * cost_fp + metrics["fn"] * cost_fn
        rows.append(
            {
                "cost_fp": float(cost_fp),
                "cost_fn": float(cost_fn),
                "threshold": threshold,
                "expected_cost": float(expected_cost),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def fit_diagnostic(train_auc: float, validation_auc: float) -> tuple[float, str]:
    gap = float(train_auc - validation_auc)
    if gap > 0.08:
        label = "possible_overfit"
    elif validation_auc < 0.60:
        label = "possible_underfit"
    else:
        label = "ok"
    return gap, label


def make_metric_row(
    model: str,
    feature_set: str,
    split: str,
    selection_metric: str,
    threshold_policy: str,
    y_true,
    y_proba,
    threshold: float,
    run_id: str | None = None,
    train_roc_auc: float | None = None,
    validation_roc_auc: float | None = None,
) -> dict:
    row = {
        "run_id": run_id or str(uuid.uuid4()),
        "model": model,
        "feature_set": feature_set,
        "split": split,
        "selection_metric": selection_metric,
        "threshold_policy": threshold_policy,
    }
    row.update(compute_binary_metrics(y_true, y_proba, threshold))
    if train_roc_auc is not None and validation_roc_auc is not None:
        gap, diagnostic = fit_diagnostic(train_roc_auc, validation_roc_auc)
        row["train_roc_auc"] = float(train_roc_auc)
        row["validation_roc_auc"] = float(validation_roc_auc)
        row["roc_auc_generalization_gap"] = gap
        row["fit_diagnostic"] = diagnostic
    return row


def select_best_validation_model(metrics: pd.DataFrame, selection_metric: str = "roc_auc") -> pd.Series:
    if selection_metric not in {"roc_auc", "average_precision", "f1"}:
        raise ValueError("selection_metric must be roc_auc, average_precision, or f1.")
    validation = metrics[metrics["split"] == "validation"].copy()
    if validation.empty:
        raise ValueError("No validation rows are available for model selection.")
    tie_breakers = {
        "roc_auc": ["roc_auc", "average_precision", "f1"],
        "average_precision": ["average_precision", "roc_auc", "f1"],
        "f1": ["f1", "roc_auc", "average_precision"],
    }[selection_metric]
    return validation.sort_values(tie_breakers, ascending=[False] * len(tie_breakers)).iloc[0]
