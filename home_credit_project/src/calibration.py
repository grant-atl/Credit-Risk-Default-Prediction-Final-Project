from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/home-credit-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/home-credit-cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, brier_score_loss, confusion_matrix

from .evaluate import decile_lift_table


class ProbabilityCalibrator:
    def __init__(self, method: str = "none") -> None:
        if method not in {"none", "platt", "isotonic"}:
            raise ValueError("method must be one of: none, platt, isotonic")
        self.method = method

    def fit(self, y_true, y_proba):
        y = np.asarray(y_true, dtype=int)
        p = _clip_proba(y_proba)
        if self.method == "none":
            self.model_ = None
        elif self.method == "platt":
            self.model_ = LogisticRegression(solver="lbfgs", max_iter=1000)
            self.model_.fit(_logit(p).reshape(-1, 1), y)
        else:
            self.model_ = IsotonicRegression(out_of_bounds="clip")
            self.model_.fit(p, y)
        return self

    def transform(self, y_proba) -> np.ndarray:
        p = _clip_proba(y_proba)
        if self.method == "none":
            return p
        if self.method == "platt":
            return self.model_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.asarray(self.model_.predict(p), dtype=float)

    def fit_transform(self, y_true, y_proba) -> np.ndarray:
        self.fit(y_true, y_proba)
        return self.transform(y_proba)


def expected_calibration_error(y_true, y_proba, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = _clip_proba(y_proba)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, bins[1:-1], right=True)
    ece = 0.0
    for bin_idx in range(n_bins):
        mask = bin_ids == bin_idx
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibration_metric_row(
    model: str,
    split: str,
    method: str,
    y_true,
    raw_proba,
    calibrated_proba,
    run_id: str,
) -> dict:
    return {
        "model": model,
        "split": split,
        "calibration_method": method,
        "run_id": run_id,
        "raw_brier": float(brier_score_loss(y_true, _clip_proba(raw_proba))),
        "calibrated_brier": float(brier_score_loss(y_true, _clip_proba(calibrated_proba))),
        "raw_ece": expected_calibration_error(y_true, raw_proba),
        "calibrated_ece": expected_calibration_error(y_true, calibrated_proba),
    }


def _clip_proba(y_proba) -> np.ndarray:
    return np.clip(np.asarray(y_proba, dtype=float), 1e-6, 1.0 - 1e-6)


def _logit(y_proba) -> np.ndarray:
    p = _clip_proba(y_proba)
    return np.log(p / (1.0 - p))


def plot_roc_curve(y_true, y_proba, path: str | Path, label: str = "model") -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, name=label, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", linewidth=1)
    ax.set_title("ROC Curve")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pr_curve(y_true, y_proba, path: str | Path, label: str = "model") -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=label, ax=ax)
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_calibration_curve(y_true, y_proba, path: str | Path, n_bins: int = 10) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(prob_pred, prob_true, marker="o", label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed target rate")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_proba, threshold: float, path: str | Path) -> None:
    y_pred = (y_proba >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(matrix, display_labels=["No difficulty", "Difficulty"]).plot(ax=ax, values_format="d")
    ax.set_title(f"Confusion Matrix at {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_lift_chart(y_true, y_proba, path: str | Path) -> None:
    lift = decile_lift_table(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(lift["decile"].astype(str), lift["target_rate"])
    ax.set_xlabel("Risk decile, highest score first")
    ax.set_ylabel("Observed repayment difficulty rate")
    ax.set_title("Lift by Risk Decile")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
