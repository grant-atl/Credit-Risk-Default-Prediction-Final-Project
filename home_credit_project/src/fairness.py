from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import FAIRNESS_AUDIT_ATTRIBUTES, RESULTS_DIR
from .utils import markdown_table


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def group_metrics(group: pd.DataFrame) -> dict[str, Any]:
    y_true = group["actual"].astype(int).to_numpy()
    y_pred = group["predicted"].astype(int).to_numpy()
    proba = group["predicted_probability"].astype(float).to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "n": int(len(group)),
        "target_rate": float(np.mean(y_true)) if len(y_true) else float("nan"),
        "mean_score": float(np.mean(proba)) if len(proba) else float("nan"),
        "roc_auc": _roc_auc(y_true, proba),
        "selection_rate": float(np.mean(y_pred == 1)) if len(y_pred) else float("nan"),
        "true_positive_rate": _safe_divide(tp, tp + fn),
        "false_positive_rate": _safe_divide(fp, fp + tn),
        "false_negative_rate": _safe_divide(fn, tp + fn),
        "precision": _safe_divide(tp, tp + fp),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def group_metric_table(predictions: pd.DataFrame, attribute: str) -> pd.DataFrame:
    rows = []
    if attribute not in predictions.columns:
        return pd.DataFrame()
    for group_name, group in predictions.groupby(attribute, dropna=False):
        row = group_metrics(group)
        row["attribute"] = attribute
        row["group"] = str(group_name)
        rows.append(row)
    return pd.DataFrame(rows)


def gap_summary(table: pd.DataFrame) -> dict[str, Any]:
    def gap(metric: str) -> float:
        values = table[metric].dropna().astype(float)
        return float(values.max() - values.min()) if not values.empty else float("nan")

    return {
        "attribute": table["attribute"].iloc[0],
        "n_groups": int(table["group"].nunique()),
        "roc_auc_gap": gap("roc_auc"),
        "selection_rate_gap": gap("selection_rate"),
        "true_positive_rate_gap": gap("true_positive_rate"),
        "false_positive_rate_gap": gap("false_positive_rate"),
        "false_negative_rate_gap": gap("false_negative_rate"),
        "precision_gap": gap("precision"),
        "equalized_odds_gap": max(gap("true_positive_rate"), gap("false_positive_rate")),
    }


def audit_predictions(
    predictions: pd.DataFrame,
    attributes: list[str] | None = None,
    results_dir: str | Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    attributes = attributes or FAIRNESS_AUDIT_ATTRIBUTES
    group_frames = []
    gap_rows = []
    for attribute in attributes:
        table = group_metric_table(predictions, attribute)
        if table.empty:
            continue
        group_frames.append(table)
        gap_rows.append(gap_summary(table))
    by_group = pd.concat(group_frames, ignore_index=True) if group_frames else pd.DataFrame()
    gaps = pd.DataFrame(gap_rows)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    by_group.to_csv(results_dir / "fairness_audit_by_group.csv", index=False)
    gaps.to_csv(results_dir / "fairness_audit_gap_summary.csv", index=False)
    write_fairness_report(by_group, gaps, results_dir / "fairness_audit.md")
    return by_group, gaps


def sample_reweighting_weights(
    X: pd.DataFrame,
    attributes: list[str] | None = None,
    clip_min: float = 0.5,
    clip_max: float = 3.0,
) -> pd.Series:
    """Compute simple inverse-frequency subgroup weights for mitigation experiments."""
    attributes = attributes or ["CODE_GENDER", "age_bin", "NAME_INCOME_TYPE", "NAME_HOUSING_TYPE"]
    available = [col for col in attributes if col in X.columns]
    if not available:
        return pd.Series(1.0, index=X.index, name="sample_weight")
    weight_parts = []
    for attribute in available:
        values = X[attribute].astype("string").fillna("__missing__")
        frequencies = values.value_counts(normalize=True, dropna=False)
        weights = values.map(lambda value: 1.0 / max(float(frequencies.get(value, 0.0)), 1e-6)).astype(float)
        weights = weights / float(weights.mean())
        weight_parts.append(weights)
    combined = pd.concat(weight_parts, axis=1).mean(axis=1).clip(clip_min, clip_max)
    combined = combined / float(combined.mean())
    combined = combined.clip(clip_min, clip_max)
    return combined.rename("sample_weight")


def fairness_threshold_mitigation_report(
    validation_predictions: pd.DataFrame,
    frozen_predictions: pd.DataFrame,
    attributes: list[str] | None = None,
    base_threshold: float | None = None,
    min_group_size: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Learn group thresholds on validation and report frozen-test gap changes."""
    attributes = attributes or FAIRNESS_AUDIT_ATTRIBUTES
    if base_threshold is None:
        base_threshold = float(validation_predictions["threshold"].iloc[0])
    target_selection_rate = float((validation_predictions["predicted_probability"] >= base_threshold).mean())
    threshold_rows = []
    mitigation_rows = []
    for attribute in attributes:
        if attribute not in validation_predictions.columns or attribute not in frozen_predictions.columns:
            continue
        thresholds = {}
        validation_group_values = validation_predictions[attribute].astype("string").fillna("__missing__")
        for group_name, group in validation_predictions.assign(_fairness_group=validation_group_values).groupby("_fairness_group", dropna=False):
            if len(group) < min_group_size:
                thresholds[str(group_name)] = base_threshold
                continue
            probabilities = group["predicted_probability"].astype(float).to_numpy()
            if target_selection_rate <= 0:
                threshold = 1.0
            elif target_selection_rate >= 1:
                threshold = 0.0
            else:
                threshold = float(np.quantile(probabilities, 1.0 - target_selection_rate))
            thresholds[str(group_name)] = threshold
            threshold_rows.append(
                {
                    "attribute": attribute,
                    "group": str(group_name),
                    "validation_rows": int(len(group)),
                    "base_threshold": base_threshold,
                    "mitigated_threshold": threshold,
                    "target_selection_rate": target_selection_rate,
                }
            )

        mitigated = frozen_predictions.copy()
        group_values = mitigated[attribute].astype("string").fillna("__missing__")
        mitigated_thresholds = group_values.map(lambda value: thresholds.get(str(value), base_threshold)).astype(float)
        mitigated["threshold"] = mitigated_thresholds
        mitigated["predicted"] = (mitigated["predicted_probability"].astype(float) >= mitigated_thresholds).astype(int)

        before_table = group_metric_table(frozen_predictions, attribute)
        after_table = group_metric_table(mitigated, attribute)
        if before_table.empty or after_table.empty:
            continue
        before = gap_summary(before_table)
        after = gap_summary(after_table)
        for metric in [
            "selection_rate_gap",
            "true_positive_rate_gap",
            "false_positive_rate_gap",
            "false_negative_rate_gap",
            "precision_gap",
            "equalized_odds_gap",
        ]:
            mitigation_rows.append(
                {
                    "attribute": attribute,
                    "metric": metric,
                    "before": before.get(metric),
                    "after": after.get(metric),
                    "delta": after.get(metric) - before.get(metric),
                }
            )
    return pd.DataFrame(threshold_rows), pd.DataFrame(mitigation_rows)


def write_fairness_report(by_group: pd.DataFrame, gaps: pd.DataFrame, path: str | Path) -> None:
    report = f"""# Home Credit Fairness / Subgroup Audit

This is a post-hoc research audit, not a legal fairness certification. Small groups should be interpreted cautiously.

## Gap Summary

{markdown_table(gaps)}

## Group Metrics

{markdown_table(by_group)}

## Notes

- `false_positive_rate` measures applicants without repayment difficulty who were flagged as high risk.
- `false_negative_rate` measures applicants with repayment difficulty who were not flagged.
- `equalized_odds_gap` is the larger of the TPR gap and FPR gap for each audited attribute.
"""
    Path(path).write_text(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit saved Home Credit frozen-test predictions.")
    parser.add_argument("--predictions-path", type=Path, default=RESULTS_DIR / "final_test_predictions.csv")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions_path)
    _, gaps = audit_predictions(predictions, results_dir=args.results_dir)
    print(f"Fairness audit written to {args.results_dir / 'fairness_audit.md'}")
    if not gaps.empty:
        print(gaps.to_string(index=False))


if __name__ == "__main__":
    main()
