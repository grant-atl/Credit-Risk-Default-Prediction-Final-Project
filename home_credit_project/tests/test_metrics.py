import numpy as np
import pandas as pd

from home_credit_project.src.evaluate import compute_binary_metrics, top_k_capture_rates
from home_credit_project.src.fairness import group_metrics
from home_credit_project.src.reports import go_no_go_recommendation, select_report_rows


def test_metrics_include_false_positive_and_false_negative_counts():
    metrics = compute_binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9], threshold=0.5)

    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["tn"] == 1


def test_top_k_capture_rates():
    capture = top_k_capture_rates([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], ks=(0.25, 0.50))

    assert np.isclose(capture["top_25pct_capture_rate"], 0.5)
    assert np.isclose(capture["top_50pct_capture_rate"], 0.5)


def test_report_selection_uses_validation_before_frozen_test():
    metrics = pd.DataFrame(
        [
            {"run_id": "a", "model": "low_validation", "split": "validation", "threshold_policy": "max_f1", "roc_auc": 0.70, "average_precision": 0.20, "f1": 0.20},
            {"run_id": "a", "model": "low_validation", "split": "frozen_test", "threshold_policy": "max_f1", "roc_auc": 0.99, "average_precision": 0.90, "f1": 0.90},
            {"run_id": "b", "model": "high_validation", "split": "validation", "threshold_policy": "max_f1", "roc_auc": 0.80, "average_precision": 0.25, "f1": 0.25},
            {"run_id": "b", "model": "high_validation", "split": "frozen_test", "threshold_policy": "max_f1", "roc_auc": 0.75, "average_precision": 0.22, "f1": 0.22},
        ]
    )

    selected_validation, selected_test = select_report_rows(metrics)

    assert selected_validation["model"] == "high_validation"
    assert selected_test["run_id"] == "b"


def test_go_no_go_requires_validation_gate_before_switching():
    selected_validation = pd.Series({"roc_auc": 0.7949})
    selected_test = pd.Series({"roc_auc": 0.8002})

    assert go_no_go_recommendation(selected_validation, selected_test).startswith("promising research result")

    selected_validation = pd.Series({"roc_auc": 0.805})
    selected_test = pd.Series({"roc_auc": 0.8002})

    assert go_no_go_recommendation(selected_validation, selected_test).startswith("strong research result")
