from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from .calibration import plot_calibration_curve, plot_confusion_matrix, plot_lift_chart, plot_pr_curve, plot_roc_curve
from .config import RESULTS_DIR, VALIDATION_SWITCH_ROC_AUC
from .evaluate import decile_lift_table
from .explain import local_error_examples
from .fairness import audit_predictions
from .utils import log, markdown_table, write_json


def write_final_model_selection(
    metrics: pd.DataFrame,
    selected_validation: pd.Series,
    selected_test: pd.Series,
    results_dir: str | Path = RESULTS_DIR,
) -> None:
    results_dir = Path(results_dir)
    run_id = _display_value(selected_validation.get("run_id"))
    run_artifact_dir = _display_value(selected_validation.get("run_artifact_dir"))
    roc_auc_ci = _format_bootstrap_ci(results_dir, "roc_auc")
    ap_ci = _format_bootstrap_ci(results_dir, "average_precision")
    shap_table = _top_shap_summary(results_dir, top_n=10)
    content = f"""# Final Model Selection

## Selection Rule

The final model is selected using validation `{selected_validation['selection_metric']}` only. The frozen local test split is used after selection for final reporting.
The `{VALIDATION_SWITCH_ROC_AUC:.2f}` ROC-AUC value is an informal stretch target, not an official benchmark or hard pass/fail rule. Frozen-test ROC-AUC is confirmation evidence, not the selector.

## Selected Model

- Run ID: `{run_id}`
- Run artifact dir: `{run_artifact_dir}`
- Model: `{selected_validation['model']}`
- Feature set: `{selected_validation['feature_set']}`
- Threshold policy: `{selected_validation['threshold_policy']}`
- Threshold: `{float(selected_validation['threshold']):.6f}`

## Validation Metrics

- ROC-AUC: `{float(selected_validation['roc_auc']):.4f}`
- Clears informal 0.80 stretch target: `{'yes' if validation_clears_switch_target(selected_validation) else 'no'}`
- Average precision: `{float(selected_validation['average_precision']):.4f}`
- F1: `{float(selected_validation['f1']):.4f}`
- Precision: `{float(selected_validation['precision']):.4f}`
- Recall: `{float(selected_validation['recall']):.4f}`

## Frozen-Test Metrics

- ROC-AUC: `{float(selected_test['roc_auc']):.4f}`
- ROC-AUC 95% bootstrap CI: `{roc_auc_ci}`
- Average precision: `{float(selected_test['average_precision']):.4f}`
- Average precision 95% bootstrap CI: `{ap_ci}`
- F1: `{float(selected_test['f1']):.4f}`
- Precision: `{float(selected_test['precision']):.4f}`
- Recall: `{float(selected_test['recall']):.4f}`
- Brier score: `{float(selected_test['brier_score']):.4f}`
- Top 20% capture: `{float(selected_test['top_20pct_capture_rate']):.4f}`

## Overfit / Underfit Diagnostic

- Train ROC-AUC: `{selected_test.get('train_roc_auc', 'n/a')}`
- Validation ROC-AUC: `{selected_test.get('validation_roc_auc', 'n/a')}`
- Generalization gap: `{selected_test.get('roc_auc_generalization_gap', 'n/a')}`
- Diagnostic: `{selected_test.get('fit_diagnostic', 'n/a')}`

## Explainability

Top SHAP features are saved in `shap_summary.csv`; the plot is saved in `plots/shap_summary.png`.

{markdown_table(shap_table)}

## Guardrail

No frozen-test labels were used for feature generation, imputation fitting, threshold selection, model selection, calibration choice, or ensemble weighting.
"""
    (results_dir / "final_model_selection.md").write_text(content)


def write_handoff(
    metrics: pd.DataFrame,
    feature_group_summary: pd.DataFrame | None,
    fairness_gaps: pd.DataFrame | None,
    selected_validation: pd.Series,
    selected_test: pd.Series,
    results_dir: str | Path = RESULTS_DIR,
) -> None:
    results_dir = Path(results_dir)
    validation_clears_080 = validation_clears_switch_target(selected_validation)
    frozen_exceeds_080 = float(selected_test["roc_auc"]) > VALIDATION_SWITCH_ROC_AUC
    run_id = _display_value(selected_validation.get("run_id"))
    run_artifact_dir = _display_value(selected_validation.get("run_artifact_dir"))
    recommendation = go_no_go_recommendation(selected_validation, selected_test)
    roc_auc_ci = _format_bootstrap_ci(results_dir, "roc_auc")
    ap_ci = _format_bootstrap_ci(results_dir, "average_precision")
    shap_table = _top_shap_summary(results_dir, top_n=20)

    model_table = metrics[
        [
            "model",
            "feature_set",
            "split",
            "selection_metric",
            "roc_auc",
            "average_precision",
            "f1",
            "precision",
            "recall",
            "brier_score",
            "top_20pct_capture_rate",
            "fp",
            "fn",
            "fit_diagnostic",
        ]
    ].copy()

    content = f"""# Home Credit GPT Handoff

## Executive Summary

- Run ID: `{run_id}`
- Run artifact dir: `{run_artifact_dir}`
- Best validation-selected model: `{selected_validation['model']}`
- Feature set: `{selected_validation['feature_set']}`
- Validation ROC-AUC: `{float(selected_validation['roc_auc']):.4f}`
- Frozen-test ROC-AUC: `{float(selected_test['roc_auc']):.4f}`
- Frozen-test average precision: `{float(selected_test['average_precision']):.4f}`
- Frozen-test ROC-AUC 95% bootstrap CI: `{roc_auc_ci}`
- Frozen-test AP 95% bootstrap CI: `{ap_ci}`
- Top 20% capture: `{float(selected_test['top_20pct_capture_rate']):.4f}`
- Clears informal 0.80 validation stretch target: `{'yes' if validation_clears_080 else 'no'}`
- Frozen-test exceeds informal 0.80 stretch target: `{'yes' if frozen_exceeds_080 else 'no'}`
- Recommendation: `{recommendation}`

## Model Comparison

{markdown_table(model_table)}

## Explainability

SHAP was generated for the validation-selected frozen-test feature frame. The full table is in `shap_summary.csv`; the plot is in `plots/shap_summary.png`.

{markdown_table(shap_table)}

## Feature Groups

{markdown_table(feature_group_summary)}

## Fairness Gap Summary

{markdown_table(fairness_gaps)}

## False Result Checks

The model comparison table includes false positives (`fp`) and false negatives (`fn`) for each evaluated split and threshold policy. The saved `final_test_predictions.csv` contains row-level probabilities, predictions, actual labels, and subgroup audit columns.

## Guardrails

- Local frozen-test labels were not used for model selection.
- `TARGET` was not used in feature generation.
- Thresholds were selected on validation predictions only.
- Ensemble weights, if used, were selected on validation predictions only.
- This project is a research benchmark and not deployment-ready.

## Key Output Files

- `metrics.csv`
- `model_comparison.csv`
- `final_test_predictions.csv`
- `shap_summary.csv`
- `plots/shap_summary.png`
- `final_model_selection.md`
- `fairness_audit.md`
- `home_credit_gpt_handoff.md`
"""
    (results_dir / "home_credit_gpt_handoff.md").write_text(content)


def write_go_no_go(metrics: pd.DataFrame, results_dir: str | Path = RESULTS_DIR) -> None:
    results_dir = Path(results_dir)
    if metrics.empty:
        recommendation = "continue testing"
        selected_validation = None
        selected_test = None
    else:
        selected_validation, selected_test = select_report_rows(metrics)
        recommendation = go_no_go_recommendation(selected_validation, selected_test)
    best = pd.DataFrame([selected_test]) if selected_test is not None else None
    selected = pd.DataFrame([selected_validation]) if selected_validation is not None else None
    if selected_validation is None or selected_test is None:
        gate_summary = "No validation-selected model is available yet."
    else:
        gate_summary = "\n".join(
            [
                f"- Validation ROC-AUC: `{float(selected_validation['roc_auc']):.4f}`",
                f"- Informal validation ROC-AUC stretch target: `around {VALIDATION_SWITCH_ROC_AUC:.2f}`",
                f"- Frozen-test ROC-AUC: `{float(selected_test['roc_auc']):.4f}`",
            ]
        )
    content = f"""# Home Credit Go / No-Go

Recommendation: `{recommendation}`

## Gate Summary

{gate_summary}

## Validation-Selected Model

{markdown_table(selected)}

## Matching Frozen-Test Row

{markdown_table(best)}
"""
    (results_dir / "home_credit_go_no_go.md").write_text(content)


def load_report_metrics(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    results_dir = Path(results_dir)
    for name in ["metrics.csv", "metrics_history.csv"]:
        path = results_dir / name
        if not path.exists():
            continue
        metrics = pd.read_csv(path)
        if "is_sample" in metrics.columns:
            non_sample = metrics[~metrics["is_sample"].map(_as_bool).fillna(False)].copy()
            if not non_sample.empty:
                metrics = non_sample
        if not metrics.empty:
            return metrics
    return pd.DataFrame()


def select_report_rows(metrics: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    validation = metrics[(metrics["split"] == "validation") & (metrics["threshold_policy"] == "max_f1")].copy()
    if validation.empty:
        validation = metrics[metrics["split"] == "validation"].copy()
    if validation.empty:
        raise ValueError("No validation rows are available for report selection.")
    validation = validation.sort_values(["roc_auc", "average_precision", "f1"], ascending=[False, False, False]).iloc[0]
    tests = metrics[
        (metrics["run_id"] == validation["run_id"])
        & (metrics["split"] == "frozen_test")
        & (metrics["threshold_policy"] == validation["threshold_policy"])
    ]
    if tests.empty:
        tests = metrics[(metrics["run_id"] == validation["run_id"]) & (metrics["split"] == "frozen_test")]
    if tests.empty:
        raise ValueError("No frozen-test row matched the selected validation model.")
    return validation, tests.iloc[0]


def validation_clears_switch_target(selected_validation: pd.Series) -> bool:
    return float(selected_validation["roc_auc"]) > VALIDATION_SWITCH_ROC_AUC


def _format_bootstrap_ci(results_dir: Path, metric: str) -> str:
    path = results_dir / "bootstrap_confidence_intervals.csv"
    if not path.exists():
        return "n/a"
    try:
        intervals = pd.read_csv(path)
    except Exception:
        return "n/a"
    row = intervals[intervals["metric"].eq(metric)]
    if row.empty:
        return "n/a"
    row = row.iloc[0]
    return f"{float(row['ci_low']):.4f} to {float(row['ci_high']):.4f} (n={int(row['n_bootstrap'])})"


def _top_shap_summary(results_dir: Path, top_n: int = 20) -> pd.DataFrame:
    path = results_dir / "shap_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        shap = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if shap.empty or "feature" not in shap.columns:
        return shap.head(top_n)
    if "status" in shap.columns:
        shap = shap[shap["status"].eq("ok")].copy()
    if shap.empty:
        return pd.DataFrame()
    columns = [col for col in ["feature", "mean_abs_shap", "explained_model"] if col in shap.columns]
    return shap[columns].head(top_n).reset_index(drop=True)


def go_no_go_recommendation(selected_validation: pd.Series, selected_test: pd.Series) -> str:
    validation_clears_080 = validation_clears_switch_target(selected_validation)
    frozen_exceeds_080 = float(selected_test["roc_auc"]) > VALIDATION_SWITCH_ROC_AUC
    if validation_clears_080 and frozen_exceeds_080:
        return "strong research result; still not deployment-ready without fairness and drift review"
    return "promising research result; use as a ranking benchmark, not a production credit decision model"


def sync_selected_artifacts(
    selected_validation: pd.Series,
    selected_test: pd.Series,
    results_dir: str | Path = RESULTS_DIR,
) -> pd.DataFrame:
    results_dir = Path(results_dir)
    predictions_path = find_selected_predictions_path(selected_validation, results_dir)
    metadata = {
        "model": selected_validation.get("model"),
        "feature_set": selected_validation.get("feature_set"),
        "selection_metric": selected_validation.get("selection_metric"),
        "threshold_policy": selected_validation.get("threshold_policy"),
        "threshold": _to_float(selected_validation.get("threshold")),
        "seed": _to_int(selected_validation.get("seed")),
        "sample_rows": _to_int(selected_validation.get("sample_rows")),
        "is_sample": bool(_as_bool(selected_validation.get("is_sample", False))),
        "run_started_at": selected_validation.get("run_started_at"),
        "run_id": selected_validation.get("run_id"),
        "validation_roc_auc": _to_float(selected_validation.get("roc_auc")),
        "frozen_test_roc_auc": _to_float(selected_test.get("roc_auc")),
        "frozen_test_average_precision": _to_float(selected_test.get("average_precision")),
    }
    model_path = _path_from_value(selected_validation.get("model_path"))
    if model_path is not None and model_path.exists():
        target_model_path = results_dir / "best_model.joblib"
        if model_path.resolve() != target_model_path.resolve():
            shutil.copy2(model_path, target_model_path)
        metadata["model_path"] = str(results_dir / "best_model.joblib")
    else:
        metadata["model_path"] = None
        metadata["model_artifact_note"] = "No saved model artifact path was available in metrics history for this selected run."
    run_dir = _path_from_value(selected_validation.get("run_artifact_dir"))
    if run_dir is not None and run_dir.exists():
        for name in [
            "feature_importance.csv",
            "run_manifest.csv",
            "feature_group_summary.csv",
            "model_input_schema.json",
            "preprocessor.joblib",
        ]:
            source = run_dir / name
            if source.exists():
                shutil.copy2(source, results_dir / name)
                metadata[name.replace(".", "_path")] = str(results_dir / name)
        metadata_path = run_dir / "final_model_metadata.json"
        if metadata_path.exists():
            metadata["source_metadata_path"] = str(metadata_path)

    if predictions_path is None:
        metadata["predictions_path"] = None
        write_json(results_dir / "final_model_metadata.json", metadata)
        return pd.DataFrame()

    predictions = pd.read_csv(predictions_path)
    predictions.to_csv(results_dir / "final_test_predictions.csv", index=False)
    metadata["predictions_path"] = str(results_dir / "final_test_predictions.csv")
    write_json(results_dir / "final_model_metadata.json", metadata)

    y_true = predictions["actual"].astype(int)
    y_proba = predictions["predicted_probability"].astype(float)
    threshold = float(selected_test["threshold"])
    decile_lift_table(y_true, y_proba).to_csv(results_dir / "lift_table.csv", index=False)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    label = str(selected_validation["model"])
    plot_roc_curve(y_true, y_proba, plots_dir / "roc_curve.png", label=label)
    plot_pr_curve(y_true, y_proba, plots_dir / "pr_curve.png", label=label)
    plot_calibration_curve(y_true, y_proba, plots_dir / "calibration_curve.png")
    plot_confusion_matrix(y_true, y_proba, threshold, plots_dir / "confusion_matrix.png")
    plot_lift_chart(y_true, y_proba, plots_dir / "lift_chart.png")
    local_error_examples(
        y_true.to_numpy(),
        y_proba.to_numpy(),
        threshold,
        ids=predictions["SK_ID_CURR"].to_numpy() if "SK_ID_CURR" in predictions else None,
    ).to_csv(results_dir / "local_explanations.csv", index=False)
    _, fairness_gaps = audit_predictions(predictions, results_dir=results_dir)
    return fairness_gaps


def find_selected_predictions_path(selected_validation: pd.Series, results_dir: Path) -> Path | None:
    direct = _path_from_value(selected_validation.get("predictions_path"))
    if direct is not None and direct.exists():
        return direct
    run_dir = _path_from_value(selected_validation.get("run_artifact_dir"))
    if run_dir is not None:
        candidate = run_dir / "final_test_predictions.csv"
        if candidate.exists():
            return candidate
    if {"feature_set", "seed", "run_started_at"}.issubset(selected_validation.index):
        try:
            stamp = pd.to_datetime(selected_validation["run_started_at"]).strftime("%Y%m%d_%H%M%S")
            candidate = results_dir / f"final_test_predictions_{selected_validation['feature_set']}_seed{int(selected_validation['seed'])}_{stamp}.csv"
            if candidate.exists():
                return candidate
        except Exception:
            pass
    return None


def _path_from_value(value) -> Path | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    return Path(str(value))


def _display_value(value, default: str = "n/a") -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return default
    return str(value)


def _to_float(value):
    return None if value is None or pd.isna(value) else float(value)


def _to_int(value):
    return None if value is None or pd.isna(value) else int(value)


def _as_bool(value) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write Home Credit reports from saved result CSVs.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--go-no-go", action="store_true")
    parser.add_argument("--handoff", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = load_report_metrics(args.results_dir)
    if args.go_no_go:
        write_go_no_go(metrics, args.results_dir)
        log(f"reports: wrote {args.results_dir / 'home_credit_go_no_go.md'}")
    if args.handoff:
        if metrics.empty:
            raise FileNotFoundError(f"Missing or empty metrics in {args.results_dir}")
        metrics.to_csv(args.results_dir / "metrics.csv", index=False)
        metrics.to_csv(args.results_dir / "model_comparison.csv", index=False)
        validation, test = select_report_rows(metrics)
        synced_fairness = sync_selected_artifacts(validation, test, args.results_dir)
        feature_groups = pd.read_csv(args.results_dir / "feature_group_summary.csv") if (args.results_dir / "feature_group_summary.csv").exists() else pd.DataFrame()
        fairness = synced_fairness if not synced_fairness.empty else pd.read_csv(args.results_dir / "fairness_audit_gap_summary.csv") if (args.results_dir / "fairness_audit_gap_summary.csv").exists() else pd.DataFrame()
        write_final_model_selection(metrics, validation, test, args.results_dir)
        write_handoff(metrics, feature_groups, fairness, validation, test, args.results_dir)
        log(f"reports: wrote {args.results_dir / 'home_credit_gpt_handoff.md'}")


if __name__ == "__main__":
    main()
