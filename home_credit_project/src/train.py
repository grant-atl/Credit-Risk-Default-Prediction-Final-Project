from __future__ import annotations

import argparse
import ast
import atexit
import shlex
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .advanced_models import run_autogluon_benchmark
from .calibration import ProbabilityCalibrator, calibration_metric_row, plot_calibration_curve, plot_confusion_matrix, plot_lift_chart, plot_pr_curve, plot_roc_curve
from .config import DEFAULT_DATA_DIR, ID_COLUMN, REQUIRED_FILES, RESULTS_DIR, TARGET_COLUMN, VALIDATION_SWITCH_ROC_AUC
from .data import sample_training_rows, validate_home_credit_files, write_data_setup
from .encoding import add_oof_target_encoding
from .ensemble import OOFLogisticStackingClassifier, OOFLightGBMStackingClassifier, RankAverageProbabilityEnsemble, SeedAverageEnsemble, ValidationWeightedProbabilityEnsemble
from .evaluate import METRIC_COLUMNS, bootstrap_metric_intervals, cost_threshold_table, make_metric_row, predict_positive_proba, select_best_validation_model
from .explain import local_error_examples, model_feature_importance_table, save_permutation_importance, save_shap_summary
from .ext_source_imputation import add_ext_source_1_imputation
from .fairness import audit_predictions, fairness_threshold_mitigation_report, sample_reweighting_weights
from .feature_matrix import FEATURE_SETS, build_feature_matrix, matrix_summaries, save_matrix_summaries
from .feature_selection import select_feature_columns, select_features_null_importance
from .models import available_model_names, build_model, prepare_model_frame
from .reports import go_no_go_recommendation, write_final_model_selection, write_go_no_go, write_handoff
from .schema import save_model_input_schema
from .split import save_split_indices, train_validation_frozen_test_split
from .thresholding import find_best_threshold
from .tune import build_tuned_model, tune_model_optuna, tune_model_random_search
from .utils import ensure_directories, log, set_global_seed, write_json


class _TerminalTee:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8") if streams else "utf-8"

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(bool(getattr(stream, "isatty", lambda: False)()) for stream in self.streams)


def _start_terminal_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")
    handle.write("# Terminal Log\n\n```text\n")
    handle.flush()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = _TerminalTee(original_stdout, handle)
    sys.stderr = _TerminalTee(original_stderr, handle)
    closed = False

    def close_log() -> None:
        nonlocal closed
        if closed:
            return
        closed = True
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        handle.write("\n```\n")
        handle.close()

    atexit.register(close_log)
    return close_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Home Credit repayment difficulty models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="application_only")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dummy", "logistic", "lightgbm", "catboost", "xgboost", "autogluon"],
        help="Model names: dummy logistic lightgbm catboost xgboost extra_trees mlp torch_mlp autogluon.",
    )
    parser.add_argument("--fairness-mode", choices=["benchmark", "fair_drop_sensitive", "both"], default="benchmark")
    parser.add_argument("--fairness-mitigation", choices=["none", "reweight"], default="none")
    parser.add_argument("--selection-metric", choices=["roc_auc", "average_precision", "f1"], default="roc_auc")
    parser.add_argument("--threshold-policy", choices=["max_f1", "max_f2"], default="max_f1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--include-ensemble", action="store_true")
    parser.add_argument("--include-oof-stacker", action="store_true")
    parser.add_argument("--include-oof-lightgbm-stacker", action="store_true")
    parser.add_argument("--include-seed-ensemble", action="store_true", help="Blend predictions from prior seed runs in results/runs/.")
    parser.add_argument("--null-importance-selection", action="store_true", help="Drop features with actual importance <= shuffled importance.")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tuner", choices=["random", "optuna"], default="random")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--calibration", choices=["none", "platt", "isotonic"], default="none")
    parser.add_argument("--ext-source-imputation", action="store_true")
    parser.add_argument("--feature-selection", action="store_true", help="Drop unstable/highly correlated raw features using only the train split.")
    parser.add_argument("--max-missing-feature-rate", type=float, default=0.995)
    parser.add_argument("--corr-threshold", type=float, default=0.98)
    parser.add_argument("--max-selected-features", type=int, default=None)
    parser.add_argument("--target-encoding", action="store_true", help="Add CV-smoothed target encodings for high-cardinality categoricals.")
    parser.add_argument("--target-encoding-smoothing", type=float, default=10.0)
    parser.add_argument("--autogluon-time-limit", type=int, default=3600)
    parser.add_argument(
        "--autogluon-profile",
        choices=["trees", "full"],
        default="trees",
        help="AutoGluon search profile. trees avoids long CPU neural-net fits; full allows AutoGluon's complete preset.",
    )
    parser.add_argument(
        "--autogluon-fold-strategy",
        choices=["sequential_local", "parallel_local"],
        default="sequential_local",
        help="AutoGluon bagged-fold fitting strategy. sequential_local is slower but avoids Ray/macOS process-permission crashes.",
    )
    parser.add_argument("--permutation-repeats", type=int, default=0)
    parser.add_argument("--autogluon-importance-sample-size", type=int, default=2000)
    parser.add_argument("--shap-sample-size", type=int, default=1000)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--null-importance-iterations", type=int, default=5)
    return parser.parse_args()


def _required_keys_for_feature_set(feature_set: str) -> list[str]:
    keys = ["application_train"]
    if feature_set in {"application_plus_bureau", "all_relational", "all_relational_selected"}:
        keys.extend(["bureau", "bureau_balance"])
    if feature_set in {"application_plus_previous", "all_relational", "all_relational_selected"}:
        keys.append("previous_application")
    if feature_set in {"application_plus_installments", "all_relational", "all_relational_selected"}:
        keys.append("installments_payments")
    if feature_set in {"application_plus_pos_cash", "all_relational", "all_relational_selected"}:
        keys.append("pos_cash_balance")
    if feature_set in {"application_plus_credit_card", "all_relational", "all_relational_selected"}:
        keys.append("credit_card_balance")
    return keys


def _check_required_files(data_dir: Path, feature_set: str) -> list[Path]:
    required = _required_keys_for_feature_set(feature_set)
    missing = [data_dir / REQUIRED_FILES[key] for key in required if not (data_dir / REQUIRED_FILES[key]).exists()]
    if missing:
        write_data_setup(missing, data_dir)
    return missing


def _fairness_modes(mode: str) -> list[str]:
    return ["benchmark", "fair_drop_sensitive"] if mode == "both" else [mode]


def _score_model(
    model_name: str,
    feature_set: str,
    selection_metric: str,
    threshold_policy: str,
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_frozen_test,
    y_frozen_test,
    run_id: str | None = None,
    calibration_method: str = "none",
) -> tuple[list[dict], dict[str, np.ndarray | float], list[dict]]:
    raw_train_proba = predict_positive_proba(model, X_train)
    raw_validation_proba = predict_positive_proba(model, X_validation)
    raw_frozen_test_proba = predict_positive_proba(model, X_frozen_test)
    calibrator = ProbabilityCalibrator(calibration_method).fit(y_validation, raw_validation_proba)
    train_proba = calibrator.transform(raw_train_proba)
    validation_proba = calibrator.transform(raw_validation_proba)
    frozen_test_proba = calibrator.transform(raw_frozen_test_proba)
    train_auc = roc_auc_score(y_train, train_proba)
    validation_auc = roc_auc_score(y_validation, validation_proba)
    threshold = find_best_threshold(y_validation, validation_proba, metric=threshold_policy.replace("max_", ""))
    run_id = run_id or str(uuid.uuid4())
    calibration_rows = [
        calibration_metric_row(model_name, "train", calibration_method, y_train, raw_train_proba, train_proba, run_id),
        calibration_metric_row(model_name, "validation", calibration_method, y_validation, raw_validation_proba, validation_proba, run_id),
        calibration_metric_row(model_name, "frozen_test", calibration_method, y_frozen_test, raw_frozen_test_proba, frozen_test_proba, run_id),
    ]
    rows = [
        make_metric_row(
            model=model_name,
            feature_set=feature_set,
            split="validation",
            selection_metric=selection_metric,
            threshold_policy=threshold_policy,
            y_true=y_validation,
            y_proba=validation_proba,
            threshold=threshold,
            run_id=run_id,
            train_roc_auc=train_auc,
            validation_roc_auc=validation_auc,
        ),
        make_metric_row(
            model=model_name,
            feature_set=feature_set,
            split="frozen_test",
            selection_metric=selection_metric,
            threshold_policy=threshold_policy,
            y_true=y_frozen_test,
            y_proba=frozen_test_proba,
            threshold=threshold,
            run_id=run_id,
            train_roc_auc=train_auc,
            validation_roc_auc=validation_auc,
        ),
        make_metric_row(
            model=model_name,
            feature_set=feature_set,
            split="frozen_test",
            selection_metric=selection_metric,
            threshold_policy="fixed_0_5",
            y_true=y_frozen_test,
            y_proba=frozen_test_proba,
            threshold=0.5,
            run_id=run_id,
            train_roc_auc=train_auc,
            validation_roc_auc=validation_auc,
        ),
    ]
    payload = {
        "validation_proba": validation_proba,
        "frozen_test_proba": frozen_test_proba,
        "raw_validation_proba": raw_validation_proba,
        "raw_frozen_test_proba": raw_frozen_test_proba,
        "threshold": threshold,
        "train_auc": train_auc,
        "validation_auc": validation_auc,
        "calibrator": calibrator,
    }
    return rows, payload, calibration_rows


def _append_audit_columns(predictions: pd.DataFrame, X_source: pd.DataFrame) -> pd.DataFrame:
    out = predictions.copy()
    audit_cols = [
        "CODE_GENDER",
        "age_bin",
        "income_bin",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_INCOME_TYPE",
        "NAME_HOUSING_TYPE",
        "REGION_RATING_CLIENT",
        "external_sources_missing_count",
        "bureau_has_history",
        "prev_has_history",
        "inst_has_history",
        "pos_has_history",
        "cc_has_history",
    ]
    available = [col for col in audit_cols if col in X_source.columns]
    return out.join(X_source[available].reset_index(drop=True))


def _write_progress_metrics(
    all_rows: list[dict],
    args: argparse.Namespace,
    run_started_at: str,
    run_slug: str,
    run_dir: Path,
    is_sample_run: bool,
) -> None:
    if not all_rows:
        return
    progress = pd.DataFrame(all_rows).reindex(columns=METRIC_COLUMNS + ["reason"])
    progress["run_started_at"] = run_started_at
    progress["seed"] = args.seed
    progress["sample_rows"] = args.sample_rows
    progress["is_sample"] = is_sample_run
    progress["quick"] = args.quick
    progress["force_rebuild"] = args.force_rebuild
    progress["tune"] = args.tune
    progress["tuner"] = args.tuner if args.tune else ""
    progress["n_trials"] = args.n_trials if args.tune else 0
    progress["cv_folds"] = args.cv_folds if (args.tune or args.include_oof_stacker or args.target_encoding) else 0
    progress["calibration"] = args.calibration
    progress["ext_source_imputation"] = args.ext_source_imputation
    progress["fairness_mitigation"] = args.fairness_mitigation
    progress["autogluon_time_limit"] = args.autogluon_time_limit if "autogluon" in args.models else 0
    progress["autogluon_profile"] = args.autogluon_profile if "autogluon" in args.models else ""
    progress["autogluon_fold_strategy"] = args.autogluon_fold_strategy if "autogluon" in args.models else ""
    progress["feature_selection"] = args.feature_selection
    progress["max_missing_feature_rate"] = args.max_missing_feature_rate if args.feature_selection else np.nan
    progress["corr_threshold"] = args.corr_threshold if args.feature_selection else np.nan
    progress["max_selected_features"] = args.max_selected_features if args.feature_selection else np.nan
    progress["target_encoding"] = args.target_encoding
    progress["target_encoding_smoothing"] = args.target_encoding_smoothing if args.target_encoding else np.nan
    progress["include_oof_stacker"] = args.include_oof_stacker
    progress["run_slug"] = run_slug
    progress["run_artifact_dir"] = str(run_dir)
    progress.to_csv(run_dir / "partial_metrics.csv", index=False)
    if not is_sample_run:
        progress.to_csv(args.results_dir / "partial_metrics_current.csv", index=False)
    log(f"train: wrote partial metrics rows={len(progress):,} to {run_dir / 'partial_metrics.csv'}")


def _fit_model(model, X: pd.DataFrame, y: pd.Series, sample_weight: pd.Series | None = None):
    if sample_weight is None:
        return model.fit(X, y)
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        try:
            return model.fit(X, y, model__sample_weight=sample_weight)
        except TypeError:
            log(f"train: pipeline model {type(model.named_steps['model']).__name__} does not accept sample_weight; fitting without fairness reweighting")
            return model.fit(X, y)
    try:
        return model.fit(X, y, sample_weight=sample_weight)
    except TypeError:
        log(f"train: model {type(model).__name__} does not accept sample_weight; fitting without fairness reweighting")
        return model.fit(X, y)


def main() -> None:
    args = parse_args()
    started = time.time()
    run_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_global_seed(args.seed)
    is_sample_run = args.sample_rows is not None
    run_dir = args.results_dir / "runs" / f"{run_slug}_{args.feature_set}_seed{args.seed}_{'sample' if is_sample_run else 'full'}"
    run_plots_dir = run_dir / "plots"
    ensure_directories(args.results_dir, args.results_dir / "plots", args.results_dir / "cache", run_dir, run_plots_dir)
    terminal_log_path = run_dir / "terminal_log.md"
    close_terminal_log = _start_terminal_log(terminal_log_path)
    log(f"train: run_artifact_dir={run_dir}")
    log(f"train: terminal_log={terminal_log_path}")
    log(f"train: command={shlex.join(sys.argv)}")
    log(
        "train: start "
        f"feature_set={args.feature_set} models={' '.join(args.models)} "
        f"quick={args.quick} tune={args.tune} seed={args.seed}"
    )
    if args.quick and args.sample_rows is None:
        log("train: --quick is using full data; pass --sample-rows for a smoke/sample run")
    if args.quick and "autogluon" in args.models and args.autogluon_time_limit == 3600:
        args.autogluon_time_limit = 120
    if "autogluon" in args.models:
        log(f"train: AutoGluon profile={args.autogluon_profile} time_limit={args.autogluon_time_limit}s fold_strategy={args.autogluon_fold_strategy}")
        if args.autogluon_profile == "trees":
            log(
                "train: AutoGluon neural-net families are disabled for this run; "
                "use torch_mlp or --autogluon-profile full for separate neural-net experiments"
            )

    missing = _check_required_files(args.data_dir, args.feature_set)
    if missing:
        print("Missing Home Credit files:")
        for path in missing:
            print(f"- {path}")
        print("Wrote DATA_SETUP.md")
        return

    log(f"train: reading {args.data_dir / REQUIRED_FILES['application_train']}")
    raw = pd.read_csv(args.data_dir / REQUIRED_FILES["application_train"])
    if TARGET_COLUMN not in raw:
        raise ValueError(f"{args.data_dir / REQUIRED_FILES['application_train']} must include {TARGET_COLUMN}.")
    raw = sample_training_rows(raw, args.sample_rows, args.seed)
    y = raw[TARGET_COLUMN].astype(int).rename("y")
    application = raw.drop(columns=[TARGET_COLUMN])
    log(f"train: rows={len(raw):,} target_rate={float(y.mean()):.5f}")

    matrix = build_feature_matrix(
        application,
        args.data_dir,
        feature_set=args.feature_set,
        cache=args.cache,
        chunksize=args.chunksize,
        force_rebuild=args.force_rebuild,
    )
    save_matrix_summaries(matrix, args.feature_set, args.results_dir)
    log(f"train: saved feature matrix summaries to {args.results_dir}")

    splits = train_validation_frozen_test_split(matrix, y, seed=args.seed)
    save_split_indices(splits, args.results_dir / f"split_indices_seed{args.seed}.csv")
    log(
        "train: split sizes "
        f"train={len(splits['y_train']):,} validation={len(splits['y_validation']):,} "
        f"frozen_test={len(splits['y_frozen_test']):,}"
    )

    all_rows: list[dict] = []
    calibration_rows: list[dict] = []
    fitted_models: dict[str, object] = {}
    prediction_payloads: dict[str, dict] = {}
    tuning_frames: list[pd.DataFrame] = []
    feature_selection_paths: dict[str, str] = {}
    selected_columns_by_mode: dict[str, list[str]] = {}
    encoding_report_paths: dict[str, str] = {}
    ext_source_imputation_paths: dict[str, str] = {}
    schema_frames_by_mode: dict[str, pd.DataFrame] = {}
    frozen_model_frames_by_mode: dict[str, pd.DataFrame] = {}

    for fairness_mode in _fairness_modes(args.fairness_mode):
        log(f"train: preparing model frames fairness_mode={fairness_mode}")
        X_train = prepare_model_frame(splits["X_train"], fairness_mode=fairness_mode)
        X_validation = prepare_model_frame(splits["X_validation"], fairness_mode=fairness_mode)
        X_frozen_test = prepare_model_frame(splits["X_frozen_test"], fairness_mode=fairness_mode)
        fairness_sample_weight = None
        if args.fairness_mitigation == "reweight":
            fairness_sample_weight = sample_reweighting_weights(X_train)
            log(
                "train: fairness reweighting enabled "
                f"min={float(fairness_sample_weight.min()):.3f} "
                f"max={float(fairness_sample_weight.max()):.3f}"
            )
        if args.ext_source_imputation:
            X_train, X_validation, X_frozen_test, imputation_report = add_ext_source_1_imputation(
                X_train,
                X_validation,
                X_frozen_test,
                seed=args.seed,
            )
            imputation_path = run_dir / f"ext_source_imputation_{fairness_mode}.csv"
            imputation_report.to_csv(imputation_path, index=False)
            ext_source_imputation_paths[fairness_mode] = str(imputation_path)
            log(f"train: EXT_SOURCE_1 imputation fairness_mode={fairness_mode} status={imputation_report.loc[0, 'status']}")
        if args.target_encoding:
            X_train, X_validation, X_frozen_test, encoding_report = add_oof_target_encoding(
                X_train,
                splits["y_train"],
                X_validation,
                X_frozen_test,
                n_splits=args.cv_folds,
                smoothing=args.target_encoding_smoothing,
                seed=args.seed,
            )
            encoding_path = run_dir / f"target_encoding_{fairness_mode}.csv"
            encoding_report.to_csv(encoding_path, index=False)
            encoding_report_paths[fairness_mode] = str(encoding_path)
            log(f"train: target encoding fairness_mode={fairness_mode} encoded_columns={len(encoding_report):,}")
        if args.feature_selection:
            selection = select_feature_columns(
                X_train,
                splits["y_train"],
                max_missing_rate=args.max_missing_feature_rate,
                corr_threshold=args.corr_threshold,
                max_features=args.max_selected_features,
            )
            X_train = X_train[selection.selected_columns]
            X_validation = X_validation[selection.selected_columns]
            X_frozen_test = X_frozen_test[selection.selected_columns]
            report_path = run_dir / f"feature_selection_{fairness_mode}.csv"
            selected_path = run_dir / f"selected_features_{fairness_mode}.csv"
            selection.report.to_csv(report_path, index=False)
            pd.DataFrame({"feature": selection.selected_columns}).to_csv(selected_path, index=False)
            feature_selection_paths[fairness_mode] = str(report_path)
            log(
                "train: feature selection "
                f"fairness_mode={fairness_mode} kept={len(selection.selected_columns):,} "
                f"dropped={len(selection.report):,}"
            )
        if args.null_importance_selection:
            null_sel = select_features_null_importance(
                X_train, splits["y_train"], n_iterations=args.null_importance_iterations, seed=args.seed
            )
            if not null_sel.report.empty and "status" not in null_sel.report.columns:
                X_train = X_train[null_sel.selected_columns]
                X_validation = X_validation[null_sel.selected_columns]
                X_frozen_test = X_frozen_test[null_sel.selected_columns]
                null_path = run_dir / f"null_importance_selection_{fairness_mode}.csv"
                null_sel.report.to_csv(null_path, index=False)
                log(
                    "train: null-importance selection "
                    f"fairness_mode={fairness_mode} kept={len(null_sel.selected_columns):,} "
                    f"dropped={len(null_sel.report):,}"
                )
        selected_columns_by_mode[fairness_mode] = list(X_train.columns)
        schema_frames_by_mode[fairness_mode] = X_train.iloc[:0].copy()
        frozen_model_frames_by_mode[fairness_mode] = X_frozen_test.copy()
        log(f"train: model feature columns={X_train.shape[1]:,}")

        for model_name in args.models:
            model_key = f"{model_name}__{fairness_mode}"
            model_started = time.time()
            log(f"train: fitting {model_key} [{args.feature_set}]")
            tuned_params = None
            try:
                if model_name == "autogluon":
                    model, report = run_autogluon_benchmark(
                        X_train,
                        splits["y_train"],
                        X_validation,
                        splits["y_validation"],
                        run_dir,
                        time_limit=args.autogluon_time_limit,
                        model_profile=args.autogluon_profile,
                        fold_fitting_strategy=args.autogluon_fold_strategy,
                    )
                else:
                    if args.tune and model_name in {"lightgbm", "catboost", "xgboost"}:
                        log(f"train: tuning {model_name} tuner={args.tuner} n_trials={args.n_trials} cv_folds={args.cv_folds}")
                        tune_fn = tune_model_optuna if args.tuner == "optuna" else tune_model_random_search
                        tuning = tune_fn(
                            model_name,
                            X_train,
                            splits["y_train"],
                            n_trials=args.n_trials,
                            cv_folds=args.cv_folds,
                            selection_metric=args.selection_metric,
                            seed=args.seed,
                        )
                        tuning["fairness_mode"] = fairness_mode
                        tuning_frames.append(tuning)
                        pd.concat(tuning_frames, ignore_index=True).to_csv(run_dir / "tuning_results_partial.csv", index=False)
                        tuned_params = ast.literal_eval(str(tuning.iloc[0]["params"]))
                        log(f"train: best tuned params for {model_key}: {tuned_params}")
                        model = build_tuned_model(model_name, X_train, splits["y_train"], tuned_params, seed=args.seed)
                    else:
                        model = build_model(model_name, X_train, splits["y_train"], quick=args.quick, seed=args.seed)
                    if model_name == "autogluon":
                        model.fit(X_train, splits["y_train"])
                    else:
                        _fit_model(model, X_train, splits["y_train"], fairness_sample_weight)
            except Exception as exc:
                log(f"train: skipping {model_key}: {type(exc).__name__}: {exc}")
                all_rows.append({"model": model_key, "feature_set": args.feature_set, "split": "not_run", "reason": f"{type(exc).__name__}: {exc}"})
                _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
                continue

            rows, payload, model_calibration_rows = _score_model(
                model_key,
                args.feature_set,
                args.selection_metric,
                args.threshold_policy,
                model,
                X_train,
                splits["y_train"],
                X_validation,
                splits["y_validation"],
                X_frozen_test,
                splits["y_frozen_test"],
                calibration_method=args.calibration,
            )
            all_rows.extend(rows)
            calibration_rows.extend(model_calibration_rows)
            fitted_models[model_key] = model
            prediction_payloads[model_key] = {**payload, "fairness_mode": fairness_mode, "tuned_params": tuned_params, "feature_count": int(X_train.shape[1])}
            _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
            log(
                f"train: finished {model_key} "
                f"validation_roc_auc={payload['validation_auc']:.4f} "
                f"frozen_test_roc_auc={rows[1]['roc_auc']:.4f} "
                f"frozen_test_ap={rows[1]['average_precision']:.4f} "
                f"elapsed_seconds={time.time() - model_started:.1f}"
            )

        if args.include_ensemble:
            ensemble_candidates = {
                name: model
                for name, model in fitted_models.items()
                if name.endswith(f"__{fairness_mode}") and not name.startswith("dummy") and not name.startswith("autogluon")
            }
            if len(ensemble_candidates) >= 2:
                model_key = f"validation_weighted_probability_ensemble__{fairness_mode}"
                model_started = time.time()
                log(f"train: fitting {model_key} [{args.feature_set}]")
                ensemble = ValidationWeightedProbabilityEnsemble(ensemble_candidates).fit(
                    X_validation,
                    splits["y_validation"],
                    metric=args.selection_metric if args.selection_metric != "f1" else "roc_auc",
                    seed=args.seed,
                )
                rows, payload, model_calibration_rows = _score_model(
                    model_key,
                    args.feature_set,
                    args.selection_metric,
                    args.threshold_policy,
                    ensemble,
                    X_train,
                    splits["y_train"],
                    X_validation,
                    splits["y_validation"],
                    X_frozen_test,
                    splits["y_frozen_test"],
                    calibration_method=args.calibration,
                )
                all_rows.extend(rows)
                calibration_rows.extend(model_calibration_rows)
                fitted_models[model_key] = ensemble
                prediction_payloads[model_key] = {**payload, "fairness_mode": fairness_mode, "tuned_params": None, "feature_count": int(X_train.shape[1])}
                _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
                log(
                    f"train: finished {model_key} "
                    f"validation_roc_auc={payload['validation_auc']:.4f} "
                    f"frozen_test_roc_auc={rows[1]['roc_auc']:.4f} "
                    f"elapsed_seconds={time.time() - model_started:.1f}"
                )
                model_key = f"rank_average_probability_ensemble__{fairness_mode}"
                model_started = time.time()
                log(f"train: fitting {model_key} [{args.feature_set}]")
                rank_ensemble = RankAverageProbabilityEnsemble(ensemble_candidates).fit(
                    X_validation,
                    splits["y_validation"],
                    metric=args.selection_metric if args.selection_metric != "f1" else "roc_auc",
                    seed=args.seed,
                )
                rows, payload, model_calibration_rows = _score_model(
                    model_key,
                    args.feature_set,
                    args.selection_metric,
                    args.threshold_policy,
                    rank_ensemble,
                    X_train,
                    splits["y_train"],
                    X_validation,
                    splits["y_validation"],
                    X_frozen_test,
                    splits["y_frozen_test"],
                    calibration_method=args.calibration,
                )
                all_rows.extend(rows)
                calibration_rows.extend(model_calibration_rows)
                fitted_models[model_key] = rank_ensemble
                prediction_payloads[model_key] = {**payload, "fairness_mode": fairness_mode, "tuned_params": None, "feature_count": int(X_train.shape[1])}
                _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
                log(
                    f"train: finished {model_key} "
                    f"validation_roc_auc={payload['validation_auc']:.4f} "
                    f"frozen_test_roc_auc={rows[1]['roc_auc']:.4f} "
                    f"elapsed_seconds={time.time() - model_started:.1f}"
                )

        if args.include_oof_stacker:
            stack_names = [name for name in args.models if name in {"lightgbm", "xgboost", "catboost"}]
            if len(stack_names) >= 2:
                model_key = f"oof_logistic_stacker__{fairness_mode}"
                model_started = time.time()
                log(f"train: fitting {model_key} base_models={' '.join(stack_names)} cv_folds={args.cv_folds}")
                stacker = OOFLogisticStackingClassifier(stack_names, quick=args.quick, seed=args.seed, n_splits=args.cv_folds)
                stacker.fit(X_train, splits["y_train"])
                rows, payload, model_calibration_rows = _score_model(
                    model_key,
                    args.feature_set,
                    args.selection_metric,
                    args.threshold_policy,
                    stacker,
                    X_train,
                    splits["y_train"],
                    X_validation,
                    splits["y_validation"],
                    X_frozen_test,
                    splits["y_frozen_test"],
                    calibration_method=args.calibration,
                )
                all_rows.extend(rows)
                calibration_rows.extend(model_calibration_rows)
                fitted_models[model_key] = stacker
                prediction_payloads[model_key] = {**payload, "fairness_mode": fairness_mode, "tuned_params": None, "feature_count": int(X_train.shape[1])}
                _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
                log(
                    f"train: finished {model_key} "
                    f"validation_roc_auc={payload['validation_auc']:.4f} "
                    f"frozen_test_roc_auc={rows[1]['roc_auc']:.4f} "
                    f"elapsed_seconds={time.time() - model_started:.1f}"
                )

        if args.include_oof_lightgbm_stacker:
            stack_names = [name for name in args.models if name in {"lightgbm", "xgboost", "catboost"}]
            if len(stack_names) >= 2:
                model_key = f"oof_lightgbm_stacker__{fairness_mode}"
                model_started = time.time()
                log(f"train: fitting {model_key} base_models={' '.join(stack_names)} cv_folds={args.cv_folds}")
                stacker = OOFLightGBMStackingClassifier(stack_names, quick=args.quick, seed=args.seed, n_splits=args.cv_folds)
                stacker.fit(X_train, splits["y_train"])
                rows, payload, model_calibration_rows = _score_model(
                    model_key,
                    args.feature_set,
                    args.selection_metric,
                    args.threshold_policy,
                    stacker,
                    X_train,
                    splits["y_train"],
                    X_validation,
                    splits["y_validation"],
                    X_frozen_test,
                    splits["y_frozen_test"],
                    calibration_method=args.calibration,
                )
                all_rows.extend(rows)
                calibration_rows.extend(model_calibration_rows)
                fitted_models[model_key] = stacker
                prediction_payloads[model_key] = {**payload, "fairness_mode": fairness_mode, "tuned_params": None, "feature_count": int(X_train.shape[1])}
                _write_progress_metrics(all_rows, args, run_started_at, run_slug, run_dir, is_sample_run)
                log(
                    f"train: finished {model_key} "
                    f"validation_roc_auc={payload['validation_auc']:.4f} "
                    f"frozen_test_roc_auc={rows[1]['roc_auc']:.4f} "
                    f"elapsed_seconds={time.time() - model_started:.1f}"
                )

    if args.include_seed_ensemble:
        seed_rows = _build_seed_ensemble(
            args, run_dir, all_rows, prediction_payloads, splits, calibration_rows, fitted_models
        )
        if seed_rows:
            all_rows.extend(seed_rows)

    log("train: writing metrics and selecting best validation model")
    metrics = pd.DataFrame(all_rows).reindex(columns=METRIC_COLUMNS + ["reason"])
    metrics["run_started_at"] = run_started_at
    metrics["seed"] = args.seed
    metrics["sample_rows"] = args.sample_rows
    metrics["is_sample"] = args.sample_rows is not None
    metrics["quick"] = args.quick
    metrics["force_rebuild"] = args.force_rebuild
    metrics["tune"] = args.tune
    metrics["tuner"] = args.tuner if args.tune else ""
    metrics["n_trials"] = args.n_trials if args.tune else 0
    metrics["cv_folds"] = args.cv_folds if (args.tune or args.include_oof_stacker or args.include_oof_lightgbm_stacker or args.target_encoding) else 0
    metrics["calibration"] = args.calibration
    metrics["ext_source_imputation"] = args.ext_source_imputation
    metrics["fairness_mitigation"] = args.fairness_mitigation
    metrics["autogluon_time_limit"] = args.autogluon_time_limit if "autogluon" in args.models else 0
    metrics["autogluon_profile"] = args.autogluon_profile if "autogluon" in args.models else ""
    metrics["autogluon_fold_strategy"] = args.autogluon_fold_strategy if "autogluon" in args.models else ""
    metrics["feature_selection"] = args.feature_selection
    metrics["max_missing_feature_rate"] = args.max_missing_feature_rate if args.feature_selection else np.nan
    metrics["corr_threshold"] = args.corr_threshold if args.feature_selection else np.nan
    metrics["max_selected_features"] = args.max_selected_features if args.feature_selection else np.nan
    metrics["target_encoding"] = args.target_encoding
    metrics["target_encoding_smoothing"] = args.target_encoding_smoothing if args.target_encoding else np.nan
    metrics["include_oof_stacker"] = args.include_oof_stacker
    metrics["include_oof_lightgbm_stacker"] = args.include_oof_lightgbm_stacker
    metrics["include_seed_ensemble"] = args.include_seed_ensemble
    metrics["null_importance_selection"] = args.null_importance_selection
    metrics["null_importance_iterations"] = args.null_importance_iterations if args.null_importance_selection else np.nan
    metrics["run_slug"] = run_slug
    metrics["run_artifact_dir"] = str(run_dir)
    if calibration_rows:
        calibration_metrics = pd.DataFrame(calibration_rows)
        calibration_metrics["run_started_at"] = run_started_at
        calibration_metrics["seed"] = args.seed
        calibration_metrics["feature_set"] = args.feature_set
        calibration_metrics["sample_rows"] = args.sample_rows
        calibration_metrics["is_sample"] = args.sample_rows is not None
        calibration_metrics.to_csv(run_dir / "calibration_metrics.csv", index=False)
        if not is_sample_run:
            calibration_metrics.to_csv(args.results_dir / "calibration_metrics.csv", index=False)
        _append_history(calibration_metrics, args.results_dir / "calibration_metrics_history.csv")
        log("train: saved calibration_metrics.csv")

    selection_pool = metrics[(metrics["split"] == "validation") & (metrics["threshold_policy"] == args.threshold_policy)].copy()
    selected_validation = select_best_validation_model(selection_pool, selection_metric=args.selection_metric)
    selected_test = metrics[
        (metrics["run_id"] == selected_validation["run_id"])
        & (metrics["split"] == "frozen_test")
        & (metrics["threshold_policy"] == selected_validation["threshold_policy"])
    ].iloc[0]
    best_key = str(selected_validation["model"])
    best_model = fitted_models[best_key]
    best_payload = prediction_payloads[best_key]
    best_fairness_mode = best_payload["fairness_mode"]
    log(f"train: selected {best_key} by validation {args.selection_metric}")

    model_path = run_dir / "best_model.joblib"
    metadata_path = run_dir / "final_model_metadata.json"
    predictions_path = run_dir / "final_test_predictions.csv"
    schema_path = run_dir / "model_input_schema.json"
    preprocessor_path = run_dir / "preprocessor.joblib"
    calibrator_path = run_dir / "calibrator.joblib"
    joblib.dump(best_model, model_path)
    schema_frame = schema_frames_by_mode.get(best_fairness_mode)
    if schema_frame is not None:
        save_model_input_schema(schema_frame, schema_path)
    if hasattr(best_model, "named_steps") and "preprocess" in best_model.named_steps:
        joblib.dump(best_model.named_steps["preprocess"], preprocessor_path)
    if args.calibration != "none" and best_payload.get("calibrator") is not None:
        joblib.dump(best_payload["calibrator"], calibrator_path)
    write_json(
        metadata_path,
        {
            "model": best_key,
            "feature_set": args.feature_set,
            "fairness_mode": best_fairness_mode,
            "selection_metric": args.selection_metric,
            "threshold_policy": args.threshold_policy,
            "threshold": float(best_payload["threshold"]),
            "seed": args.seed,
            "sample_rows": args.sample_rows,
            "is_sample": is_sample_run,
            "run_started_at": run_started_at,
            "run_slug": run_slug,
            "run_artifact_dir": str(run_dir),
            "terminal_log_path": str(terminal_log_path),
            "model_path": str(model_path),
            "predictions_path": str(predictions_path),
            "model_input_schema_path": str(schema_path) if schema_path.exists() else None,
            "preprocessor_path": str(preprocessor_path) if preprocessor_path.exists() else None,
            "calibration": args.calibration,
            "calibrator_path": str(calibrator_path) if calibrator_path.exists() else None,
            "fairness_mitigation": args.fairness_mitigation,
            "feature_selection": args.feature_selection,
            "feature_selection_report_path": feature_selection_paths.get(best_fairness_mode),
            "ext_source_imputation": args.ext_source_imputation,
            "ext_source_imputation_report_path": ext_source_imputation_paths.get(best_fairness_mode),
            "target_encoding": args.target_encoding,
            "target_encoding_report_path": encoding_report_paths.get(best_fairness_mode),
            "feature_count": int(best_payload.get("feature_count", 0)),
            "max_selected_features": args.max_selected_features,
            "tuned_params": best_payload.get("tuned_params"),
        },
    )
    log("train: saved best model and metadata")

    X_test_source = splits["X_frozen_test"].reset_index(drop=True)
    predictions = pd.DataFrame(
        {
            ID_COLUMN: X_test_source[ID_COLUMN].to_numpy(),
            "actual": splits["y_frozen_test"].to_numpy(),
            "predicted_probability": best_payload["frozen_test_proba"],
            "threshold": float(best_payload["threshold"]),
        }
    )
    predictions["predicted"] = (predictions["predicted_probability"] >= predictions["threshold"]).astype(int)
    predictions["model"] = best_key
    predictions["run_id"] = selected_validation["run_id"]
    predictions["run_started_at"] = run_started_at
    predictions["seed"] = args.seed
    predictions["is_sample"] = is_sample_run
    predictions = _append_audit_columns(predictions, X_test_source)
    predictions.to_csv(predictions_path, index=False)
    predictions.to_csv(args.results_dir / f"final_test_predictions_{args.feature_set}_seed{args.seed}_{run_slug}.csv", index=False)
    log("train: saved frozen-test predictions")

    y_test = splits["y_frozen_test"]
    proba_test = best_payload["frozen_test_proba"]
    threshold = float(best_payload["threshold"])
    pd.DataFrame(
        [
            {"metric": "runtime_seconds", "value": round(time.time() - started, 3)},
            {"metric": "rows", "value": int(len(matrix))},
            {"metric": "matrix_columns", "value": int(matrix.shape[1])},
            {"metric": "model_feature_count", "value": int(best_payload.get("feature_count", 0))},
            {"metric": "selected_model", "value": best_key},
            {"metric": "feature_set", "value": args.feature_set},
            {"metric": "seed", "value": int(args.seed)},
            {"metric": "is_sample", "value": bool(is_sample_run)},
            {"metric": "tuner", "value": args.tuner if args.tune else ""},
            {"metric": "calibration", "value": args.calibration},
            {"metric": "ext_source_imputation", "value": bool(args.ext_source_imputation)},
            {"metric": "fairness_mitigation", "value": args.fairness_mitigation},
            {"metric": "shap_sample_size", "value": int(args.shap_sample_size)},
            {"metric": "terminal_log_path", "value": str(terminal_log_path)},
        ]
    ).to_csv(run_dir / "run_manifest.csv", index=False)

    pd.DataFrame(matrix_summaries(matrix, args.feature_set)[2]).to_csv(run_dir / "feature_group_summary.csv", index=False)
    from .evaluate import decile_lift_table

    decile_lift_table(y_test, proba_test).to_csv(run_dir / "lift_table.csv", index=False)
    bootstrap_metric_intervals(y_test, proba_test, n_bootstrap=args.bootstrap_samples, seed=args.seed).to_csv(run_dir / "bootstrap_confidence_intervals.csv", index=False)
    cost_threshold_table(y_test, proba_test).to_csv(run_dir / "cost_threshold_report.csv", index=False)
    log("train: writing evaluation plots")
    plot_roc_curve(y_test, proba_test, run_plots_dir / "roc_curve.png", label=best_key)
    plot_pr_curve(y_test, proba_test, run_plots_dir / "pr_curve.png", label=best_key)
    plot_calibration_curve(y_test, proba_test, run_plots_dir / "calibration_curve.png")
    plot_confusion_matrix(y_test, proba_test, threshold, run_plots_dir / "confusion_matrix.png")
    plot_lift_chart(y_test, proba_test, run_plots_dir / "lift_chart.png")

    best_X_test_model = frozen_model_frames_by_mode.get(best_fairness_mode)
    if best_X_test_model is None:
        best_X_test_model = prepare_model_frame(splits["X_frozen_test"], fairness_mode=best_fairness_mode)
        best_X_test_model = best_X_test_model[selected_columns_by_mode.get(best_fairness_mode, list(best_X_test_model.columns))]
    built_in_importance = model_feature_importance_table(best_model, best_X_test_model)
    if built_in_importance.empty and hasattr(best_model, "feature_importance"):
        try:
            importance_sample_size = min(max(args.autogluon_importance_sample_size, 0), len(best_X_test_model))
            if importance_sample_size == 0:
                raise ValueError("AutoGluon feature importance skipped because sample size is 0.")
            log(f"train: running AutoGluon feature importance sample_rows={importance_sample_size:,}")
            importance_data = best_X_test_model.sample(importance_sample_size, random_state=args.seed).copy()
            importance_data["target"] = y_test.loc[importance_data.index].to_numpy()
            autogluon_importance = best_model.feature_importance(importance_data, silent=True)
            built_in_importance = (
                autogluon_importance.reset_index()
                .rename(columns={"index": "feature", "importance": "importance"})
                .sort_values("importance", ascending=False)
            )
        except Exception as exc:
            log(f"train: AutoGluon feature importance unavailable: {type(exc).__name__}: {exc}")
    built_in_importance.to_csv(run_dir / "feature_importance.csv", index=False)
    log(f"train: writing SHAP summary sample_rows={args.shap_sample_size:,}")
    shap_summary = save_shap_summary(
        best_model,
        best_X_test_model,
        run_dir / "shap_summary.csv",
        run_plots_dir / "shap_summary.png",
        sample_size=args.shap_sample_size,
        seed=args.seed,
    )
    if not shap_summary.empty and str(shap_summary.iloc[0].get("status", "")) == "skipped":
        log(f"train: SHAP summary skipped: {shap_summary.iloc[0].get('reason')}")
        fallback_candidates = (
            metrics[
                metrics["split"].eq("validation")
                & ~metrics["model"].astype(str).str.startswith("autogluon")
                & metrics["model"].isin(fitted_models)
            ]
            .sort_values(args.selection_metric, ascending=False)
            .copy()
        )
        for _, candidate in fallback_candidates.iterrows():
            fallback_key = str(candidate["model"])
            fallback_payload = prediction_payloads.get(fallback_key, {})
            fallback_mode = str(fallback_payload.get("fairness_mode", best_fairness_mode))
            fallback_X = frozen_model_frames_by_mode.get(fallback_mode)
            if fallback_X is None:
                continue
            log(f"train: retrying SHAP summary with fallback model={fallback_key}")
            shap_summary = save_shap_summary(
                fitted_models[fallback_key],
                fallback_X,
                run_dir / "shap_summary.csv",
                run_plots_dir / "shap_summary.png",
                sample_size=args.shap_sample_size,
                seed=args.seed,
            )
            shap_summary["explained_model"] = fallback_key
            shap_summary["selected_model"] = best_key
            shap_summary.to_csv(run_dir / "shap_summary.csv", index=False)
            if shap_summary.empty or str(shap_summary.iloc[0].get("status", "")) != "skipped":
                break
    if args.permutation_repeats > 0:
        log(f"train: running permutation importance repeats={args.permutation_repeats}")
        save_permutation_importance(best_model, best_X_test_model, y_test, run_dir / "permutation_importance.csv", scoring=args.selection_metric)
    local_error_examples(y_test.to_numpy(), proba_test, threshold, ids=X_test_source[ID_COLUMN].to_numpy()).to_csv(
        run_dir / "local_explanations.csv",
        index=False,
    )

    log("train: writing fairness audit and markdown reports")
    _, fairness_gaps = audit_predictions(predictions, results_dir=run_dir)
    validation_predictions = pd.DataFrame(
        {
            ID_COLUMN: splits["X_validation"].reset_index(drop=True)[ID_COLUMN].to_numpy(),
            "actual": splits["y_validation"].to_numpy(),
            "predicted_probability": best_payload["validation_proba"],
            "threshold": threshold,
        }
    )
    validation_predictions["predicted"] = (validation_predictions["predicted_probability"] >= threshold).astype(int)
    validation_predictions = _append_audit_columns(validation_predictions, splits["X_validation"].reset_index(drop=True))
    fairness_thresholds, fairness_mitigation = fairness_threshold_mitigation_report(validation_predictions, predictions, base_threshold=threshold)
    fairness_thresholds.to_csv(run_dir / "fairness_thresholds.csv", index=False)
    fairness_mitigation.to_csv(run_dir / "fairness_mitigation_report.csv", index=False)
    feature_groups = pd.read_csv(run_dir / "feature_group_summary.csv")
    write_final_model_selection(metrics, selected_validation, selected_test, run_dir)
    write_handoff(metrics, feature_groups, fairness_gaps, selected_validation, selected_test, run_dir)
    write_go_no_go(metrics, run_dir)

    selected_mask = metrics["run_id"].eq(selected_validation["run_id"])
    metrics["selected_in_run"] = selected_mask
    metrics.loc[selected_mask, "model_path"] = str(model_path)
    metrics.loc[selected_mask, "metadata_path"] = str(metadata_path)
    metrics.loc[selected_mask, "predictions_path"] = str(predictions_path)
    if not is_sample_run:
        _mirror_final_artifacts(run_dir, args.results_dir)
    metrics.to_csv(args.results_dir / "metrics.csv", index=False)
    metrics.to_csv(args.results_dir / "model_comparison.csv", index=False)
    _append_history(metrics, args.results_dir / "metrics_history.csv")
    _append_history(metrics, args.results_dir / "model_comparison_history.csv")

    if tuning_frames:
        tuning = pd.concat(tuning_frames, ignore_index=True)
        tuning["run_started_at"] = run_started_at
        tuning["seed"] = args.seed
        tuning["feature_set"] = args.feature_set
        tuning["sample_rows"] = args.sample_rows
        tuning["is_sample"] = args.sample_rows is not None
        tuning.to_csv(run_dir / "tuning_results.csv", index=False)
        if not is_sample_run:
            tuning.to_csv(args.results_dir / "tuning_results.csv", index=False)
        _append_history(tuning, args.results_dir / "tuning_results_history.csv")
        log("train: saved tuning_results.csv")

    validation_auc = float(selected_validation["roc_auc"])
    frozen_auc = float(selected_test["roc_auc"])
    print(f"Home Credit best model: {best_key}")
    print(f"Validation ROC-AUC: {validation_auc:.4f}")
    print(f"Frozen-test ROC-AUC: {frozen_auc:.4f}")
    print(f"Frozen-test AP: {float(selected_test['average_precision']):.4f}")
    print(f"Top 20% capture: {float(selected_test['top_20pct_capture_rate']):.4f}")
    print(f"Validation exceeds informal {VALIDATION_SWITCH_ROC_AUC:.2f} target? {'yes' if validation_auc > VALIDATION_SWITCH_ROC_AUC else 'no'}")
    print(f"Frozen-test exceeds informal {VALIDATION_SWITCH_ROC_AUC:.2f} target? {'yes' if frozen_auc > VALIDATION_SWITCH_ROC_AUC else 'no'}")
    print("Recommendation: " + go_no_go_recommendation(selected_validation, selected_test))
    handoff_path = args.results_dir / "home_credit_gpt_handoff.md" if not is_sample_run else run_dir / "home_credit_gpt_handoff.md"
    print(f"Handoff written to: {handoff_path}")
    close_terminal_log()
    if not is_sample_run:
        shutil.copy2(terminal_log_path, args.results_dir / "terminal_log.md")


def _build_seed_ensemble(
    args: argparse.Namespace,
    run_dir: Path,
    all_rows: list[dict],
    prediction_payloads: dict[str, dict],
    splits: dict,
    calibration_rows: list[dict],
    fitted_models: dict[str, object],
) -> list[dict]:
    """Average frozen-test predictions across prior seed runs for the same feature set."""
    seed_predictions: dict[int, np.ndarray] = {}
    run_glob = args.results_dir / "runs" / f"*_{args.feature_set}_seed*_full"
    for prior_dir in sorted(run_glob.glob(".")):
        pred_path = prior_dir / "final_test_predictions.csv"
        if not pred_path.exists():
            continue
        try:
            prior_preds = pd.read_csv(pred_path)
            if ID_COLUMN not in prior_preds.columns or "predicted_probability" not in prior_preds.columns:
                continue
            seed_predictions[int(prior_preds["seed"].iloc[0])] = prior_preds.set_index(ID_COLUMN)["predicted_probability"].to_dict()
        except Exception:
            continue
    if not seed_predictions:
        log("train: no prior seed runs found for seed ensemble")
        return []
    # Also include current run's best model frozen-test predictions if available
    best_key = None
    best_val_auc = -1.0
    for key, payload in prediction_payloads.items():
        if payload.get("fairness_mode") == "benchmark" and payload.get("validation_auc", -1) > best_val_auc:
            best_val_auc = payload["validation_auc"]
            best_key = key
    if best_key and best_key in prediction_payloads:
        current_proba = prediction_payloads[best_key]["frozen_test_proba"]
        current_ids = splits["X_frozen_test"][ID_COLUMN].to_numpy()
        seed_predictions[args.seed] = {int(cid): float(p) for cid, p in zip(current_ids, current_proba)}

    if len(seed_predictions) < 2:
        log("train: only one seed available; seed ensemble skipped")
        return []

    # Align predictions by SK_ID_CURR
    ids = splits["X_frozen_test"][ID_COLUMN].to_numpy()
    aligned = np.zeros((len(ids), len(seed_predictions)))
    for col_idx, (seed, pred_map) in enumerate(seed_predictions.items()):
        for row_idx, cid in enumerate(ids):
            aligned[row_idx, col_idx] = pred_map.get(int(cid), 0.5)

    seed_ensemble = SeedAverageEnsemble(seed_predictions={}).fit(
        splits["X_validation"],
        splits["y_validation"],
        metric=args.selection_metric if args.selection_metric != "f1" else "roc_auc",
    )
    # Override with simple average weights after fit
    seed_ensemble.seed_weights_ = np.ones(len(seed_predictions)) / len(seed_predictions)
    seed_ensemble.seed_predictions = {i: aligned[:, i] for i in range(len(seed_predictions))}

    proba = seed_ensemble.predict_proba(None)[:, 1]
    threshold = find_best_threshold(splits["y_validation"], prediction_payloads[best_key]["validation_proba"] if best_key else proba, metric=args.threshold_policy.replace("max_", ""))
    run_id = str(uuid.uuid4())
    rows = [
        make_metric_row(
            model="seed_average_ensemble__benchmark",
            feature_set=args.feature_set,
            split="frozen_test",
            selection_metric=args.selection_metric,
            threshold_policy=args.threshold_policy,
            y_true=splits["y_frozen_test"],
            y_proba=proba,
            threshold=threshold,
            run_id=run_id,
        ),
    ]
    fitted_models["seed_average_ensemble__benchmark"] = seed_ensemble
    log(
        f"train: seed_average_ensemble seeds={list(seed_predictions.keys())} "
        f"frozen_test_roc_auc={rows[0]['roc_auc']:.4f}"
    )
    return rows


def _mirror_final_artifacts(run_dir: Path, results_dir: Path) -> None:
    files = [
        "best_model.joblib",
        "preprocessor.joblib",
        "calibrator.joblib",
        "model_input_schema.json",
        "final_model_metadata.json",
        "final_test_predictions.csv",
        "partial_metrics.csv",
        "calibration_metrics.csv",
        "tuning_results_partial.csv",
        "autogluon_leaderboard.csv",
        "autogluon_metrics.csv",
        "ext_source_imputation_benchmark.csv",
        "ext_source_imputation_fair_drop_sensitive.csv",
        "run_manifest.csv",
        "feature_group_summary.csv",
        "lift_table.csv",
        "bootstrap_confidence_intervals.csv",
        "cost_threshold_report.csv",
        "feature_importance.csv",
        "shap_summary.csv",
        "local_explanations.csv",
        "fairness_thresholds.csv",
        "fairness_mitigation_report.csv",
        "fairness_audit.md",
        "fairness_audit_by_group.csv",
        "fairness_audit_gap_summary.csv",
        "final_model_selection.md",
        "home_credit_gpt_handoff.md",
        "home_credit_go_no_go.md",
    ]
    for name in files:
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, results_dir / name)
    source_plots = run_dir / "plots"
    target_plots = results_dir / "plots"
    if source_plots.exists():
        target_plots.mkdir(parents=True, exist_ok=True)
        for source in source_plots.iterdir():
            if source.is_file():
                shutil.copy2(source, target_plots / source.name)


def _append_history(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        existing = pd.read_csv(path)
        if len(existing.index) == 0:
            frame.to_csv(path, index=False)
            return
        if len(frame.index) == 0:
            existing.to_csv(path, index=False)
            return
        columns = list(dict.fromkeys(list(existing.columns) + list(frame.columns)))
        existing_for_concat = existing.dropna(axis=1, how="all")
        frame_for_concat = frame.dropna(axis=1, how="all")
        frame = pd.concat([existing_for_concat, frame_for_concat], ignore_index=True, sort=False)
        frame = frame.reindex(columns=columns)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    main()
