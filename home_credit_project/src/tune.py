from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .evaluate import predict_positive_proba
from .models import CatBoostNativeClassifier, LightGBMNativeClassifier, XGBoostNativeClassifier, class_ratio
from .utils import log


def tune_model_random_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 20,
    cv_folds: int = 3,
    selection_metric: str = "roc_auc",
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows = []
    for trial in range(n_trials):
        trial_seed = int(rng.integers(0, 1_000_000))
        params = sample_params(model_name, rng, y_train)
        scores = []
        ap_scores = []
        log(f"tune: {model_name} trial {trial + 1}/{n_trials} seed={trial_seed} params={params}")
        for fold, (fit_idx, score_idx) in enumerate(cv.split(X_train, y_train), start=1):
            model = build_tuned_model(model_name, X_train.iloc[fit_idx], y_train.iloc[fit_idx], params, seed=trial_seed + fold)
            model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            proba = predict_positive_proba(model, X_train.iloc[score_idx])
            scores.append(roc_auc_score(y_train.iloc[score_idx], proba))
            ap_scores.append(average_precision_score(y_train.iloc[score_idx], proba))
            log(f"tune: {model_name} trial {trial + 1}/{n_trials} fold {fold}/{cv_folds} roc_auc={scores[-1]:.4f} ap={ap_scores[-1]:.4f}")
        rows.append(
            {
                "model": model_name,
                "trial": trial + 1,
                "cv_roc_auc": float(np.mean(scores)),
                "cv_average_precision": float(np.mean(ap_scores)),
                "selection_metric": selection_metric,
                "class_ratio": float(class_ratio(y_train)),
                "sqrt_class_ratio": float(math.sqrt(class_ratio(y_train))),
                "params": repr(params),
            }
        )
    sort_col = "cv_average_precision" if selection_metric == "average_precision" else "cv_roc_auc"
    return pd.DataFrame(rows).sort_values(sort_col, ascending=False)


def tune_model_optuna(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 75,
    cv_folds: int = 5,
    selection_metric: str = "roc_auc",
    seed: int = 42,
) -> pd.DataFrame:
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("Optuna tuner requested. Install with `python3 -m pip install optuna`.") from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    y_series = pd.Series(y_train).astype(int)
    actual_folds = min(cv_folds, int(y_series.value_counts().min()))
    if actual_folds < 2:
        raise ValueError("Optuna tuning requires at least two positive and negative examples.")
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
    trial_rows: list[dict] = []
    direction = "maximize"
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(5, min(20, n_trials // 5)), n_warmup_steps=1)
    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)

    def objective(trial) -> float:
        params = sample_params_optuna(model_name, trial, y_series)
        scores = []
        ap_scores = []
        log(f"tune: {model_name} optuna trial {trial.number + 1}/{n_trials} params={params}")
        for fold, (fit_idx, score_idx) in enumerate(cv.split(X_train, y_series), start=1):
            model = build_tuned_model(model_name, X_train.iloc[fit_idx], y_series.iloc[fit_idx], params, seed=seed + trial.number + fold)
            model.fit(X_train.iloc[fit_idx], y_series.iloc[fit_idx])
            proba = predict_positive_proba(model, X_train.iloc[score_idx])
            fold_auc = roc_auc_score(y_series.iloc[score_idx], proba)
            fold_ap = average_precision_score(y_series.iloc[score_idx], proba)
            scores.append(fold_auc)
            ap_scores.append(fold_ap)
            intermediate = float(np.mean(ap_scores if selection_metric == "average_precision" else scores))
            trial.report(intermediate, step=fold)
            log(f"tune: {model_name} optuna trial {trial.number + 1}/{n_trials} fold {fold}/{actual_folds} roc_auc={fold_auc:.4f} ap={fold_ap:.4f}")
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("cv_roc_auc", float(np.mean(scores)))
        trial.set_user_attr("cv_average_precision", float(np.mean(ap_scores)))
        trial.set_user_attr("params_repr", repr(params))
        return float(np.mean(ap_scores if selection_metric == "average_precision" else scores))

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    for trial in study.trials:
        if trial.state.name not in {"COMPLETE", "PRUNED"}:
            continue
        trial_rows.append(
            {
                "model": model_name,
                "trial": int(trial.number + 1),
                "tuner": "optuna",
                "state": trial.state.name,
                "cv_roc_auc": float(trial.user_attrs.get("cv_roc_auc", np.nan)),
                "cv_average_precision": float(trial.user_attrs.get("cv_average_precision", np.nan)),
                "selection_metric": selection_metric,
                "class_ratio": float(class_ratio(y_series)),
                "sqrt_class_ratio": float(math.sqrt(class_ratio(y_series))),
                "params": trial.user_attrs.get("params_repr", repr(trial.params)),
                "objective_value": float(trial.value) if trial.value is not None else np.nan,
            }
        )
    frame = pd.DataFrame(trial_rows)
    if frame.empty:
        raise RuntimeError("Optuna tuning finished without a completed trial.")
    sort_col = "cv_average_precision" if selection_metric == "average_precision" else "cv_roc_auc"
    complete = frame[frame["state"].eq("COMPLETE")].copy()
    if complete.empty:
        raise RuntimeError("Optuna tuning did not complete any non-pruned trials.")
    return pd.concat(
        [complete.sort_values(sort_col, ascending=False), frame[~frame["state"].eq("COMPLETE")]],
        ignore_index=True,
    )


def sample_params(model_name: str, rng: np.random.Generator, y_train: pd.Series) -> dict:
    ratio = class_ratio(y_train)
    weight_options = [1.0, float(ratio), float(math.sqrt(ratio))]
    name = model_name.lower()
    if name == "lightgbm":
        return {
            "n_estimators": int(rng.integers(500, 3501)),
            "learning_rate": float(rng.uniform(0.006, 0.05)),
            "num_leaves": int(rng.choice([16, 24, 31, 48, 63, 96, 128])),
            "max_depth": int(rng.choice([-1, 3, 4, 5, 6, 7, 8])),
            "min_child_samples": int(rng.integers(50, 601)),
            "subsample": float(rng.uniform(0.60, 1.0)),
            "colsample_bytree": float(rng.uniform(0.50, 1.0)),
            "reg_alpha": float(rng.uniform(0.0, 12.0)),
            "reg_lambda": float(rng.uniform(1.0, 50.0)),
            "scale_pos_weight": float(rng.choice(weight_options)),
        }
    if name == "xgboost":
        return {
            "n_estimators": int(rng.integers(500, 3001)),
            "max_depth": int(rng.choice([3, 4, 5, 6, 7, 8])),
            "learning_rate": float(rng.uniform(0.006, 0.05)),
            "min_child_weight": float(rng.uniform(10.0, 100.0)),
            "gamma": float(rng.uniform(0.0, 8.0)),
            "subsample": float(rng.uniform(0.60, 1.0)),
            "colsample_bytree": float(rng.uniform(0.50, 1.0)),
            "reg_alpha": float(rng.uniform(0.0, 12.0)),
            "reg_lambda": float(rng.uniform(1.0, 50.0)),
            "scale_pos_weight": float(rng.choice(weight_options)),
            "grow_policy": str(rng.choice(["depthwise", "lossguide"])),
        }
    if name == "catboost":
        return {
            "iterations": int(rng.integers(500, 3001)),
            "depth": int(rng.choice([4, 5, 6, 7, 8, 9])),
            "learning_rate": float(rng.uniform(0.006, 0.05)),
            "l2_leaf_reg": float(rng.uniform(2.0, 60.0)),
            "auto_class_weights": str(rng.choice(["Balanced", "SqrtBalanced"])),
        }
    raise ValueError(f"Tuning is only implemented for lightgbm, xgboost, and catboost. Got {model_name!r}.")


def sample_params_optuna(model_name: str, trial, y_train: pd.Series) -> dict:
    ratio = class_ratio(y_train)
    weight_options = [1.0, float(math.sqrt(ratio)), float(ratio)]
    name = model_name.lower()
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 800, 4000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "num_leaves": trial.suggest_categorical("num_leaves", [16, 24, 31, 48, 63, 96, 128]),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 7, 8]),
            "min_child_samples": trial.suggest_int("min_child_samples", 80, 1000),
            "subsample": trial.suggest_float("subsample", 0.50, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.90),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 20.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 10.0, 120.0),
            "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", weight_options),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 700, 3500),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 150.0),
            "gamma": trial.suggest_float("gamma", 0.0, 12.0),
            "subsample": trial.suggest_float("subsample", 0.50, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.90),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.50, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 20.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 20.0, 150.0),
            "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", weight_options),
            "grow_policy": trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"]),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 700, 3500),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 5.0, 80.0),
            "auto_class_weights": trial.suggest_categorical("auto_class_weights", ["Balanced", "SqrtBalanced", None]),
        }
    raise ValueError(f"Tuning is only implemented for lightgbm, xgboost, and catboost. Got {model_name!r}.")


def build_tuned_model(model_name: str, X_train: pd.DataFrame, y_train: pd.Series, params: dict, seed: int):
    name = model_name.lower()
    if name == "lightgbm":
        return LightGBMNativeClassifier(**params, random_state=seed)
    if name == "xgboost":
        return XGBoostNativeClassifier(**params, random_state=seed)
    if name == "catboost":
        return CatBoostNativeClassifier(**params, random_state=seed, verbose=False)
    raise ValueError(f"Unknown tuned model: {model_name}")
