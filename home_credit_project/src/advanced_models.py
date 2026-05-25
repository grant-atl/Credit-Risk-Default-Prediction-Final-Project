from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .utils import log


def _tree_only_hyperparameters() -> dict:
    try:
        from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config

        config = get_hyperparameter_config("zeroshot")
        return {name: config[name] for name in ["GBM", "CAT", "XGB"] if name in config}
    except Exception:
        return {
            "GBM": [
                {"extra_trees": True, "ag_args": {"name_suffix": "XT"}},
                {},
                {
                    "learning_rate": 0.03,
                    "num_leaves": 128,
                    "feature_fraction": 0.9,
                    "min_data_in_leaf": 3,
                    "ag_args": {"name_suffix": "Large", "priority": 0, "hyperparameter_tune_kwargs": None},
                },
            ],
            "CAT": {},
            "XGB": {},
        }


def run_autogluon_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    results_dir: str | Path,
    time_limit: int = 3600,
    presets: str = "best_quality",
    model_profile: str = "trees",
    fold_fitting_strategy: str = "sequential_local",
) -> tuple[object, pd.DataFrame]:
    try:
        from autogluon.tabular import TabularPredictor
    except Exception as exc:
        raise ImportError("AutoGluon is required for the autogluon model. Install requirements_home_credit.txt.") from exc

    results_dir = Path(results_dir)
    hyperparameters = _tree_only_hyperparameters() if model_profile == "trees" else None
    log(
        "autogluon: starting benchmark "
        f"rows={len(X_train):,} features={X_train.shape[1]:,} "
        f"time_limit={time_limit}s presets={presets} profile={model_profile}"
    )
    if hyperparameters is not None:
        log(f"autogluon: restricted to model families={', '.join(hyperparameters)}")
    log(f"autogluon: fold_fitting_strategy={fold_fitting_strategy}")
    train_data = X_train.copy()
    train_data["target"] = y_train.to_numpy()
    validation_data = X_validation.copy()
    validation_data["target"] = y_validation.to_numpy()
    model_path = results_dir / f"autogluon_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log(f"autogluon: model path {model_path}")
    predictor = TabularPredictor(label="target", eval_metric="roc_auc", path=str(model_path)).fit(
        train_data=train_data,
        tuning_data=validation_data,
        presets=presets,
        time_limit=time_limit,
        use_bag_holdout=True,
        dynamic_stacking=False,
        num_stack_levels=1,
        hyperparameters=hyperparameters,
        fit_strategy="sequential",
        ag_args_ensemble={"fold_fitting_strategy": fold_fitting_strategy},
        verbosity=2,
    )
    leaderboard = predictor.leaderboard(validation_data, silent=True)
    validation_proba = predictor.predict_proba(X_validation)[1].to_numpy(dtype=float)
    report = pd.DataFrame(
        [
            {
                "model": "autogluon",
                "status": "ok",
                "validation_roc_auc": roc_auc_score(y_validation, validation_proba),
                "validation_average_precision": average_precision_score(y_validation, validation_proba),
            }
        ]
    )
    leaderboard.to_csv(results_dir / "autogluon_leaderboard.csv", index=False)
    report.to_csv(results_dir / "autogluon_metrics.csv", index=False)
    log(f"autogluon: finished validation_roc_auc={float(report.loc[0, 'validation_roc_auc']):.4f}")
    return predictor, report
