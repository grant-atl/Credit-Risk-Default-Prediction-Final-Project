from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FeatureSelectionResult:
    selected_columns: list[str]
    report: pd.DataFrame


def select_feature_columns(
    X_train: pd.DataFrame,
    y_train: pd.Series | None = None,
    *,
    max_missing_rate: float = 0.995,
    corr_threshold: float = 0.98,
    min_unique_values: int = 2,
    max_features: int | None = None,
) -> FeatureSelectionResult:
    """Select stable raw features using train-split-only unsupervised checks."""
    dropped: dict[str, dict] = {}
    missing_rates = X_train.isna().mean()
    unique_counts = X_train.nunique(dropna=True)

    for col in X_train.columns:
        missing_rate = float(missing_rates[col])
        unique_count = int(unique_counts[col])
        if missing_rate > max_missing_rate:
            dropped[col] = {
                "feature": col,
                "reason": "high_missing_rate",
                "value": missing_rate,
            }
        elif unique_count < min_unique_values:
            dropped[col] = {
                "feature": col,
                "reason": "near_zero_variance",
                "value": unique_count,
            }

    remaining = [col for col in X_train.columns if col not in dropped]
    numeric_cols = [col for col in remaining if pd.api.types.is_numeric_dtype(X_train[col])]
    if corr_threshold < 1.0 and len(numeric_cols) > 1:
        numeric = X_train[numeric_cols].astype("float32", copy=False)
        corr = numeric.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        for col in upper.columns:
            if col in dropped:
                continue
            correlated = upper.index[upper[col].gt(corr_threshold).fillna(False)].tolist()
            correlated = [candidate for candidate in correlated if candidate not in dropped]
            if correlated:
                strongest = float(upper.loc[correlated, col].max())
                dropped[col] = {
                    "feature": col,
                    "reason": "high_correlation",
                    "value": strongest,
                    "correlated_with": correlated[0],
                }

    selected = [col for col in X_train.columns if col not in dropped]
    if max_features is not None and len(selected) > max_features:
        scores = _unsupervised_feature_scores(X_train[selected])
        keep = set(scores.head(max_features)["feature"])
        score_map = scores.set_index("feature")["score"].to_dict()
        for col in selected:
            if col not in keep:
                dropped[col] = {
                    "feature": col,
                    "reason": "low_unsupervised_stability",
                    "value": float(score_map.get(col, 0.0)),
                }
        selected = [col for col in X_train.columns if col not in dropped]

    report = pd.DataFrame(list(dropped.values()))
    if report.empty:
        report = pd.DataFrame(columns=["feature", "reason", "value", "correlated_with"])
    return FeatureSelectionResult(selected_columns=selected, report=report)


def select_features_null_importance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iterations: int = 5,
    seed: int = 42,
    threshold: float = 0.0,
) -> FeatureSelectionResult:
    """Drop features whose actual importance is less than their null (shuffled) importance."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        return FeatureSelectionResult(selected_columns=list(X_train.columns), report=pd.DataFrame([{"status": "skipped", "reason": "lightgbm_unavailable"}]))

    numeric_cols = [col for col in X_train.columns if pd.api.types.is_numeric_dtype(X_train[col])]
    cat_cols = [col for col in X_train.columns if col not in numeric_cols]
    
    # Prepare dummy categorical encoding for lightgbm quickly
    X_work = X_train.copy()
    for col in cat_cols:
        X_work[col] = X_work[col].astype("category")

    y_series = pd.Series(y_train).astype(int)
    
    # Base model
    model = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=seed, verbosity=-1, n_jobs=-1)
    model.fit(X_work, y_series)
    actual_imp = pd.Series(model.feature_importances_, index=X_work.columns)

    # Null importances
    rng = np.random.default_rng(seed)
    null_importances = []
    for i in range(n_iterations):
        y_shuffled = y_series.sample(frac=1.0, random_state=int(rng.integers(0, 100000))).reset_index(drop=True)
        model.fit(X_work, y_shuffled)
        null_importances.append(model.feature_importances_)
    
    null_imp_df = pd.DataFrame(null_importances, columns=X_work.columns)
    null_imp_mean = null_imp_df.mean(axis=0)

    # Select features where actual > null + threshold
    dropped = {}
    for col in X_work.columns:
        if actual_imp[col] <= null_imp_mean[col] + threshold:
            dropped[col] = {
                "feature": col,
                "reason": "null_importance",
                "actual_importance": float(actual_imp[col]),
                "null_importance_mean": float(null_imp_mean[col])
            }
            
    selected = [col for col in X_train.columns if col not in dropped]
    report = pd.DataFrame(list(dropped.values()))
    if report.empty:
        report = pd.DataFrame(columns=["feature", "reason", "actual_importance", "null_importance_mean"])
    return FeatureSelectionResult(selected_columns=selected, report=report)


def _unsupervised_feature_scores(X_train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in X_train.columns:
        series = X_train[col]
        missing_penalty = 1.0 - float(series.isna().mean())
        unique_count = int(series.nunique(dropna=True))
        if unique_count < 2:
            score = 0.0
        elif pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            dispersion = float(numeric.std(skipna=True) or 0.0)
            score = missing_penalty * np.log1p(unique_count) * np.log1p(abs(dispersion))
        else:
            score = missing_penalty * np.log1p(unique_count)
        rows.append({"feature": col, "score": score})
    return pd.DataFrame(rows).sort_values(["score", "feature"], ascending=[False, True]).reset_index(drop=True)
