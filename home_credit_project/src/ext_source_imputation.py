from __future__ import annotations

import numpy as np
import pandas as pd

from .models import categorical_columns
from .utils import log, safe_divide


EXT_SOURCE_IMPUTED_COLUMN = "EXT_SOURCE_1_lgbm_imputed"
EXT_SOURCE_MISSING_FLAG = "EXT_SOURCE_1_was_missing"


def add_ext_source_1_imputation(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_frozen_test: pd.DataFrame,
    *,
    seed: int = 42,
    min_known_rows: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Add train-split-only EXT_SOURCE_1 imputation features.

    The imputer is fit only on the training split rows where EXT_SOURCE_1 is observed.
    Validation and frozen-test rows are transformed with that fitted imputer.
    """
    if "EXT_SOURCE_1" not in X_train:
        report = pd.DataFrame([{"status": "skipped", "reason": "EXT_SOURCE_1_missing"}])
        return X_train, X_validation, X_frozen_test, report

    known_mask = X_train["EXT_SOURCE_1"].notna()
    report_row = {
        "status": "ok",
        "method": "lightgbm_regression",
        "train_known_rows": int(known_mask.sum()),
        "train_missing_rows": int((~known_mask).sum()),
        "validation_missing_rows": int(X_validation["EXT_SOURCE_1"].isna().sum()),
        "frozen_test_missing_rows": int(X_frozen_test["EXT_SOURCE_1"].isna().sum()),
    }
    if int(known_mask.sum()) < min_known_rows:
        median_value = float(pd.to_numeric(X_train["EXT_SOURCE_1"], errors="coerce").median())
        report_row.update({"method": "median_fallback", "reason": "insufficient_known_rows", "median": median_value})
        return (
            _add_imputed_features(X_train, pd.Series(median_value, index=X_train.index)),
            _add_imputed_features(X_validation, pd.Series(median_value, index=X_validation.index)),
            _add_imputed_features(X_frozen_test, pd.Series(median_value, index=X_frozen_test.index)),
            pd.DataFrame([report_row]),
        )

    try:
        from lightgbm import LGBMRegressor, early_stopping
        from sklearn.model_selection import train_test_split
    except ImportError:
        median_value = float(pd.to_numeric(X_train["EXT_SOURCE_1"], errors="coerce").median())
        report_row.update({"method": "median_fallback", "reason": "lightgbm_unavailable", "median": median_value})
        return (
            _add_imputed_features(X_train, pd.Series(median_value, index=X_train.index)),
            _add_imputed_features(X_validation, pd.Series(median_value, index=X_validation.index)),
            _add_imputed_features(X_frozen_test, pd.Series(median_value, index=X_frozen_test.index)),
            pd.DataFrame([report_row]),
        )

    imputer_columns = _imputer_columns(X_train)
    metadata = _fit_feature_metadata(X_train.loc[known_mask, imputer_columns])
    X_known = _prepare_features(X_train.loc[known_mask, imputer_columns], metadata)
    y_known = pd.to_numeric(X_train.loc[known_mask, "EXT_SOURCE_1"], errors="coerce")
    model = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.85,
        colsample_bytree=0.70,
        reg_alpha=1.0,
        reg_lambda=20.0,
        objective="regression",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    if len(X_known) >= 2000:
        X_fit, X_eval, y_fit, y_eval = train_test_split(X_known, y_known, test_size=0.15, random_state=seed)
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_eval, y_eval)],
            eval_metric="l2",
            categorical_feature=metadata["cat_features"] or "auto",
            callbacks=[early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_known, y_known, categorical_feature=metadata["cat_features"] or "auto")

    train_pred = _predict_ext_source(model, X_train, imputer_columns, metadata)
    validation_pred = _predict_ext_source(model, X_validation, imputer_columns, metadata)
    frozen_pred = _predict_ext_source(model, X_frozen_test, imputer_columns, metadata)
    report_row["imputer_features"] = len(imputer_columns)
    log(
        "ext_source_imputation: fitted EXT_SOURCE_1 imputer "
        f"known_rows={report_row['train_known_rows']:,} features={len(imputer_columns):,}"
    )
    return (
        _add_imputed_features(X_train, train_pred),
        _add_imputed_features(X_validation, validation_pred),
        _add_imputed_features(X_frozen_test, frozen_pred),
        pd.DataFrame([report_row]),
    )


def _imputer_columns(X_train: pd.DataFrame) -> list[str]:
    excluded_fragments = ["ext_source_1", "external_sources", "target_encoded"]
    columns = []
    for col in X_train.columns:
        lower = col.lower()
        if col == "EXT_SOURCE_1" or any(fragment in lower for fragment in excluded_fragments):
            continue
        columns.append(col)
    return columns


def _fit_feature_metadata(X: pd.DataFrame) -> dict:
    cat_features = categorical_columns(X)
    categories = {}
    for col in cat_features:
        values = X[col].astype("string").fillna("__missing__").astype(str)
        category_values = pd.Index(values.unique()).astype(str).tolist()
        if "__missing__" not in category_values:
            category_values.append("__missing__")
        categories[col] = sorted(category_values)
    return {"columns": list(X.columns), "cat_features": cat_features, "categories": categories}


def _prepare_features(X: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    frame = X[metadata["columns"]].copy()
    for col in metadata["cat_features"]:
        values = frame[col].astype("string").fillna("__missing__").astype(str)
        categories = metadata["categories"][col]
        values = values.where(values.isin(set(categories)), "__missing__")
        frame[col] = pd.Categorical(values, categories=categories)
    for col in frame.columns:
        if col not in metadata["cat_features"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan)


def _predict_ext_source(model, X: pd.DataFrame, imputer_columns: list[str], metadata: dict) -> pd.Series:
    prepared = _prepare_features(X[imputer_columns], metadata)
    pred = np.clip(model.predict(prepared), 0.0, 1.0)
    return pd.Series(pred, index=X.index, dtype=float)


def _add_imputed_features(X: pd.DataFrame, predicted_ext1: pd.Series) -> pd.DataFrame:
    out = X.copy()
    observed = pd.to_numeric(out["EXT_SOURCE_1"], errors="coerce")
    imputed = observed.where(observed.notna(), predicted_ext1.reindex(out.index))
    out[EXT_SOURCE_IMPUTED_COLUMN] = imputed
    out[EXT_SOURCE_MISSING_FLAG] = observed.isna().astype(int)
    ext_cols = [col for col in [EXT_SOURCE_IMPUTED_COLUMN, "EXT_SOURCE_2", "EXT_SOURCE_3"] if col in out]
    if ext_cols:
        ext = out[ext_cols].apply(pd.to_numeric, errors="coerce")
        out["external_sources_mean_imputed"] = ext.mean(axis=1)
        out["external_sources_min_imputed"] = ext.min(axis=1)
        out["external_sources_max_imputed"] = ext.max(axis=1)
        out["external_sources_product_imputed"] = ext.prod(axis=1, skipna=False)
        if "AMT_CREDIT" in out:
            out["external_sources_mean_imputed_to_credit"] = safe_divide(out["external_sources_mean_imputed"], out["AMT_CREDIT"])
        for ratio_col in ["credit_to_income", "annuity_to_income", "annuity_to_credit", "goods_to_credit", "age_years"]:
            if ratio_col in out:
                out[f"ext_source_1_imputed_x_{ratio_col}"] = out[EXT_SOURCE_IMPUTED_COLUMN] * pd.to_numeric(out[ratio_col], errors="coerce")
                out[f"external_sources_mean_imputed_x_{ratio_col}"] = out["external_sources_mean_imputed"] * pd.to_numeric(out[ratio_col], errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)
