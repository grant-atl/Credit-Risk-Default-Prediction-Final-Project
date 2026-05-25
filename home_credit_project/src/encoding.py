from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .models import categorical_columns


DEFAULT_TARGET_ENCODING_COLUMNS = [
    "ORGANIZATION_TYPE",
    "OCCUPATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "NAME_TYPE_SUITE",
    "income_type_x_occupation",
    "education_x_family_status",
    "region_rating_x_age_bin",
]


def add_oof_target_encoding(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    X_frozen_test: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    n_splits: int = 5,
    smoothing: float = 10.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_columns = columns or DEFAULT_TARGET_ENCODING_COLUMNS
    available = [col for col in candidate_columns if col in X_train.columns]
    available = [col for col in available if col in categorical_columns(X_train)]
    if not available:
        empty = pd.DataFrame(columns=["feature", "encoded_feature", "n_categories", "global_rate"])
        return X_train, X_validation, X_frozen_test, empty

    train_out = X_train.copy()
    validation_out = X_validation.copy()
    frozen_out = X_frozen_test.copy()
    y = pd.Series(y_train).astype(float)
    global_rate = float(y.mean())
    actual_splits = min(n_splits, int(y.value_counts().min()))
    if actual_splits < 2:
        empty = pd.DataFrame(columns=["feature", "encoded_feature", "n_categories", "global_rate"])
        return X_train, X_validation, X_frozen_test, empty
    folds = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    report_rows = []

    for col in available:
        encoded_name = f"{col.lower()}_target_encoded"
        train_values = X_train[col].astype("string").fillna("__missing__")
        train_encoded = pd.Series(global_rate, index=X_train.index, dtype=float)
        for fit_idx, encode_idx in folds.split(X_train, y.astype(int)):
            fit_values = train_values.iloc[fit_idx]
            fit_y = y.iloc[fit_idx]
            mapping = _smoothed_mapping(fit_values, fit_y, global_rate, smoothing)
            train_encoded.iloc[encode_idx] = train_values.iloc[encode_idx].map(mapping).fillna(global_rate).to_numpy()

        full_mapping = _smoothed_mapping(train_values, y, global_rate, smoothing)
        train_out[encoded_name] = train_encoded
        validation_out[encoded_name] = X_validation[col].astype("string").fillna("__missing__").map(full_mapping).fillna(global_rate).astype(float)
        frozen_out[encoded_name] = X_frozen_test[col].astype("string").fillna("__missing__").map(full_mapping).fillna(global_rate).astype(float)
        report_rows.append(
            {
                "feature": col,
                "encoded_feature": encoded_name,
                "n_categories": int(train_values.nunique(dropna=False)),
                "global_rate": global_rate,
            }
        )

    return train_out, validation_out, frozen_out, pd.DataFrame(report_rows)


def _smoothed_mapping(values: pd.Series, y: pd.Series, global_rate: float, smoothing: float) -> pd.Series:
    counts = values.value_counts(dropna=False)
    means = y.groupby(values).mean()
    return ((means * counts) + global_rate * smoothing) / (counts + smoothing)
