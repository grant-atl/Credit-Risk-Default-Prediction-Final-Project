from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .models import categorical_columns, numeric_columns
from .utils import write_json


@dataclass
class ModelInputSchema:
    columns: list[str]
    dtypes: dict[str, str]
    categorical_columns: list[str]
    numeric_columns: list[str]


def build_model_input_schema(X: pd.DataFrame) -> ModelInputSchema:
    return ModelInputSchema(
        columns=list(X.columns),
        dtypes={col: str(dtype) for col, dtype in X.dtypes.items()},
        categorical_columns=categorical_columns(X),
        numeric_columns=numeric_columns(X),
    )


def save_model_input_schema(X: pd.DataFrame, path: str | Path) -> ModelInputSchema:
    schema = build_model_input_schema(X)
    write_json(path, asdict(schema))
    return schema


def validate_model_frame(X: pd.DataFrame, schema: ModelInputSchema | dict) -> pd.DataFrame:
    if isinstance(schema, dict):
        expected = list(schema["columns"])
    else:
        expected = list(schema.columns)
    missing = [col for col in expected if col not in X.columns]
    extra = [col for col in X.columns if col not in expected]
    if missing:
        raise ValueError(f"Input frame is missing {len(missing)} required model columns: {missing[:10]}")
    if extra:
        X = X.drop(columns=extra)
    return X[expected].copy()
