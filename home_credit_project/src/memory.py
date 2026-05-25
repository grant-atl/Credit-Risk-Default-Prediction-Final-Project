from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def memory_usage_mb(frame: pd.DataFrame) -> float:
    return float(frame.memory_usage(deep=True).sum() / 1024**2)


def optimize_dtypes(frame: pd.DataFrame, category_threshold: float = 0.50) -> pd.DataFrame:
    out = frame.copy()
    for col in out.select_dtypes(include=["int", "int64", "int32"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")
    for col in out.select_dtypes(include=["float"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="float")
    for col in out.select_dtypes(include=["object"]).columns:
        nunique = out[col].nunique(dropna=False)
        if len(out) and nunique / len(out) <= category_threshold:
            out[col] = out[col].astype("category")
    return out


def save_cache(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401

        output = path.with_suffix(".parquet")
        frame.to_parquet(output, index=False)
        return output
    except Exception:
        output = path.with_suffix(".pkl")
        frame.to_pickle(output)
        return output


def load_cache(path: str | Path) -> pd.DataFrame | None:
    base = Path(path)
    parquet = base.with_suffix(".parquet")
    pickle = base.with_suffix(".pkl")
    if parquet.exists():
        return pd.read_parquet(parquet)
    if pickle.exists():
        return pd.read_pickle(pickle)
    return None

