from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import RANDOM_STATE


def train_validation_frozen_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = RANDOM_STATE,
    train_size: float = 0.60,
    validation_size: float = 0.20,
    frozen_test_size: float = 0.20,
) -> dict[str, pd.DataFrame | pd.Series]:
    total = train_size + validation_size + frozen_test_size
    if abs(total - 1.0) > 1e-8:
        raise ValueError("Split fractions must sum to 1.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        stratify=y,
        random_state=seed,
    )
    relative_test = frozen_test_size / (validation_size + frozen_test_size)
    X_validation, X_frozen_test, y_validation, y_frozen_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        stratify=y_temp,
        random_state=seed,
    )
    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_frozen_test": X_frozen_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_frozen_test": y_frozen_test,
    }


def save_split_indices(splits: dict[str, pd.DataFrame | pd.Series], path: str | Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "validation", "frozen_test"]:
        X_split = splits[f"X_{split}"]
        rows.extend({"row_index": int(idx), "split": split} for idx in X_split.index)
    frame = pd.DataFrame(rows).sort_values(["split", "row_index"]).reset_index(drop=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def stratified_kfold(y: pd.Series, n_splits: int = 5, seed: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

