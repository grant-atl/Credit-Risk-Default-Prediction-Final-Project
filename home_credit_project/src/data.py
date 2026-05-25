from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import DEFAULT_DATA_DIR, ID_COLUMN, REQUIRED_FILES, TARGET_COLUMN
from .memory import memory_usage_mb, optimize_dtypes


def _path(data_dir: str | Path, filename: str) -> Path:
    return Path(data_dir) / filename


def validate_home_credit_files(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[Path]:
    data_dir = Path(data_dir)
    missing = [data_dir / filename for filename in REQUIRED_FILES.values() if not (data_dir / filename).exists()]
    if missing:
        write_data_setup(missing, data_dir)
    return missing


def write_data_setup(missing: list[Path], data_dir: Path) -> None:
    lines = [
        "# Home Credit Data Setup",
        "",
        "The modeling pipeline expects the Home Credit CSV files in:",
        "",
        f"```text\n{data_dir}\n```",
        "",
        "Missing files:",
        "",
        *[f"- `{path}`" for path in missing],
        "",
        "Place the files there manually. This project does not download data.",
        "",
        "Expected files:",
        "",
        *[f"- `{filename}`" for filename in REQUIRED_FILES.values()],
    ]
    Path("DATA_SETUP.md").write_text("\n".join(lines) + "\n")


def _read_csv(path: str | Path, optimize: bool = True, **kwargs) -> pd.DataFrame:
    frame = pd.read_csv(path, **kwargs)
    return optimize_dtypes(frame) if optimize else frame


def load_application_train(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    frame = _read_csv(path, optimize=optimize)
    validate_application_train(frame)
    return frame


def load_bureau(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_bureau_balance(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_previous_application(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_installments_payments(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_pos_cash_balance(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_credit_card_balance(path: str | Path, optimize: bool = True) -> pd.DataFrame:
    return _read_csv(path, optimize=optimize)


def load_column_descriptions(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="latin1")


def validate_application_train(frame: pd.DataFrame) -> dict[str, float | int]:
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"application_train missing required columns: {sorted(missing)}")
    target_values = set(frame[TARGET_COLUMN].dropna().astype(int).unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"TARGET must be binary 0/1, got {sorted(target_values)}")
    duplicate_ids = int(frame[ID_COLUMN].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"application_train has duplicate {ID_COLUMN} values: {duplicate_ids}")
    return application_summary(frame)


def application_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_values": int(frame.isna().sum().sum()),
        "missing_rate": float(frame.isna().mean().mean()),
        "target_rate": float(frame[TARGET_COLUMN].mean()) if TARGET_COLUMN in frame else float("nan"),
        "memory_mb": memory_usage_mb(frame),
    }


def sample_training_rows(frame: pd.DataFrame, sample_rows: int | None, seed: int) -> pd.DataFrame:
    if sample_rows is None or sample_rows >= len(frame):
        return frame.copy()
    if sample_rows < 100:
        raise ValueError("sample_rows must be at least 100.")
    frac = sample_rows / len(frame)
    return frame.groupby(TARGET_COLUMN, group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Home Credit input files.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = validate_home_credit_files(args.data_dir)
    if missing:
        print("Missing Home Credit files:")
        for path in missing:
            print(f"- {path}")
        print("Wrote DATA_SETUP.md")
        return
    train = load_application_train(_path(args.data_dir, REQUIRED_FILES["application_train"]))
    summary = validate_application_train(train)
    print("Home Credit data validation passed.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
