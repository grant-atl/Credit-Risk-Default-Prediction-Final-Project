from pathlib import Path

import pandas as pd

from home_credit_project.src.config import ID_COLUMN, TARGET_COLUMN
from home_credit_project.src.data import validate_application_train, validate_home_credit_files


def test_validate_application_train_reports_summary():
    frame = pd.DataFrame({ID_COLUMN: [1, 2, 3, 4], TARGET_COLUMN: [0, 1, 0, 0], "AMT_CREDIT": [10, 20, 30, 40]})

    summary = validate_application_train(frame)

    assert summary["rows"] == 4
    assert summary["columns"] == 3
    assert summary["target_rate"] == 0.25


def test_validate_home_credit_files_writes_setup_for_missing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    missing = validate_home_credit_files(tmp_path / "data")

    assert missing
    assert Path("DATA_SETUP.md").exists()

