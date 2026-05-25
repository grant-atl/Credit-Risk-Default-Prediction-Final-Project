import pandas as pd

from home_credit_project.src.split import train_validation_frozen_test_split


def test_train_validation_frozen_test_split_is_stratified():
    X = pd.DataFrame({"x": range(1000)})
    y = pd.Series([0] * 900 + [1] * 100)

    splits = train_validation_frozen_test_split(X, y, seed=42)

    assert len(splits["X_train"]) == 600
    assert len(splits["X_validation"]) == 200
    assert len(splits["X_frozen_test"]) == 200
    assert abs(splits["y_train"].mean() - 0.10) < 0.01
    assert abs(splits["y_validation"].mean() - 0.10) < 0.01
    assert abs(splits["y_frozen_test"].mean() - 0.10) < 0.01

