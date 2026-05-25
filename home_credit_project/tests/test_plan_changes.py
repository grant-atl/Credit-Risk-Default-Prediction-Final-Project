import sys
import types

import numpy as np
import pandas as pd
import pytest

from home_credit_project.src.advanced_models import run_autogluon_benchmark
from home_credit_project.src.calibration import ProbabilityCalibrator, expected_calibration_error
from home_credit_project.src.ensemble import ValidationWeightedProbabilityEnsemble
from home_credit_project.src.evaluate import bootstrap_metric_intervals, cost_threshold_table
from home_credit_project.src.explain import save_shap_summary
from home_credit_project.src.ext_source_imputation import EXT_SOURCE_IMPUTED_COLUMN, add_ext_source_1_imputation
from home_credit_project.src.feature_selection import select_feature_columns
from home_credit_project.src.fairness import fairness_threshold_mitigation_report, sample_reweighting_weights
from home_credit_project.src.models import LightGBMNativeClassifier, XGBoostNativeClassifier, build_model


def test_tree_builders_do_not_one_hot_encode():
    X = pd.DataFrame({"cat": ["a", "b", "a", "c"], "num": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 1, 0, 1])

    assert not hasattr(build_model("lightgbm", X, y, quick=True), "named_steps")
    assert not hasattr(build_model("xgboost", X, y, quick=True), "named_steps")


def test_native_categorical_models_handle_unseen_categories():
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    X = pd.DataFrame(
        {
            "cat": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "num": [0.1, 1.2, 0.2, 1.1, 0.3, 1.3, 0.4, 1.4],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    X_unseen = pd.DataFrame({"cat": ["c", "a"], "num": [0.5, 0.6]})

    lgbm = LightGBMNativeClassifier(n_estimators=10, min_child_samples=1, early_stopping_rounds=None, random_state=1)
    lgbm.fit(X, y)
    assert np.isfinite(lgbm.predict_proba(X_unseen)).all()

    xgb = XGBoostNativeClassifier(n_estimators=10, min_child_weight=1.0, early_stopping_rounds=None, random_state=1)
    xgb.fit(X, y)
    assert np.isfinite(xgb.predict_proba(X_unseen)).all()


def test_feature_selection_cap_is_unsupervised():
    X = pd.DataFrame(
        {
            "stable_numeric": np.arange(20),
            "mostly_missing": [np.nan] * 19 + [1.0],
            "category": ["a", "b"] * 10,
        }
    )
    y = pd.Series([0, 1] * 10)

    selection = select_feature_columns(X, y, max_missing_rate=0.95, max_features=2)

    assert "low_univariate_signal" not in set(selection.report["reason"])
    assert "mostly_missing" in set(selection.report["feature"])


def test_ext_source_imputation_uses_train_split_values_for_fallback():
    X_train = pd.DataFrame(
        {
            "EXT_SOURCE_1": [0.2, 0.4, np.nan],
            "EXT_SOURCE_2": [0.3, 0.5, 0.7],
            "EXT_SOURCE_3": [0.4, 0.6, 0.8],
            "credit_to_income": [1.0, 2.0, 3.0],
        }
    )
    X_validation = pd.DataFrame(
        {
            "EXT_SOURCE_1": [np.nan, 0.9],
            "EXT_SOURCE_2": [0.1, 0.2],
            "EXT_SOURCE_3": [0.3, 0.4],
            "credit_to_income": [1.0, 2.0],
        }
    )

    X_train_out, X_validation_out, _, report = add_ext_source_1_imputation(
        X_train,
        X_validation,
        X_validation.copy(),
        min_known_rows=99,
    )

    assert report.loc[0, "method"] == "median_fallback"
    assert np.isclose(X_train_out.loc[2, EXT_SOURCE_IMPUTED_COLUMN], 0.3)
    assert np.isclose(X_validation_out.loc[0, EXT_SOURCE_IMPUTED_COLUMN], 0.3)
    assert np.isclose(X_validation_out.loc[1, EXT_SOURCE_IMPUTED_COLUMN], 0.9)


def test_calibration_metrics_are_finite():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.05, 0.25, 0.55, 0.95])

    calibrated = ProbabilityCalibrator("platt").fit_transform(y, proba)

    assert np.isfinite(calibrated).all()
    assert np.isfinite(expected_calibration_error(y, calibrated))


class _FixedModel:
    def __init__(self, proba):
        self.proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X):
        p = self.proba[: len(X)]
        return np.column_stack([1.0 - p, p])


def test_ensemble_weights_are_constrained():
    X = pd.DataFrame({"x": [0, 1, 2, 3]})
    y = pd.Series([0, 0, 1, 1])
    ensemble = ValidationWeightedProbabilityEnsemble(
        {
            "a": _FixedModel([0.1, 0.2, 0.8, 0.9]),
            "b": _FixedModel([0.4, 0.3, 0.6, 0.7]),
        }
    ).fit(X, y, seed=1)

    assert np.all(ensemble.weights_ >= 0.0)
    assert np.isclose(ensemble.weights_.sum(), 1.0)


def test_fairness_reweighting_and_threshold_mitigation_outputs():
    X = pd.DataFrame(
        {
            "CODE_GENDER": ["F", "F", "F", "M"],
            "age_bin": ["young", "young", "older", "older"],
        }
    )
    weights = sample_reweighting_weights(X, clip_min=0.5, clip_max=3.0)

    assert weights.index.equals(X.index)
    assert np.isfinite(weights).all()
    assert weights.min() >= 0.5
    assert weights.max() <= 3.0

    validation = pd.DataFrame(
        {
            "actual": [0, 1, 0, 1],
            "predicted_probability": [0.1, 0.2, 0.8, 0.9],
            "predicted": [0, 0, 1, 1],
            "threshold": [0.5] * 4,
            "CODE_GENDER": ["A", "A", "B", "B"],
        }
    )
    frozen = validation.copy()
    thresholds, report = fairness_threshold_mitigation_report(
        validation,
        frozen,
        attributes=["CODE_GENDER"],
        base_threshold=0.5,
        min_group_size=1,
    )

    assert set(thresholds["group"]) == {"A", "B"}
    assert {"selection_rate_gap", "equalized_odds_gap"}.issubset(set(report["metric"]))


def test_bootstrap_cost_and_shap_artifacts_are_written(tmp_path):
    y = np.array([0, 0, 1, 1, 1])
    proba = np.array([0.05, 0.2, 0.55, 0.8, 0.9])

    intervals = bootstrap_metric_intervals(y, proba, n_bootstrap=5, seed=1)
    costs = cost_threshold_table(y, proba)

    assert {"roc_auc", "average_precision"} == set(intervals["metric"])
    assert np.isfinite(costs["expected_cost"]).all()

    X = pd.DataFrame({"x": [1.0, 2.0]})
    summary = save_shap_summary(
        _FixedModel([0.1, 0.9]),
        X,
        tmp_path / "shap_summary.csv",
        tmp_path / "shap_summary.png",
        sample_size=0,
    )

    assert summary.loc[0, "status"] == "skipped"
    assert (tmp_path / "shap_summary.csv").exists()


def test_autogluon_uses_safe_sequential_fold_strategy(tmp_path, monkeypatch):
    fit_kwargs = {}

    class FakePredictor:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, **kwargs):
            fit_kwargs.update(kwargs)
            return self

        def leaderboard(self, data, silent=True):
            return pd.DataFrame({"model": ["fake"], "score_val": [0.5]})

        def predict_proba(self, X):
            return pd.DataFrame({0: [0.8] * len(X), 1: [0.2] * len(X)}, index=X.index)

    monkeypatch.setitem(sys.modules, "autogluon", types.ModuleType("autogluon"))
    fake_tabular = types.ModuleType("autogluon.tabular")
    fake_tabular.TabularPredictor = FakePredictor
    monkeypatch.setitem(sys.modules, "autogluon.tabular", fake_tabular)

    X_train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    y_train = pd.Series([0, 1, 0, 1])
    X_validation = pd.DataFrame({"x": [4.0, 5.0, 6.0, 7.0]})
    y_validation = pd.Series([0, 1, 0, 1])

    run_autogluon_benchmark(
        X_train,
        y_train,
        X_validation,
        y_validation,
        tmp_path,
        time_limit=1,
        model_profile="full",
    )

    assert fit_kwargs["fit_strategy"] == "sequential"
    assert fit_kwargs["ag_args_ensemble"]["fold_fitting_strategy"] == "sequential_local"
