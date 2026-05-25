from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DIRECT_SENSITIVE_COLUMNS, ID_COLUMN, RANDOM_STATE, TARGET_COLUMN
from .models_nn import TorchTabularMLPClassifier


@dataclass
class ModelSpec:
    name: str
    estimator: object
    supports_feature_importance: bool = False


def prepare_model_frame(X: pd.DataFrame, fairness_mode: str = "benchmark") -> pd.DataFrame:
    drop_cols = {ID_COLUMN, TARGET_COLUMN}
    if fairness_mode == "fair_drop_sensitive":
        drop_cols.update(DIRECT_SENSITIVE_COLUMNS)
    elif fairness_mode != "benchmark":
        raise ValueError("fairness_mode must be benchmark or fair_drop_sensitive.")
    cols = [col for col in X.columns if col not in drop_cols]
    return X[cols].copy()


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [
        col
        for col in X.columns
        if str(X[col].dtype) in {"object", "category", "string", "boolean"} or str(X[col].dtype).startswith("string")
    ]


def numeric_columns(X: pd.DataFrame) -> list[str]:
    cats = set(categorical_columns(X))
    return [col for col in X.columns if col not in cats]


def _one_hot_encoder(dense: bool = False, max_categories: int | None = None) -> OneHotEncoder:
    kwargs = {"handle_unknown": "ignore", "max_categories": max_categories}
    try:
        return OneHotEncoder(sparse_output=not dense, **kwargs)
    except TypeError:
        kwargs.pop("max_categories", None)
        return OneHotEncoder(sparse=not dense, **kwargs)


def build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = False,
    dense: bool = False,
    max_categories: int | None = None,
) -> ColumnTransformer:
    cats = categorical_columns(X)
    nums = [col for col in X.columns if col not in cats]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = []
    if nums:
        transformers.append(("numeric", Pipeline(numeric_steps), nums))
    if cats:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        ("one_hot", _one_hot_encoder(dense=dense, max_categories=max_categories)),
                    ]
                ),
                cats,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0 if dense else 0.3)


class CatBoostNativeClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        iterations: int = 800,
        depth: int = 6,
        learning_rate: float = 0.03,
        l2_leaf_reg: float = 8.0,
        auto_class_weights: str | None = "Balanced",
        early_stopping_rounds: int | None = 50,
        validation_fraction: float = 0.10,
        random_state: int = RANDOM_STATE,
        verbose: bool = False,
        task_type: str | None = None,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbose = verbose
        self.task_type = task_type

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("catboost is required for CatBoostNativeClassifier.") from exc

        X_fit = self._prepare(X)
        self.feature_names_in_ = list(X_fit.columns)
        self.cat_features_ = categorical_columns(X_fit)
        model_kwargs = {
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "l2_leaf_reg": self.l2_leaf_reg,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "auto_class_weights": self.auto_class_weights,
            "random_seed": self.random_state,
            "allow_writing_files": False,
            "verbose": self.verbose,
        }
        task_type = self.task_type or os.environ.get("HOME_CREDIT_CATBOOST_TASK_TYPE")
        if task_type:
            model_kwargs["task_type"] = task_type
        self.model_ = CatBoostClassifier(**model_kwargs)
        fit_kwargs = {"cat_features": self.cat_features_}
        y_series = pd.Series(y).astype(int)
        if self.early_stopping_rounds and y_series.nunique() == 2 and min(y_series.value_counts()) >= 2:
            X_model, X_eval, y_model, y_eval = train_test_split(
                X_fit,
                y_series,
                test_size=self.validation_fraction,
                stratify=y_series,
                random_state=self.random_state,
            )
            fit_kwargs.update({"eval_set": (X_eval, y_eval), "early_stopping_rounds": self.early_stopping_rounds, "use_best_model": True})
            if sample_weight is not None:
                weight_series = pd.Series(sample_weight, index=X_fit.index)
                fit_kwargs["sample_weight"] = weight_series.loc[X_model.index]
            self.model_.fit(X_model, y_model, **fit_kwargs)
        else:
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            self.model_.fit(X_fit, y_series, **fit_kwargs)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame):
        return self.model_.predict_proba(self._prepare(X)[self.feature_names_in_])

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(self._prepare(X)[self.feature_names_in_])

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        for col in categorical_columns(frame):
            frame[col] = frame[col].astype("string").fillna("__missing__").astype(str)
        return frame.replace([np.inf, -np.inf], np.nan)


class _NativeCategoricalMixin:
    def _fit_feature_metadata(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        self.feature_names_in_ = list(frame.columns)
        self.cat_features_ = categorical_columns(frame)
        self.categories_ = {}
        for col in self.cat_features_:
            values = frame[col].astype("string").fillna("__missing__")
            categories = pd.Index(values.unique()).astype(str).tolist()
            if "__missing__" not in categories:
                categories.append("__missing__")
            self.categories_[col] = sorted(categories)
        return self._prepare_features(frame)

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X[self.feature_names_in_].copy()
        for col in self.cat_features_:
            values = frame[col].astype("string").fillna("__missing__").astype(str)
            known = set(self.categories_[col])
            values = values.where(values.isin(known), "__missing__")
            frame[col] = pd.Categorical(values, categories=self.categories_[col])
        for col in frame.columns:
            if col not in self.cat_features_:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame.replace([np.inf, -np.inf], np.nan)


class LightGBMNativeClassifier(_NativeCategoricalMixin, BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_estimators: int = 1200,
        learning_rate: float = 0.025,
        num_leaves: int = 63,
        max_depth: int = -1,
        min_child_samples: int = 120,
        subsample: float = 0.85,
        colsample_bytree: float = 0.70,
        reg_alpha: float = 2.0,
        reg_lambda: float = 25.0,
        scale_pos_weight: float | None = None,
        early_stopping_rounds: int | None = 100,
        validation_fraction: float = 0.10,
        random_state: int = RANDOM_STATE,
        verbosity: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbosity = verbosity

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        try:
            from lightgbm import LGBMClassifier, early_stopping
        except ImportError as exc:
            raise ImportError("lightgbm is required for LightGBMNativeClassifier.") from exc

        X_fit = self._fit_feature_metadata(X)
        y_series = pd.Series(y).astype(int)
        self.model_ = LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective="binary",
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=self.verbosity,
        )
        fit_kwargs = {"categorical_feature": self.cat_features_ or "auto"}
        if self.early_stopping_rounds and y_series.nunique() == 2 and min(y_series.value_counts()) >= 2:
            X_model, X_eval, y_model, y_eval = train_test_split(
                X_fit,
                y_series,
                test_size=self.validation_fraction,
                stratify=y_series,
                random_state=self.random_state,
            )
            fit_kwargs.update(
                {
                    "eval_set": [(X_eval, y_eval)],
                    "eval_metric": "auc",
                    "callbacks": [early_stopping(self.early_stopping_rounds, verbose=False)],
                }
            )
            if sample_weight is not None:
                weight_series = pd.Series(sample_weight, index=X_fit.index)
                fit_kwargs["sample_weight"] = weight_series.loc[X_model.index]
            self.model_.fit(X_model, y_model, **fit_kwargs)
        else:
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            self.model_.fit(X_fit, y_series, **fit_kwargs)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame):
        return self.model_.predict_proba(self._prepare_features(X))

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(self._prepare_features(X))

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


class XGBoostNativeClassifier(_NativeCategoricalMixin, BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_estimators: int = 1000,
        max_depth: int = 3,
        learning_rate: float = 0.025,
        min_child_weight: float = 40.0,
        gamma: float = 1.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.70,
        colsample_bylevel: float = 0.80,
        reg_alpha: float = 2.0,
        reg_lambda: float = 30.0,
        scale_pos_weight: float | None = None,
        grow_policy: str = "depthwise",
        early_stopping_rounds: int | None = 100,
        validation_fraction: float = 0.10,
        random_state: int = RANDOM_STATE,
        device: str | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.scale_pos_weight = scale_pos_weight
        self.grow_policy = grow_policy
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.device = device

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is required for XGBoostNativeClassifier.") from exc

        X_fit = self._fit_feature_metadata(X)
        y_series = pd.Series(y).astype(int)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            gamma=self.gamma,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            colsample_bylevel=self.colsample_bylevel,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            grow_policy=self.grow_policy,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            device=self.device or os.environ.get("HOME_CREDIT_XGBOOST_DEVICE", "cpu"),
            enable_categorical=True,
            scale_pos_weight=self.scale_pos_weight,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.random_state,
            n_jobs=-1,
        )
        if self.early_stopping_rounds and y_series.nunique() == 2 and min(y_series.value_counts()) >= 2:
            X_model, X_eval, y_model, y_eval = train_test_split(
                X_fit,
                y_series,
                test_size=self.validation_fraction,
                stratify=y_series,
                random_state=self.random_state,
            )
            fit_kwargs = {}
            if sample_weight is not None:
                weight_series = pd.Series(sample_weight, index=X_fit.index)
                fit_kwargs["sample_weight"] = weight_series.loc[X_model.index]
            self.model_.fit(X_model, y_model, eval_set=[(X_eval, y_eval)], verbose=False, **fit_kwargs)
        else:
            fit_kwargs = {}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            self.model_.fit(X_fit, y_series, verbose=False, **fit_kwargs)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame):
        return self.model_.predict_proba(self._prepare_features(X))

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(self._prepare_features(X))

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


def class_ratio(y) -> float:
    values = np.asarray(y).astype(int)
    positives = max(int((values == 1).sum()), 1)
    negatives = max(int((values == 0).sum()), 1)
    return negatives / positives


def build_model(name: str, X_train: pd.DataFrame, y_train, quick: bool = False, seed: int = RANDOM_STATE) -> object:
    name = name.lower()
    ratio = class_ratio(y_train)

    if name == "dummy":
        return DummyClassifier(strategy="prior")

    if name == "logistic":
        return Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=400 if quick else 1500,
                        class_weight="balanced",
                        solver="saga",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if name == "extra_trees":
        return Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=False)),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=120 if quick else 500,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if name == "lightgbm":
        return LightGBMNativeClassifier(
            n_estimators=200 if quick else 1200,
            learning_rate=0.05 if quick else 0.025,
            num_leaves=31 if quick else 63,
            max_depth=4 if quick else -1,
            min_child_samples=120,
            subsample=0.85,
            colsample_bytree=0.70,
            reg_alpha=2.0,
            reg_lambda=25.0,
            scale_pos_weight=math.sqrt(ratio),
            early_stopping_rounds=40 if quick else 100,
            random_state=seed,
        )

    if name == "xgboost":
        return XGBoostNativeClassifier(
            n_estimators=200 if quick else 1000,
            max_depth=3,
            learning_rate=0.05 if quick else 0.025,
            min_child_weight=35.0,
            gamma=1.0,
            subsample=0.85,
            colsample_bytree=0.70,
            colsample_bylevel=0.80,
            reg_alpha=2.0,
            reg_lambda=30.0,
            scale_pos_weight=math.sqrt(ratio),
            early_stopping_rounds=40 if quick else 100,
            random_state=seed,
        )

    if name == "catboost":
        return CatBoostNativeClassifier(
            iterations=200 if quick else 1200,
            depth=5 if quick else 6,
            learning_rate=0.05 if quick else 0.025,
            l2_leaf_reg=8.0,
            auto_class_weights="Balanced",
            random_state=seed,
            verbose=False,
        )

    if name == "mlp":
        return Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=True, dense=True, max_categories=30)),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64,) if quick else (128, 64),
                        activation="relu",
                        alpha=1e-4,
                        batch_size=512,
                        learning_rate_init=1e-3,
                        early_stopping=True,
                        validation_fraction=0.15,
                        max_iter=30 if quick else 120,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if name in {"torch_mlp", "neural_net", "neural"}:
        return Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=True, dense=True, max_categories=40)),
                (
                    "model",
                    TorchTabularMLPClassifier(
                        hidden_units=(64,) if quick else (128, 64),
                        epochs=5 if quick else 15,
                        patience=2 if quick else 4,
                        batch_size=1024,
                        random_state=seed,
                        verbose=True,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown model: {name}")


def available_model_names(include_advanced: bool = False) -> list[str]:
    names = ["dummy", "logistic", "lightgbm", "catboost", "xgboost", "extra_trees", "torch_mlp"]
    if include_advanced:
        names.extend(["mlp", "autogluon"])
    return names
