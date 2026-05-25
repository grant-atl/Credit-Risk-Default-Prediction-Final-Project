from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .evaluate import predict_positive_proba
from .models import build_model
from .utils import log


class ValidationWeightedProbabilityEnsemble:
    def __init__(self, models: dict[str, object], weights: np.ndarray | None = None):
        self.models = models
        self.weights = weights

    def fit(self, X_validation, y_validation, metric: str = "roc_auc", n_random_weights: int = 1000, seed: int = 42):
        self.model_names_ = list(self.models.keys())
        predictions = np.column_stack([predict_positive_proba(model, X_validation) for model in self.models.values()])
        self.weights_ = self._find_weights(predictions, y_validation, metric, n_random_weights, seed)
        return self

    def predict_proba(self, X):
        predictions = np.column_stack([predict_positive_proba(model, X) for model in self.models.values()])
        positive = np.clip(predictions.dot(self.weights_), 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])

    def _find_weights(self, predictions: np.ndarray, y_true, metric: str, n_random_weights: int, seed: int) -> np.ndarray:
        optimized = self._optimize_weights(predictions, y_true, metric)
        rng = np.random.default_rng(seed)
        n_models = predictions.shape[1]
        candidates = [optimized, np.ones(n_models) / n_models]
        candidates.extend(np.eye(n_models))
        candidates.extend(rng.dirichlet(np.ones(n_models), size=max(0, n_random_weights)))
        best_score = -np.inf
        best_weights = candidates[0]
        for weights in candidates:
            proba = predictions.dot(weights)
            score = roc_auc_score(y_true, proba) if metric == "roc_auc" else average_precision_score(y_true, proba)
            if score > best_score:
                best_score = score
                best_weights = weights
        self.validation_score_ = float(best_score)
        return np.asarray(best_weights, dtype=float)

    def _optimize_weights(self, predictions: np.ndarray, y_true, metric: str) -> np.ndarray:
        n_models = predictions.shape[1]
        initial = np.ones(n_models) / n_models
        try:
            from scipy.optimize import minimize
        except ImportError:
            return initial

        def objective(weights):
            weights = np.asarray(weights, dtype=float)
            proba = np.clip(predictions.dot(weights), 0.0, 1.0)
            score = roc_auc_score(y_true, proba) if metric == "roc_auc" else average_precision_score(y_true, proba)
            return -float(score)

        starts = [initial, *np.eye(n_models)]
        best = initial
        best_value = objective(initial)
        constraints = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}
        bounds = [(0.0, 1.0)] * n_models
        for start in starts:
            result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 200, "ftol": 1e-8})
            if result.success and float(result.fun) < best_value:
                best = np.asarray(result.x, dtype=float)
                best_value = float(result.fun)
        total = float(best.sum())
        return best / total if total > 0 else initial


class RankAverageProbabilityEnsemble:
    def __init__(self, models: dict[str, object]):
        self.models = models

    def fit(self, X_validation, y_validation, metric: str = "roc_auc", seed: int = 42):
        self.model_names_ = list(self.models.keys())
        predictions = np.column_stack([predict_positive_proba(model, X_validation) for model in self.models.values()])
        positive = self._rank_average(predictions)
        self.validation_score_ = float(roc_auc_score(y_validation, positive) if metric == "roc_auc" else average_precision_score(y_validation, positive))
        return self

    def predict_proba(self, X):
        predictions = np.column_stack([predict_positive_proba(model, X) for model in self.models.values()])
        positive = self._rank_average(predictions)
        return np.column_stack([1.0 - positive, positive])

    def _rank_average(self, predictions: np.ndarray) -> np.ndarray:
        ranks = pd.DataFrame(predictions).rank(method="average", pct=True).to_numpy(dtype=float)
        return np.clip(ranks.mean(axis=1), 0.0, 1.0)


class OOFLogisticStackingClassifier:
    def __init__(
        self,
        model_names: list[str],
        quick: bool = False,
        seed: int = 42,
        n_splits: int = 5,
    ) -> None:
        self.model_names = model_names
        self.quick = quick
        self.seed = seed
        self.n_splits = n_splits

    def fit(self, X: pd.DataFrame, y: pd.Series):
        y_series = pd.Series(y).astype(int)
        actual_splits = min(self.n_splits, int(y_series.value_counts().min()))
        if actual_splits < 2:
            raise ValueError("OOF stacker requires at least two positive and negative examples.")
        cv = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=self.seed)
        self.feature_names_in_ = list(X.columns)
        self.model_names_ = list(self.model_names)
        oof = np.zeros((len(X), len(self.model_names_)), dtype=float)

        for model_idx, model_name in enumerate(self.model_names_):
            log(f"stack: OOF base model={model_name} folds={actual_splits}")
            for fold, (fit_idx, score_idx) in enumerate(cv.split(X, y_series), start=1):
                model = build_model(model_name, X.iloc[fit_idx], y_series.iloc[fit_idx], quick=self.quick, seed=self.seed + fold)
                model.fit(X.iloc[fit_idx], y_series.iloc[fit_idx])
                oof[score_idx, model_idx] = predict_positive_proba(model, X.iloc[score_idx])
                log(f"stack: {model_name} fold {fold}/{actual_splits} complete")

        self.meta_model_ = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
        self.meta_model_.fit(oof, y_series)
        self.base_models_ = {}
        for model_name in self.model_names_:
            model = build_model(model_name, X, y_series, quick=self.quick, seed=self.seed)
            model.fit(X, y_series)
            self.base_models_[model_name] = model
        self.classes_ = np.array([0, 1])
        self.oof_predictions_ = oof
        return self

    def predict_proba(self, X):
        X_checked = X[self.feature_names_in_]
        base_predictions = np.column_stack([predict_positive_proba(model, X_checked) for model in self.base_models_.values()])
        return self.meta_model_.predict_proba(base_predictions)

    def predict(self, X):
        return self.predict_proba(X)[:, 1] >= 0.5


class SeedAverageEnsemble:
    """Average predictions across models trained on different seeds."""

    def __init__(self, seed_predictions: dict[int, np.ndarray], seed_weights: np.ndarray | None = None):
        self.seed_predictions = seed_predictions
        self.seed_weights = seed_weights
        self.classes_ = np.array([0, 1])

    def fit(self, X_validation, y_validation, metric: str = "roc_auc"):
        predictions = np.column_stack(list(self.seed_predictions.values()))
        if self.seed_weights is None:
            self.seed_weights_ = self._optimize_weights(predictions, y_validation, metric)
        else:
            self.seed_weights_ = self.seed_weights
        self.validation_score_ = float(
            roc_auc_score(y_validation, predictions.dot(self.seed_weights_))
            if metric == "roc_auc"
            else average_precision_score(y_validation, predictions.dot(self.seed_weights_))
        )
        return self

    def predict_proba(self, X):
        # X is ignored; we store predictions directly
        predictions = np.column_stack(list(self.seed_predictions.values()))
        positive = np.clip(predictions.dot(self.seed_weights_), 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])

    def _optimize_weights(self, predictions: np.ndarray, y_true, metric: str) -> np.ndarray:
        n = predictions.shape[1]
        initial = np.ones(n) / n
        try:
            from scipy.optimize import minimize
        except ImportError:
            return initial

        def objective(weights):
            proba = np.clip(predictions.dot(weights), 0.0, 1.0)
            score = roc_auc_score(y_true, proba) if metric == "roc_auc" else average_precision_score(y_true, proba)
            return -float(score)

        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0)] * n
        result = minimize(objective, initial, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 200, "ftol": 1e-8})
        if result.success:
            total = float(result.x.sum())
            return result.x / total if total > 0 else initial
        return initial


class OOFLightGBMStackingClassifier:
    def __init__(
        self,
        model_names: list[str],
        quick: bool = False,
        seed: int = 42,
        n_splits: int = 5,
        passthrough_features: list[str] | None = None,
    ) -> None:
        self.model_names = model_names
        self.quick = quick
        self.seed = seed
        self.n_splits = n_splits
        self.passthrough_features = passthrough_features or []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("lightgbm is required for OOFLightGBMStackingClassifier.") from exc

        y_series = pd.Series(y).astype(int)
        actual_splits = min(self.n_splits, int(y_series.value_counts().min()))
        if actual_splits < 2:
            raise ValueError("OOF stacker requires at least two positive and negative examples.")
        cv = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=self.seed)
        self.feature_names_in_ = list(X.columns)
        self.model_names_ = list(self.model_names)
        self.passthrough_features_ = [col for col in self.passthrough_features if col in X.columns]
        
        oof = np.zeros((len(X), len(self.model_names_)), dtype=float)

        for model_idx, model_name in enumerate(self.model_names_):
            log(f"stack: OOF base model={model_name} folds={actual_splits}")
            for fold, (fit_idx, score_idx) in enumerate(cv.split(X, y_series), start=1):
                model = build_model(model_name, X.iloc[fit_idx], y_series.iloc[fit_idx], quick=self.quick, seed=self.seed + fold)
                model.fit(X.iloc[fit_idx], y_series.iloc[fit_idx])
                oof[score_idx, model_idx] = predict_positive_proba(model, X.iloc[score_idx])
                log(f"stack: {model_name} fold {fold}/{actual_splits} complete")

        meta_features = pd.DataFrame(oof, columns=[f"pred_{name}" for name in self.model_names_], index=X.index)
        if self.passthrough_features_:
            meta_features = pd.concat([meta_features, X[self.passthrough_features_].copy()], axis=1)

        for col in meta_features.select_dtypes(["object", "string"]).columns:
            meta_features[col] = meta_features[col].astype("category")

        self.meta_model_ = LGBMClassifier(
            n_estimators=100 if self.quick else 300,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.seed,
            n_jobs=-1,
            verbosity=-1,
        )
        
        self.meta_model_.fit(meta_features, y_series)
        self.base_models_ = {}
        for model_name in self.model_names_:
            model = build_model(model_name, X, y_series, quick=self.quick, seed=self.seed)
            model.fit(X, y_series)
            self.base_models_[model_name] = model
        self.classes_ = np.array([0, 1])
        self.oof_predictions_ = oof
        return self

    def predict_proba(self, X):
        X_checked = X[self.feature_names_in_]
        base_predictions = np.column_stack([predict_positive_proba(model, X_checked) for model in self.base_models_.values()])
        meta_features = pd.DataFrame(base_predictions, columns=[f"pred_{name}" for name in self.model_names_], index=X.index)
        if self.passthrough_features_:
            meta_features = pd.concat([meta_features, X_checked[self.passthrough_features_].copy()], axis=1)
        for col in meta_features.select_dtypes(["object", "string"]).columns:
            meta_features[col] = meta_features[col].astype("category")
        return self.meta_model_.predict_proba(meta_features)

    def predict(self, X):
        return self.predict_proba(X)[:, 1] >= 0.5
