from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/home-credit-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/home-credit-cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg", force=True)


def permutation_importance_table(
    model,
    X,
    y,
    scoring: str = "roc_auc",
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    result = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    names = list(X.columns) if hasattr(X, "columns") else [f"feature_{idx}" for idx in range(X.shape[1])]
    table = pd.DataFrame(
        {"feature": names, "importance_mean": result.importances_mean, "importance_std": result.importances_std}
    )
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def save_permutation_importance(model, X, y, path: str | Path, top_n: int = 50, scoring: str = "roc_auc") -> pd.DataFrame:
    table = permutation_importance_table(model, X, y, scoring=scoring).head(top_n)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def model_feature_importance_table(model, X_sample: pd.DataFrame) -> pd.DataFrame:
    if hasattr(model, "base_models_"):
        tables = []
        for model_name, base_model in model.base_models_.items():
            table = model_feature_importance_table(base_model, X_sample)
            if not table.empty:
                table["source_model"] = model_name
                tables.append(table)
        if tables:
            combined = pd.concat(tables, ignore_index=True)
            combined["importance"] = pd.to_numeric(combined["importance"], errors="coerce").fillna(0)
            grouped = combined.groupby("feature", as_index=False)["importance"].mean()
            return grouped.sort_values("importance", ascending=False).reset_index(drop=True)
    if hasattr(model, "models") and isinstance(model.models, dict):
        tables = []
        for model_name, base_model in model.models.items():
            table = model_feature_importance_table(base_model, X_sample)
            if not table.empty:
                table["source_model"] = model_name
                tables.append(table)
        if tables:
            combined = pd.concat(tables, ignore_index=True)
            combined["importance"] = pd.to_numeric(combined["importance"], errors="coerce").fillna(0)
            grouped = combined.groupby("feature", as_index=False)["importance"].mean()
            return grouped.sort_values("importance", ascending=False).reset_index(drop=True)
    if hasattr(model, "named_steps"):
        final_model = model.named_steps.get("model")
        if final_model is None:
            return pd.DataFrame(columns=["feature", "importance"])
        try:
            names = list(model.named_steps["preprocess"].get_feature_names_out())
        except Exception:
            names = [f"feature_{idx}" for idx in range(getattr(final_model, "n_features_in_", 0))]
    else:
        final_model = getattr(model, "model_", model)
        names = list(X_sample.columns)
    if hasattr(final_model, "feature_importances_"):
        importance = final_model.feature_importances_
    elif hasattr(final_model, "get_feature_importance"):
        importance = final_model.get_feature_importance()
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": names[: len(importance)], "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_shap_summary(
    model,
    X_sample: pd.DataFrame,
    csv_path: str | Path,
    plot_path: str | Path,
    sample_size: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    csv_path = Path(csv_path)
    plot_path = Path(plot_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    if sample_size <= 0:
        table = pd.DataFrame([{"status": "skipped", "reason": "sample_size_zero"}])
        table.to_csv(csv_path, index=False)
        return table
    sample = X_sample.sample(min(sample_size, len(X_sample)), random_state=seed).copy()
    try:
        table = _tree_shap_summary(model, sample, plot_path)
    except Exception as tree_exc:
        try:
            table = _generic_shap_summary(model, sample, plot_path, seed=seed)
        except Exception as generic_exc:
            table = pd.DataFrame(
                [
                    {
                        "status": "skipped",
                        "reason": f"{type(tree_exc).__name__}: {tree_exc}; fallback {type(generic_exc).__name__}: {generic_exc}",
                    }
                ]
            )
    table.to_csv(csv_path, index=False)
    return table


def _tree_shap_summary(model, X_sample: pd.DataFrame, plot_path: Path) -> pd.DataFrame:
    import matplotlib.pyplot as plt
    import shap

    if hasattr(model, "models") and isinstance(model.models, dict):
        first_model = next(iter(model.models.values()))
        return _tree_shap_summary(first_model, X_sample, plot_path)
    if hasattr(model, "base_models_") and isinstance(model.base_models_, dict):
        first_model = next(iter(model.base_models_.values()))
        return _tree_shap_summary(first_model, X_sample, plot_path)
    if hasattr(model, "named_steps"):
        raise ValueError("Pipeline models use generic SHAP fallback.")
    final_model = getattr(model, "model_", model)
    if not any(hasattr(final_model, attr) for attr in ["booster_", "get_booster", "get_feature_importance", "tree_count_"]):
        raise ValueError(f"{type(final_model).__name__} is not a supported tree model for fast SHAP.")
    prepared = model._prepare_features(X_sample) if hasattr(model, "_prepare_features") else X_sample.copy()
    # TreeExplainer can fail with native categorical columns; convert to codes
    for col in prepared.select_dtypes(include=["category", "string", "object"]).columns:
        prepared[col] = pd.Categorical(prepared[col].astype("string").fillna("__missing__")).codes
    explainer = shap.TreeExplainer(final_model)
    values = explainer.shap_values(prepared)
    values = _positive_class_shap_values(values)
    table = _shap_table(values, list(prepared.columns))
    shap.summary_plot(values, prepared, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close()
    return table


def _generic_shap_summary(model, X_sample: pd.DataFrame, plot_path: Path, seed: int = 42) -> pd.DataFrame:
    import matplotlib.pyplot as plt
    import shap

    from .evaluate import predict_positive_proba

    background = X_sample.sample(min(100, len(X_sample)), random_state=seed).copy()
    explain_sample = X_sample.sample(min(200, len(X_sample)), random_state=seed + 1).copy()
    columns = list(X_sample.columns)

    # Convert categoricals to numeric codes for SHAP compatibility
    for col in background.select_dtypes(include=["category", "string", "object"]).columns:
        background[col] = pd.Categorical(background[col].astype("string").fillna("__missing__")).codes
        explain_sample[col] = pd.Categorical(explain_sample[col].astype("string").fillna("__missing__")).codes

    def predict_fn(data):
        frame = pd.DataFrame(data, columns=columns) if not isinstance(data, pd.DataFrame) else data
        return predict_positive_proba(model, frame)

    explainer = shap.Explainer(predict_fn, background)
    explanation = explainer(explain_sample)
    values = getattr(explanation, "values", explanation)
    if values.ndim == 3:
        values = values[:, :, -1]
    table = _shap_table(values, columns)
    shap.summary_plot(values, explain_sample, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close()
    return table


def _positive_class_shap_values(values):
    if isinstance(values, list):
        return np.asarray(values[-1])
    values = np.asarray(values)
    if values.ndim == 3:
        return values[:, :, -1]
    return values


def _shap_table(values, feature_names: list[str]) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    importance = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame({"status": "ok", "feature": feature_names[: len(importance)], "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def local_error_examples(y_true, y_proba, threshold: float, ids=None, per_case: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": y_true, "predicted_probability": y_proba})
    frame["predicted"] = (frame["predicted_probability"] >= threshold).astype(int)
    if ids is not None:
        frame.insert(0, "SK_ID_CURR", ids)
    specs = {
        "true_positive": frame["actual"].eq(1) & frame["predicted"].eq(1),
        "false_positive": frame["actual"].eq(0) & frame["predicted"].eq(1),
        "false_negative": frame["actual"].eq(1) & frame["predicted"].eq(0),
        "true_negative": frame["actual"].eq(0) & frame["predicted"].eq(0),
    }
    rows = []
    for case_type, mask in specs.items():
        candidates = frame[mask]
        if candidates.empty:
            continue
        selected = candidates.sort_values("predicted_probability", ascending=case_type.endswith("negative")).head(per_case).copy()
        selected["case_type"] = case_type
        rows.append(selected)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
