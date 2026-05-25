from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_DIR, ID_COLUMN, REQUIRED_FILES, RESULTS_DIR
from .features_application import make_application_features
from .features_bureau import aggregate_bureau, aggregate_bureau_balance
from .features_credit_card import aggregate_credit_card_balance
from .features_installments import aggregate_installments_payments
from .features_pos_cash import aggregate_pos_cash_balance
from .features_previous import aggregate_previous_application
from .memory import load_cache, memory_usage_mb, save_cache
from .utils import ensure_directories, log, safe_divide


FEATURE_SETS = [
    "application_only",
    "application_plus_bureau",
    "application_plus_previous",
    "application_plus_installments",
    "application_plus_pos_cash",
    "application_plus_credit_card",
    "all_relational",
    "all_relational_selected",
]

FEATURE_CACHE_BASE_VERSION = "v6_slam_dunk_features"
FEATURE_CACHE_SOURCE_FILES = [
    "aggregate.py",
    "feature_matrix.py",
    "features_application.py",
    "features_bureau.py",
    "features_previous.py",
    "features_installments.py",
    "features_pos_cash.py",
    "features_credit_card.py",
]
FEATURE_CACHE_VERSION = FEATURE_CACHE_BASE_VERSION


def build_feature_matrix(
    application: pd.DataFrame,
    data_dir: str | Path,
    feature_set: str = "application_only",
    mode: str = "train",
    cache: bool = False,
    cache_name: str | None = None,
    chunksize: int = 500_000,
    verbose: bool = True,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}. Expected one of {FEATURE_SETS}.")
    if mode not in {"train", "scoring"}:
        raise ValueError("mode must be 'train' or 'scoring'.")

    data_dir = Path(data_dir)
    cache_path = RESULTS_DIR / "cache" / (cache_name or _safe_cache_name(feature_set, application, data_dir))
    if cache and not force_rebuild:
        cached = load_cache(cache_path)
        if cached is not None:
            if verbose:
                log(f"feature_matrix: loaded cached {feature_set} from {cache_path} rows={cached.shape[0]:,} columns={cached.shape[1]:,}")
            return cached
    elif cache and force_rebuild and verbose:
        log(f"feature_matrix: force rebuild requested; ignoring cache at {cache_path}")

    started = time.time()
    if verbose:
        log(f"feature_matrix: building {feature_set} mode={mode} for applications={len(application):,}")
    matrix = make_application_features(application)
    if verbose:
        log(f"feature_matrix: application features ready rows={matrix.shape[0]:,} columns={matrix.shape[1]:,}")
    ids = set(matrix[ID_COLUMN].astype("int64").tolist())
    aggregate_frames: list[pd.DataFrame] = []

    if feature_set in {"application_plus_bureau", "all_relational", "all_relational_selected"}:
        aggregate_frames.append(_build_aggregate("bureau", lambda: aggregate_bureau(data_dir / REQUIRED_FILES["bureau"], ids=ids, verbose=verbose), verbose))
        aggregate_frames.append(
            _build_aggregate(
                "bureau_balance",
                lambda: aggregate_bureau_balance(
                    data_dir / REQUIRED_FILES["bureau_balance"],
                    data_dir / REQUIRED_FILES["bureau"],
                    ids=ids,
                    chunksize=chunksize,
                    verbose=verbose,
                ),
                verbose,
            )
        )

    if feature_set in {"application_plus_previous", "all_relational", "all_relational_selected"}:
        aggregate_frames.append(_build_aggregate("previous_application", lambda: aggregate_previous_application(data_dir / REQUIRED_FILES["previous_application"], ids=ids, verbose=verbose), verbose))

    if feature_set in {"application_plus_installments", "all_relational", "all_relational_selected"}:
        aggregate_frames.append(
            _build_aggregate(
                "installments_payments",
                lambda: aggregate_installments_payments(data_dir / REQUIRED_FILES["installments_payments"], ids=ids, chunksize=chunksize, verbose=verbose),
                verbose,
            )
        )

    if feature_set in {"application_plus_pos_cash", "all_relational", "all_relational_selected"}:
        aggregate_frames.append(
            _build_aggregate(
                "pos_cash_balance",
                lambda: aggregate_pos_cash_balance(data_dir / REQUIRED_FILES["pos_cash_balance"], ids=ids, chunksize=chunksize, verbose=verbose),
                verbose,
            )
        )

    if feature_set in {"application_plus_credit_card", "all_relational", "all_relational_selected"}:
        aggregate_frames.append(
            _build_aggregate(
                "credit_card_balance",
                lambda: aggregate_credit_card_balance(data_dir / REQUIRED_FILES["credit_card_balance"], ids=ids, chunksize=chunksize, verbose=verbose),
                verbose,
            )
        )

    for aggregate_number, aggregate in enumerate(aggregate_frames, start=1):
        if not aggregate.empty:
            if verbose:
                log(f"feature_matrix: merging aggregate {aggregate_number}/{len(aggregate_frames)} rows={aggregate.shape[0]:,} columns={aggregate.shape[1]:,}")
            matrix = matrix.merge(aggregate, on=ID_COLUMN, how="left")
            if verbose:
                log(f"feature_matrix: matrix now rows={matrix.shape[0]:,} columns={matrix.shape[1]:,}")

    matrix = add_history_flags(matrix)
    matrix = add_cross_table_ratios(matrix)
    matrix = matrix.replace([np.inf, -np.inf], np.nan)

    if feature_set == "all_relational_selected":
        if verbose:
            log("feature_matrix: selecting stable columns")
        matrix = select_stable_columns(matrix)

    if cache:
        if verbose:
            log(f"feature_matrix: saving cache for {feature_set}")
        save_cache(matrix, cache_path)
    if verbose:
        log(f"feature_matrix: finished {feature_set} rows={matrix.shape[0]:,} columns={matrix.shape[1]:,} elapsed_seconds={time.time() - started:.1f}")
    return matrix


def _safe_cache_name(feature_set: str, application: pd.DataFrame, data_dir: Path) -> str:
    ids = pd.util.hash_pandas_object(application[ID_COLUMN].astype("int64"), index=False).to_numpy()
    digest = hashlib.sha1()
    digest.update(_feature_cache_version().encode("utf-8"))
    digest.update(str(data_dir.resolve()).encode("utf-8"))
    digest.update(str(len(application)).encode("utf-8"))
    digest.update(ids.tobytes())
    return f"{feature_set}_{len(application)}_{digest.hexdigest()[:12]}"


def _feature_cache_version() -> str:
    digest = hashlib.sha1()
    source_dir = Path(__file__).resolve().parent
    for filename in FEATURE_CACHE_SOURCE_FILES:
        path = source_dir / filename
        digest.update(filename.encode("utf-8"))
        if path.exists():
            digest.update(path.read_bytes())
    return f"{FEATURE_CACHE_BASE_VERSION}_{digest.hexdigest()[:12]}"


def _build_aggregate(name: str, builder, verbose: bool) -> pd.DataFrame:
    started = time.time()
    if verbose:
        log(f"feature_matrix: starting {name}")
    frame = builder()
    if verbose:
        log(f"feature_matrix: finished {name} rows={frame.shape[0]:,} columns={frame.shape[1]:,} elapsed_seconds={time.time() - started:.1f}")
    return frame


def add_history_flags(matrix: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "bureau_has_history": "bureau_row_count",
        "bb_has_history": "bb_row_count",
        "prev_has_history": "prev_row_count",
        "inst_has_history": "inst_row_count",
        "pos_has_history": "pos_row_count",
        "cc_has_history": "cc_row_count",
    }
    flags = {}
    for flag, count_col in mapping.items():
        flags[flag] = matrix[count_col].fillna(0).gt(0).astype(int) if count_col in matrix else 0
    flag_frame = pd.DataFrame(flags, index=matrix.index)
    without_existing = matrix.drop(columns=[col for col in flags if col in matrix.columns], errors="ignore")
    return pd.concat([without_existing, flag_frame], axis=1)


def add_cross_table_ratios(matrix: pd.DataFrame) -> pd.DataFrame:
    if "AMT_INCOME_TOTAL" in matrix:
        income = matrix["AMT_INCOME_TOTAL"]
        ratios = {
            "bureau_total_debt_to_income": "bureau_AMT_CREDIT_SUM_DEBT_sum",
            "bureau_active_debt_to_income": "bureau_active_AMT_CREDIT_SUM_DEBT_sum",
            "bureau_total_credit_to_income": "bureau_AMT_CREDIT_SUM_sum",
            "prev_total_credit_to_income": "prev_AMT_CREDIT_sum",
            "prev_total_application_to_income": "prev_AMT_APPLICATION_sum",
            "inst_total_payment_to_income": "inst_AMT_PAYMENT_sum",
            "inst_total_installment_to_income": "inst_AMT_INSTALMENT_sum",
            "cc_total_balance_to_income": "cc_AMT_BALANCE_sum",
            "cc_total_credit_limit_to_income": "cc_AMT_CREDIT_LIMIT_ACTUAL_sum",
            "cc_total_drawings_to_income": "cc_AMT_DRAWINGS_CURRENT_sum",
        }
        additions = {}
        for name, source in ratios.items():
            if source in matrix:
                additions[name] = safe_divide(matrix[source], income)
                
        # Delta / Velocity features comparing current app to history
        if "AMT_CREDIT" in matrix and "prev_AMT_CREDIT_mean" in matrix:
            additions["current_vs_prev_credit_mean_diff"] = pd.to_numeric(matrix["AMT_CREDIT"], errors="coerce") - pd.to_numeric(matrix["prev_AMT_CREDIT_mean"], errors="coerce")
            additions["current_vs_prev_credit_mean_ratio"] = safe_divide(matrix["AMT_CREDIT"], matrix["prev_AMT_CREDIT_mean"])
        if "AMT_ANNUITY" in matrix and "prev_AMT_ANNUITY_mean" in matrix:
            additions["current_vs_prev_annuity_mean_diff"] = pd.to_numeric(matrix["AMT_ANNUITY"], errors="coerce") - pd.to_numeric(matrix["prev_AMT_ANNUITY_mean"], errors="coerce")
            additions["current_vs_prev_annuity_mean_ratio"] = safe_divide(matrix["AMT_ANNUITY"], matrix["prev_AMT_ANNUITY_mean"])
        if "AMT_GOODS_PRICE" in matrix and "prev_AMT_GOODS_PRICE_mean" in matrix:
            additions["current_vs_prev_goods_mean_diff"] = pd.to_numeric(matrix["AMT_GOODS_PRICE"], errors="coerce") - pd.to_numeric(matrix["prev_AMT_GOODS_PRICE_mean"], errors="coerce")
            
        if "bureau_AMT_CREDIT_SUM_DEBT_sum" in matrix and "prev_AMT_CREDIT_sum" in matrix:
            additions["bureau_debt_to_prev_credit"] = safe_divide(matrix["bureau_AMT_CREDIT_SUM_DEBT_sum"], matrix["prev_AMT_CREDIT_sum"])
    if "inst_AMT_PAYMENT_sum" in matrix and "AMT_ANNUITY" in matrix:
        additions["inst_payment_to_current_annuity"] = safe_divide(matrix["inst_AMT_PAYMENT_sum"], matrix["AMT_ANNUITY"])
    burden_parts = []
    for source in ["AMT_ANNUITY", "bureau_AMT_ANNUITY_mean", "cc_AMT_INST_MIN_REGULARITY_mean"]:
        if source in matrix:
            burden_parts.append(pd.to_numeric(matrix[source], errors="coerce").fillna(0.0))
    if burden_parts:
        total_monthly_burden = sum(burden_parts)
        additions["total_monthly_burden"] = total_monthly_burden
        additions["debt_service_ratio"] = safe_divide(total_monthly_burden, income)
    exposure_parts = []
    for source in ["AMT_CREDIT", "bureau_AMT_CREDIT_SUM_sum", "prev_AMT_CREDIT_sum", "cc_AMT_BALANCE_sum"]:
        if source in matrix:
            exposure_parts.append(pd.to_numeric(matrix[source], errors="coerce").fillna(0.0))
    if exposure_parts:
        total_exposure = sum(exposure_parts)
        additions["total_exposure"] = total_exposure
        additions["total_exposure_to_income"] = safe_divide(total_exposure, income)
    if not additions:
        return matrix
    return pd.concat([matrix, pd.DataFrame(additions, index=matrix.index)], axis=1)


def select_stable_columns(matrix: pd.DataFrame, max_missing_rate: float = 0.98) -> pd.DataFrame:
    keep = [ID_COLUMN]
    for col in matrix.columns:
        if col == ID_COLUMN:
            continue
        missing_rate = float(matrix[col].isna().mean())
        if missing_rate <= max_missing_rate:
            keep.append(col)
    return matrix[keep]


def matrix_summaries(matrix: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shape = pd.DataFrame(
        [
            {
                "feature_set": feature_set,
                "rows": int(matrix.shape[0]),
                "columns": int(matrix.shape[1]),
                "memory_mb": memory_usage_mb(matrix),
                "duplicate_sk_id_curr": int(matrix[ID_COLUMN].duplicated().sum()),
            }
        ]
    )
    missing = (
        matrix.isna()
        .mean()
        .rename("missing_rate")
        .reset_index()
        .rename(columns={"index": "feature"})
        .sort_values("missing_rate", ascending=False)
    )
    groups = []
    for prefix in ["bureau_", "bb_", "prev_", "inst_", "pos_", "cc_"]:
        groups.append({"feature_group": prefix.rstrip("_"), "feature_count": int(sum(col.startswith(prefix) for col in matrix.columns))})
    groups.append({"feature_group": "application", "feature_count": int(sum(not col.startswith(("bureau_", "bb_", "prev_", "inst_", "pos_", "cc_")) for col in matrix.columns))})
    return shape, missing, pd.DataFrame(groups)


def save_matrix_summaries(matrix: pd.DataFrame, feature_set: str, results_dir: str | Path = RESULTS_DIR) -> None:
    results_dir = Path(results_dir)
    ensure_directories(results_dir)
    shape, missing, groups = matrix_summaries(matrix, feature_set)
    shape.to_csv(results_dir / "feature_matrix_shapes.csv", index=False)
    missing.to_csv(results_dir / "missingness_summary.csv", index=False)
    groups.to_csv(results_dir / "feature_group_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Home Credit feature matrix.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="application_only")
    parser.add_argument("--mode", choices=["train", "scoring"], default="train")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_path = args.data_dir / REQUIRED_FILES["application_train"]
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run `python3 -m home_credit_project.src.data --data-dir {args.data_dir}` for setup details.")
    application = pd.read_csv(train_path)
    if args.sample_rows:
        application = application.head(args.sample_rows)
    matrix = build_feature_matrix(
        application,
        args.data_dir,
        args.feature_set,
        mode=args.mode,
        cache=args.cache,
        chunksize=args.chunksize,
        verbose=not args.quiet,
        force_rebuild=args.force_rebuild,
    )
    save_matrix_summaries(matrix, args.feature_set)
    print(f"Built {args.feature_set}: rows={matrix.shape[0]} columns={matrix.shape[1]}")
    print(f"Duplicate {ID_COLUMN}: {int(matrix[ID_COLUMN].duplicated().sum())}")


if __name__ == "__main__":
    main()
