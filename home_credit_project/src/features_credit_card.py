from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import chunked_category_counts, chunked_numeric_summary, chunked_unique_count, latest_values_by_group, left_join, max_consecutive_true_by_group
from .config import ID_COLUMN
from .utils import log, safe_divide


def aggregate_credit_card_balance(path: str | Path, ids: set[int] | None = None, chunksize: int = 500_000, verbose: bool = True) -> pd.DataFrame:
    def derive(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.copy()
        derived = {
            "cc_balance_to_limit": safe_divide(chunk["AMT_BALANCE"], chunk["AMT_CREDIT_LIMIT_ACTUAL"]),
            "cc_payment_to_minimum": safe_divide(chunk["AMT_PAYMENT_CURRENT"], chunk["AMT_INST_MIN_REGULARITY"]),
            "cc_payment_to_balance": safe_divide(chunk["AMT_PAYMENT_TOTAL_CURRENT"], chunk["AMT_BALANCE"]),
            "cc_delinquent": pd.to_numeric(chunk["SK_DPD"], errors="coerce").gt(0).astype(int),
            "cc_delinquent_def": pd.to_numeric(chunk["SK_DPD_DEF"], errors="coerce").gt(0).astype(int),
            "cc_severe_dpd": pd.to_numeric(chunk["SK_DPD"], errors="coerce").ge(3).astype(int),
            "cc_min_payment_shortfall": pd.to_numeric(chunk["AMT_INST_MIN_REGULARITY"], errors="coerce")
            - pd.to_numeric(chunk["AMT_PAYMENT_CURRENT"], errors="coerce"),
            "cc_drawings_to_limit": safe_divide(chunk["AMT_DRAWINGS_CURRENT"], chunk["AMT_CREDIT_LIMIT_ACTUAL"]),
            "cc_has_drawing": pd.to_numeric(chunk["AMT_DRAWINGS_CURRENT"], errors="coerce").gt(0).astype(int),
        }
        derived["cc_drawing_month"] = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").where(derived["cc_has_drawing"].eq(1))
        active = chunk["NAME_CONTRACT_STATUS"].eq("Active") if "NAME_CONTRACT_STATUS" in chunk else pd.Series(False, index=chunk.index)
        completed = chunk["NAME_CONTRACT_STATUS"].eq("Completed") if "NAME_CONTRACT_STATUS" in chunk else pd.Series(False, index=chunk.index)
        decay_weight = np.exp(pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").clip(upper=0).fillna(-120) / 12.0)
        derived["cc_recency_weight"] = decay_weight

        def numeric_series(name: str) -> pd.Series:
            source = derived[name] if name in derived else chunk[name]
            return pd.Series(pd.to_numeric(source, errors="coerce"), index=chunk.index)

        for name in [
            "AMT_BALANCE",
            "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_CURRENT",
            "AMT_PAYMENT_CURRENT",
            "SK_DPD",
            "SK_DPD_DEF",
            "cc_balance_to_limit",
            "cc_payment_to_minimum",
            "cc_payment_to_balance",
            "cc_delinquent",
            "cc_delinquent_def",
            "cc_severe_dpd",
            "cc_min_payment_shortfall",
            "cc_drawings_to_limit",
            "cc_has_drawing",
        ]:
            numeric = numeric_series(name)
            derived[f"cc_active_{name}"] = numeric.where(active)
            derived[f"cc_completed_{name}"] = numeric.where(completed)
            derived[f"cc_weighted_{name}"] = numeric * decay_weight
        recent_6 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-6)
        recent_12 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-12)
        recent_24 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-24)
        for name in [
            "AMT_BALANCE",
            "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_CURRENT",
            "AMT_PAYMENT_CURRENT",
            "SK_DPD",
            "SK_DPD_DEF",
            "cc_balance_to_limit",
            "cc_payment_to_minimum",
            "cc_payment_to_balance",
            "cc_delinquent",
            "cc_delinquent_def",
            "cc_severe_dpd",
            "cc_min_payment_shortfall",
            "cc_drawings_to_limit",
            "cc_has_drawing",
        ]:
            numeric = numeric_series(name)
            derived[f"cc_recent_6_{name}"] = numeric.where(recent_6)
            derived[f"cc_recent_12_{name}"] = numeric.where(recent_12)
            derived[f"cc_recent_24_{name}"] = numeric.where(recent_24)
        return pd.concat([chunk, pd.DataFrame(derived, index=chunk.index)], axis=1)

    numeric_cols = [
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT",
        "AMT_DRAWINGS_OTHER_CURRENT",
        "AMT_DRAWINGS_POS_CURRENT",
        "AMT_INST_MIN_REGULARITY",
        "AMT_PAYMENT_CURRENT",
        "AMT_PAYMENT_TOTAL_CURRENT",
        "AMT_RECEIVABLE_PRINCIPAL",
        "AMT_RECIVABLE",
        "AMT_TOTAL_RECEIVABLE",
        "CNT_DRAWINGS_ATM_CURRENT",
        "CNT_DRAWINGS_CURRENT",
        "CNT_DRAWINGS_OTHER_CURRENT",
        "CNT_DRAWINGS_POS_CURRENT",
        "CNT_INSTALMENT_MATURE_CUM",
        "SK_DPD",
        "SK_DPD_DEF",
        "cc_balance_to_limit",
        "cc_payment_to_minimum",
        "cc_payment_to_balance",
        "cc_delinquent",
        "cc_delinquent_def",
        "cc_severe_dpd",
        "cc_min_payment_shortfall",
        "cc_drawings_to_limit",
        "cc_has_drawing",
        "cc_drawing_month",
        "cc_recency_weight",
        "cc_weighted_AMT_BALANCE",
        "cc_weighted_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_weighted_AMT_DRAWINGS_CURRENT",
        "cc_weighted_AMT_PAYMENT_CURRENT",
        "cc_weighted_SK_DPD",
        "cc_weighted_SK_DPD_DEF",
        "cc_weighted_cc_balance_to_limit",
        "cc_weighted_cc_payment_to_minimum",
        "cc_weighted_cc_payment_to_balance",
        "cc_weighted_cc_delinquent",
        "cc_weighted_cc_delinquent_def",
        "cc_weighted_cc_severe_dpd",
        "cc_weighted_cc_min_payment_shortfall",
        "cc_weighted_cc_drawings_to_limit",
        "cc_weighted_cc_has_drawing",
        "cc_recent_6_AMT_BALANCE",
        "cc_recent_6_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_recent_6_AMT_DRAWINGS_CURRENT",
        "cc_recent_6_AMT_PAYMENT_CURRENT",
        "cc_recent_6_SK_DPD",
        "cc_recent_6_SK_DPD_DEF",
        "cc_recent_6_cc_balance_to_limit",
        "cc_recent_6_cc_payment_to_minimum",
        "cc_recent_6_cc_payment_to_balance",
        "cc_recent_6_cc_delinquent",
        "cc_recent_6_cc_delinquent_def",
        "cc_recent_6_cc_severe_dpd",
        "cc_recent_6_cc_min_payment_shortfall",
        "cc_recent_6_cc_drawings_to_limit",
        "cc_recent_6_cc_has_drawing",
        "cc_recent_12_AMT_BALANCE",
        "cc_recent_12_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_recent_12_AMT_DRAWINGS_CURRENT",
        "cc_recent_12_AMT_PAYMENT_CURRENT",
        "cc_recent_12_SK_DPD",
        "cc_recent_12_SK_DPD_DEF",
        "cc_recent_12_cc_balance_to_limit",
        "cc_recent_12_cc_payment_to_minimum",
        "cc_recent_12_cc_payment_to_balance",
        "cc_recent_12_cc_delinquent",
        "cc_recent_12_cc_delinquent_def",
        "cc_recent_12_cc_severe_dpd",
        "cc_recent_12_cc_min_payment_shortfall",
        "cc_recent_12_cc_drawings_to_limit",
        "cc_recent_12_cc_has_drawing",
        "cc_recent_24_AMT_BALANCE",
        "cc_recent_24_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_recent_24_AMT_DRAWINGS_CURRENT",
        "cc_recent_24_AMT_PAYMENT_CURRENT",
        "cc_recent_24_SK_DPD",
        "cc_recent_24_SK_DPD_DEF",
        "cc_recent_24_cc_balance_to_limit",
        "cc_recent_24_cc_payment_to_minimum",
        "cc_recent_24_cc_payment_to_balance",
        "cc_recent_24_cc_delinquent",
        "cc_recent_24_cc_delinquent_def",
        "cc_recent_24_cc_severe_dpd",
        "cc_recent_24_cc_min_payment_shortfall",
        "cc_recent_24_cc_drawings_to_limit",
        "cc_recent_24_cc_has_drawing",
        "cc_active_AMT_BALANCE",
        "cc_active_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_active_AMT_DRAWINGS_CURRENT",
        "cc_active_AMT_PAYMENT_CURRENT",
        "cc_active_SK_DPD",
        "cc_active_SK_DPD_DEF",
        "cc_active_cc_balance_to_limit",
        "cc_active_cc_payment_to_minimum",
        "cc_active_cc_payment_to_balance",
        "cc_active_cc_delinquent",
        "cc_active_cc_delinquent_def",
        "cc_active_cc_severe_dpd",
        "cc_active_cc_min_payment_shortfall",
        "cc_active_cc_drawings_to_limit",
        "cc_active_cc_has_drawing",
        "cc_completed_AMT_BALANCE",
        "cc_completed_AMT_CREDIT_LIMIT_ACTUAL",
        "cc_completed_AMT_DRAWINGS_CURRENT",
        "cc_completed_AMT_PAYMENT_CURRENT",
        "cc_completed_SK_DPD",
        "cc_completed_SK_DPD_DEF",
        "cc_completed_cc_balance_to_limit",
        "cc_completed_cc_payment_to_minimum",
        "cc_completed_cc_payment_to_balance",
        "cc_completed_cc_delinquent",
        "cc_completed_cc_delinquent_def",
        "cc_completed_cc_severe_dpd",
        "cc_completed_cc_min_payment_shortfall",
        "cc_completed_cc_drawings_to_limit",
        "cc_completed_cc_has_drawing",
    ]
    if verbose:
        log("credit_card: starting numeric aggregation")
    out = chunked_numeric_summary(path, ID_COLUMN, numeric_cols, "cc", ids=ids, chunksize=chunksize, derive=derive, verbose=verbose, label="credit_card")
    latest_and_streak = _latest_and_streak_features(path, ids=ids, chunksize=chunksize, verbose=verbose)
    out = left_join(out, latest_and_streak)
    if "cc_MONTHS_BALANCE_max" in out:
        out["cc_months_since_last_balance"] = -out["cc_MONTHS_BALANCE_max"]
    if "cc_cc_drawing_month_max" in out:
        out["cc_months_since_last_drawing"] = -out["cc_cc_drawing_month_max"]
    if "cc_cc_delinquent_sum" in out:
        out["cc_delinquent_count"] = out["cc_cc_delinquent_sum"]
    if "cc_cc_delinquent_def_sum" in out:
        out["cc_delinquent_def_count"] = out["cc_cc_delinquent_def_sum"]
    trend_pairs = {
        "cc_balance_trend_recent12_vs_all": ("cc_cc_recent_12_AMT_BALANCE_mean", "cc_AMT_BALANCE_mean"),
        "cc_utilization_trend_recent12_vs_all": ("cc_cc_recent_12_cc_balance_to_limit_mean", "cc_cc_balance_to_limit_mean"),
        "cc_payment_trend_recent12_vs_all": ("cc_cc_recent_12_AMT_PAYMENT_CURRENT_mean", "cc_AMT_PAYMENT_CURRENT_mean"),
        "cc_drawings_trend_recent12_vs_all": ("cc_cc_recent_12_AMT_DRAWINGS_CURRENT_mean", "cc_AMT_DRAWINGS_CURRENT_mean"),
        "cc_dpd_trend_recent12_vs_all": ("cc_cc_recent_12_SK_DPD_mean", "cc_SK_DPD_mean"),
        "cc_credit_limit_trend_recent12_vs_all": ("cc_cc_recent_12_AMT_CREDIT_LIMIT_ACTUAL_mean", "cc_AMT_CREDIT_LIMIT_ACTUAL_mean"),
    }
    for name, (recent_col, base_col) in trend_pairs.items():
        if {recent_col, base_col}.issubset(out.columns):
            out[name] = out[recent_col] - out[base_col]
    # Max utilization is a key risk signal
    if "cc_cc_balance_to_limit_max" in out:
        out["cc_utilization_max"] = out["cc_cc_balance_to_limit_max"]
    # Count of months with minimum payment shortfall
    if "cc_cc_min_payment_shortfall_sum" in out:
        out["cc_min_payment_shortfall_count"] = out["cc_cc_min_payment_shortfall_sum"]
    if verbose:
        log("credit_card: starting contract-status aggregation")
    counts = chunked_category_counts(path, ID_COLUMN, "NAME_CONTRACT_STATUS", "cc", ids=ids, chunksize=chunksize, verbose=verbose, label="credit_card_status")
    out = left_join(out, counts)
    unique_cards = chunked_unique_count(path, ID_COLUMN, "SK_ID_PREV", "cc_unique_credit_cards", ids=ids, chunksize=chunksize, verbose=verbose, label="credit_card_unique_prev")
    return left_join(out, unique_cards)


def _latest_and_streak_features(path: str | Path, ids: set[int] | None = None, chunksize: int = 500_000, verbose: bool = True) -> pd.DataFrame:
    parts = []
    keep_cols = {ID_COLUMN, "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT"}
    for chunk in pd.read_csv(path, usecols=lambda col: col in keep_cols, chunksize=chunksize):
        if ids is not None:
            chunk = chunk[chunk[ID_COLUMN].isin(ids)]
        if chunk.empty:
            continue
        chunk = chunk.copy()
        chunk["cc_balance_to_limit"] = safe_divide(chunk["AMT_BALANCE"], chunk["AMT_CREDIT_LIMIT_ACTUAL"])
        chunk["cc_drawings_to_limit"] = safe_divide(chunk["AMT_DRAWINGS_CURRENT"], chunk["AMT_CREDIT_LIMIT_ACTUAL"])
        chunk["cc_delinquent"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").gt(0).astype(int)
        chunk["cc_delinquent_def"] = pd.to_numeric(chunk["SK_DPD_DEF"], errors="coerce").gt(0).astype(int)
        chunk["cc_severe_dpd"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").ge(3).astype(int)
        parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=[ID_COLUMN])
    frame = pd.concat(parts, ignore_index=True)
    out = latest_values_by_group(
        frame,
        ID_COLUMN,
        "MONTHS_BALANCE",
        ["SK_DPD", "SK_DPD_DEF", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT", "cc_balance_to_limit", "cc_drawings_to_limit", "cc_delinquent", "cc_delinquent_def", "cc_severe_dpd"],
        "cc",
    )
    out = left_join(out, max_consecutive_true_by_group(frame, ID_COLUMN, "MONTHS_BALANCE", "cc_delinquent", "cc_consecutive_late_max"))
    out = left_join(out, max_consecutive_true_by_group(frame, ID_COLUMN, "MONTHS_BALANCE", "cc_severe_dpd", "cc_consecutive_severe_dpd_max"))
    if verbose:
        log(f"credit_card: latest/streak features complete rows={len(out):,}")
    return out
