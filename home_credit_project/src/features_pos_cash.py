from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import chunked_category_counts, chunked_numeric_summary, chunked_unique_count, latest_values_by_group, left_join, max_consecutive_true_by_group
from .config import ID_COLUMN
from .utils import log, safe_divide


def aggregate_pos_cash_balance(path: str | Path, ids: set[int] | None = None, chunksize: int = 500_000, verbose: bool = True) -> pd.DataFrame:
    def derive(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.copy()
        chunk["pos_delinquent"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").gt(0).astype(int)
        chunk["pos_delinquent_def"] = pd.to_numeric(chunk["SK_DPD_DEF"], errors="coerce").gt(0).astype(int)
        chunk["pos_severe_dpd"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").ge(3).astype(int)
        chunk["pos_remaining_installment_ratio"] = safe_divide(chunk["CNT_INSTALMENT_FUTURE"], chunk["CNT_INSTALMENT"])
        active = chunk["NAME_CONTRACT_STATUS"].eq("Active") if "NAME_CONTRACT_STATUS" in chunk else pd.Series(False, index=chunk.index)
        completed = chunk["NAME_CONTRACT_STATUS"].eq("Completed") if "NAME_CONTRACT_STATUS" in chunk else pd.Series(False, index=chunk.index)
        chunk["pos_active_flag"] = active.astype(int)
        chunk["pos_completed_status_flag"] = completed.astype(int)
        chunk["pos_completed_installments_flag"] = pd.to_numeric(chunk["CNT_INSTALMENT_FUTURE"], errors="coerce").eq(0).astype(int)
        decay_weight = np.exp(pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").clip(upper=0).fillna(-120) / 12.0)
        chunk["pos_recency_weight"] = decay_weight
        for name in ["SK_DPD", "SK_DPD_DEF", "pos_delinquent", "pos_delinquent_def", "pos_severe_dpd", "CNT_INSTALMENT_FUTURE", "pos_remaining_installment_ratio"]:
            numeric = pd.to_numeric(chunk[name], errors="coerce")
            chunk[f"pos_active_{name}"] = numeric.where(active)
            chunk[f"pos_completed_{name}"] = numeric.where(completed)
            chunk[f"pos_weighted_{name}"] = numeric * decay_weight
        recent_12 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-12)
        recent_24 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-24)
        for name in ["SK_DPD", "SK_DPD_DEF", "pos_delinquent", "pos_delinquent_def", "pos_severe_dpd", "CNT_INSTALMENT_FUTURE", "pos_remaining_installment_ratio"]:
            chunk[f"pos_recent_12_{name}"] = pd.to_numeric(chunk[name], errors="coerce").where(recent_12)
            chunk[f"pos_recent_24_{name}"] = pd.to_numeric(chunk[name], errors="coerce").where(recent_24)
        return chunk

    numeric_cols = [
        "MONTHS_BALANCE",
        "CNT_INSTALMENT",
        "CNT_INSTALMENT_FUTURE",
        "SK_DPD",
        "SK_DPD_DEF",
        "pos_delinquent",
        "pos_delinquent_def",
        "pos_severe_dpd",
        "pos_remaining_installment_ratio",
        "pos_active_flag",
        "pos_completed_status_flag",
        "pos_completed_installments_flag",
        "pos_recency_weight",
        "pos_weighted_SK_DPD",
        "pos_weighted_SK_DPD_DEF",
        "pos_weighted_pos_delinquent",
        "pos_weighted_pos_delinquent_def",
        "pos_weighted_pos_severe_dpd",
        "pos_weighted_CNT_INSTALMENT_FUTURE",
        "pos_weighted_pos_remaining_installment_ratio",
        "pos_recent_12_SK_DPD",
        "pos_recent_12_SK_DPD_DEF",
        "pos_recent_12_pos_delinquent",
        "pos_recent_12_pos_delinquent_def",
        "pos_recent_12_pos_severe_dpd",
        "pos_recent_12_CNT_INSTALMENT_FUTURE",
        "pos_recent_12_pos_remaining_installment_ratio",
        "pos_recent_24_SK_DPD",
        "pos_recent_24_SK_DPD_DEF",
        "pos_recent_24_pos_delinquent",
        "pos_recent_24_pos_delinquent_def",
        "pos_recent_24_pos_severe_dpd",
        "pos_recent_24_CNT_INSTALMENT_FUTURE",
        "pos_recent_24_pos_remaining_installment_ratio",
        "pos_active_SK_DPD",
        "pos_active_SK_DPD_DEF",
        "pos_active_pos_delinquent",
        "pos_active_pos_delinquent_def",
        "pos_active_pos_severe_dpd",
        "pos_active_CNT_INSTALMENT_FUTURE",
        "pos_active_pos_remaining_installment_ratio",
        "pos_completed_SK_DPD",
        "pos_completed_SK_DPD_DEF",
        "pos_completed_pos_delinquent",
        "pos_completed_pos_delinquent_def",
        "pos_completed_pos_severe_dpd",
        "pos_completed_CNT_INSTALMENT_FUTURE",
        "pos_completed_pos_remaining_installment_ratio",
    ]
    if verbose:
        log("pos_cash: starting numeric aggregation")
    out = chunked_numeric_summary(path, ID_COLUMN, numeric_cols, "pos", ids=ids, chunksize=chunksize, derive=derive, verbose=verbose, label="pos_cash")
    latest_and_streak = _latest_and_streak_features(path, ids=ids, chunksize=chunksize, verbose=verbose)
    out = left_join(out, latest_and_streak)
    if "pos_MONTHS_BALANCE_max" in out:
        out["pos_months_since_last_balance"] = -out["pos_MONTHS_BALANCE_max"]
    if "pos_pos_completed_status_flag_sum" in out:
        out["pos_completed_count"] = out["pos_pos_completed_status_flag_sum"]
    if "pos_pos_active_flag_sum" in out:
        out["pos_active_count"] = out["pos_pos_active_flag_sum"]
    if {"pos_completed_count", "pos_row_count"}.issubset(out.columns):
        out["pos_completed_ratio"] = safe_divide(out["pos_completed_count"], out["pos_row_count"])
    if {"pos_pos_recent_12_SK_DPD_mean", "pos_SK_DPD_mean"}.issubset(out.columns):
        out["pos_dpd_trend_recent12_vs_all"] = out["pos_pos_recent_12_SK_DPD_mean"] - out["pos_SK_DPD_mean"]
    if {"pos_pos_recent_12_pos_remaining_installment_ratio_mean", "pos_pos_remaining_installment_ratio_mean"}.issubset(out.columns):
        out["pos_remaining_installment_trend_recent12_vs_all"] = out["pos_pos_recent_12_pos_remaining_installment_ratio_mean"] - out["pos_pos_remaining_installment_ratio_mean"]
    if verbose:
        log("pos_cash: starting contract-status aggregation")
    counts = chunked_category_counts(path, ID_COLUMN, "NAME_CONTRACT_STATUS", "pos", ids=ids, chunksize=chunksize, verbose=verbose, label="pos_cash_status")
    out = left_join(out, counts)
    unique_contracts = chunked_unique_count(path, ID_COLUMN, "SK_ID_PREV", "pos_unique_prev_contracts", ids=ids, chunksize=chunksize, verbose=verbose, label="pos_cash_unique_prev")
    return left_join(out, unique_contracts)


def _latest_and_streak_features(path: str | Path, ids: set[int] | None = None, chunksize: int = 500_000, verbose: bool = True) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, usecols=lambda col: col in {ID_COLUMN, "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE"}, chunksize=chunksize):
        if ids is not None:
            chunk = chunk[chunk[ID_COLUMN].isin(ids)]
        if chunk.empty:
            continue
        chunk = chunk.copy()
        chunk["pos_delinquent"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").gt(0).astype(int)
        chunk["pos_delinquent_def"] = pd.to_numeric(chunk["SK_DPD_DEF"], errors="coerce").gt(0).astype(int)
        chunk["pos_severe_dpd"] = pd.to_numeric(chunk["SK_DPD"], errors="coerce").ge(3).astype(int)
        parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=[ID_COLUMN])
    frame = pd.concat(parts, ignore_index=True)
    out = latest_values_by_group(frame, ID_COLUMN, "MONTHS_BALANCE", ["SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE", "pos_delinquent", "pos_delinquent_def", "pos_severe_dpd"], "pos")
    out = left_join(out, max_consecutive_true_by_group(frame, ID_COLUMN, "MONTHS_BALANCE", "pos_delinquent", "pos_consecutive_late_max"))
    out = left_join(out, max_consecutive_true_by_group(frame, ID_COLUMN, "MONTHS_BALANCE", "pos_severe_dpd", "pos_consecutive_severe_dpd_max"))
    if verbose:
        log(f"pos_cash: latest/streak features complete rows={len(out):,}")
    return out
