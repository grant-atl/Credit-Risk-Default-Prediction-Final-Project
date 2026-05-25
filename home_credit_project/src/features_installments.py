from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import aggregate_numeric_frame, combine_chunk_summaries, finalize_chunk_summary, left_join, numeric_summary_for_chunk
from .config import ID_COLUMN
from .utils import log, safe_divide


def aggregate_installments_payments(path: str | Path, ids: set[int] | None = None, chunksize: int = 500_000, verbose: bool = True) -> pd.DataFrame:
    def derive(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.copy()
        chunk["inst_days_past_due"] = pd.to_numeric(chunk["DAYS_ENTRY_PAYMENT"], errors="coerce") - pd.to_numeric(chunk["DAYS_INSTALMENT"], errors="coerce")
        chunk["inst_paid_late"] = chunk["inst_days_past_due"].gt(0).astype(int)
        chunk["inst_paid_early"] = chunk["inst_days_past_due"].lt(0).astype(int)
        chunk["inst_payment_ratio"] = safe_divide(chunk["AMT_PAYMENT"], chunk["AMT_INSTALMENT"])
        chunk["inst_payment_diff"] = pd.to_numeric(chunk["AMT_PAYMENT"], errors="coerce") - pd.to_numeric(chunk["AMT_INSTALMENT"], errors="coerce")
        chunk["inst_underpaid"] = chunk["inst_payment_ratio"].lt(1).astype(int)
        chunk["inst_overpaid"] = chunk["inst_payment_ratio"].gt(1).astype(int)
        chunk["inst_late_30"] = chunk["inst_days_past_due"].gt(30).astype(int)
        chunk["inst_late_60"] = chunk["inst_days_past_due"].gt(60).astype(int)
        chunk["inst_underpayment_ratio"] = safe_divide(chunk["AMT_INSTALMENT"] - chunk["AMT_PAYMENT"], chunk["AMT_INSTALMENT"])
        decay_weight = np.exp(pd.to_numeric(chunk["DAYS_INSTALMENT"], errors="coerce").clip(upper=0).fillna(-3650) / 365.25)
        chunk["inst_recency_weight"] = decay_weight
        for name in ["inst_days_past_due", "inst_paid_late", "inst_payment_ratio", "inst_payment_diff", "inst_underpaid", "inst_late_30", "inst_late_60", "inst_underpayment_ratio"]:
            chunk[f"inst_weighted_{name}"] = pd.to_numeric(chunk[name], errors="coerce") * decay_weight
        recent_365 = pd.to_numeric(chunk["DAYS_INSTALMENT"], errors="coerce").ge(-365)
        recent_730 = pd.to_numeric(chunk["DAYS_INSTALMENT"], errors="coerce").ge(-730)
        for name in ["inst_days_past_due", "inst_paid_late", "inst_payment_ratio", "inst_payment_diff", "inst_underpaid", "inst_late_30", "inst_late_60", "inst_underpayment_ratio"]:
            chunk[f"inst_recent_365_{name}"] = pd.to_numeric(chunk[name], errors="coerce").where(recent_365)
            chunk[f"inst_recent_730_{name}"] = pd.to_numeric(chunk[name], errors="coerce").where(recent_730)
        return chunk

    numeric_cols = [
        "NUM_INSTALMENT_VERSION",
        "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
        "inst_days_past_due",
        "inst_paid_late",
        "inst_paid_early",
        "inst_payment_ratio",
        "inst_payment_diff",
        "inst_underpaid",
        "inst_overpaid",
        "inst_late_30",
        "inst_late_60",
        "inst_underpayment_ratio",
        "inst_recency_weight",
        "inst_weighted_inst_days_past_due",
        "inst_weighted_inst_paid_late",
        "inst_weighted_inst_payment_ratio",
        "inst_weighted_inst_payment_diff",
        "inst_weighted_inst_underpaid",
        "inst_weighted_inst_late_30",
        "inst_weighted_inst_late_60",
        "inst_weighted_inst_underpayment_ratio",
        "inst_recent_365_inst_days_past_due",
        "inst_recent_365_inst_paid_late",
        "inst_recent_365_inst_payment_ratio",
        "inst_recent_365_inst_payment_diff",
        "inst_recent_365_inst_underpaid",
        "inst_recent_365_inst_late_30",
        "inst_recent_365_inst_late_60",
        "inst_recent_365_inst_underpayment_ratio",
        "inst_recent_730_inst_days_past_due",
        "inst_recent_730_inst_paid_late",
        "inst_recent_730_inst_payment_ratio",
        "inst_recent_730_inst_payment_diff",
        "inst_recent_730_inst_underpaid",
        "inst_recent_730_inst_late_30",
        "inst_recent_730_inst_late_60",
        "inst_recent_730_inst_underpayment_ratio",
    ]
    loan_numeric_cols = [
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
        "inst_days_past_due",
        "inst_paid_late",
        "inst_payment_ratio",
        "inst_payment_diff",
        "inst_underpaid",
        "inst_late_30",
        "inst_late_60",
        "inst_underpayment_ratio",
    ]
    if verbose:
        log("installments: starting chunked aggregation")
    client_acc = pd.DataFrame()
    loan_acc = pd.DataFrame()
    mapping_parts = []
    kept_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(path, chunksize=chunksize), start=1):
        raw_rows = len(chunk)
        if ids is not None:
            chunk = chunk[chunk[ID_COLUMN].isin(ids)]
        kept_rows += len(chunk)
        if verbose:
            log(f"installments: numeric chunk {chunk_number} read_rows={raw_rows:,} kept_rows={len(chunk):,} kept_total={kept_rows:,}")
        if chunk.empty:
            continue
        chunk = derive(chunk)
        client_summary = numeric_summary_for_chunk(chunk, ID_COLUMN, numeric_cols, "inst")
        client_acc = combine_chunk_summaries(client_acc, client_summary, id_col=ID_COLUMN)
        loan_summary = numeric_summary_for_chunk(chunk, "SK_ID_PREV", loan_numeric_cols, "inst_loan")
        loan_acc = combine_chunk_summaries(loan_acc, loan_summary, id_col="SK_ID_PREV")
        mapping_parts.append(chunk[["SK_ID_PREV", ID_COLUMN]].drop_duplicates())

    out = finalize_chunk_summary(client_acc, id_col=ID_COLUMN)
    if mapping_parts:
        unique_mapping = pd.concat(mapping_parts, ignore_index=True).drop_duplicates()
        unique_counts = unique_mapping.groupby(ID_COLUMN, sort=False)["SK_ID_PREV"].nunique(dropna=True).rename("inst_unique_prev_loans").reset_index()
        out = left_join(out, unique_counts)
    if "inst_DAYS_ENTRY_PAYMENT_max" in out:
        out["inst_days_since_last_payment"] = -out["inst_DAYS_ENTRY_PAYMENT_max"]
    if "inst_DAYS_ENTRY_PAYMENT_min" in out:
        out["inst_days_since_first_payment"] = -out["inst_DAYS_ENTRY_PAYMENT_min"]
    if "inst_DAYS_INSTALMENT_max" in out:
        out["inst_days_since_last_scheduled_installment"] = -out["inst_DAYS_INSTALMENT_max"]
    # Worst ever days past due per client
    if "inst_inst_days_past_due_max" in out:
        out["inst_worst_days_past_due_max"] = out["inst_inst_days_past_due_max"]
    # Payment ratio trend: recent vs all
    if {"inst_inst_recent_365_inst_payment_ratio_mean", "inst_inst_payment_ratio_mean"}.issubset(out.columns):
        out["inst_payment_ratio_trend_recent365_vs_all"] = out["inst_inst_recent_365_inst_payment_ratio_mean"] - out["inst_inst_payment_ratio_mean"]
    aliases = {
        "inst_late_payment_count": "inst_inst_paid_late_sum",
        "inst_late_30_count": "inst_inst_late_30_sum",
        "inst_late_60_count": "inst_inst_late_60_sum",
        "inst_underpaid_count": "inst_inst_underpaid_sum",
    }
    for alias, source in aliases.items():
        if source in out:
            out[alias] = out[source]
    if not loan_acc.empty and mapping_parts:
        if verbose:
            log("installments: building per-previous-loan rollups")
        loan_features = finalize_chunk_summary(loan_acc, id_col="SK_ID_PREV")
        mapping = pd.concat(mapping_parts, ignore_index=True).drop_duplicates("SK_ID_PREV")
        loan_features = loan_features.merge(mapping, on="SK_ID_PREV", how="left")
        rollup_cols = [col for col in loan_features.columns if col not in {"SK_ID_PREV", ID_COLUMN}]
        loan_rollup = aggregate_numeric_frame(loan_features, ID_COLUMN, rollup_cols, "inst_per_prev")
        out = left_join(out, loan_rollup)
    if verbose:
        log(f"installments: numeric aggregation complete rows={len(out):,} columns={len(out.columns):,}")
    return out
