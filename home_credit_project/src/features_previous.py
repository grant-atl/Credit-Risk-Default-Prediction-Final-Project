from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import aggregate_numeric_frame, category_count_frame, left_join
from .config import ID_COLUMN
from .utils import log, safe_divide


def aggregate_previous_application(path: str | Path, ids: set[int] | None = None, verbose: bool = True) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log(f"previous_application: reading {path}")
    frame = pd.read_csv(path)
    if ids is not None:
        frame = frame[frame[ID_COLUMN].isin(ids)]
    if frame.empty:
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log(f"previous_application: aggregating rows={len(frame):,}")

    frame["prev_application_to_credit"] = safe_divide(frame["AMT_APPLICATION"], frame["AMT_CREDIT"])
    frame["prev_credit_to_goods"] = safe_divide(frame["AMT_CREDIT"], frame["AMT_GOODS_PRICE"])
    frame["prev_down_payment_to_credit"] = safe_divide(frame["AMT_DOWN_PAYMENT"], frame["AMT_CREDIT"])
    if "CNT_PAYMENT" in frame:
        frame["prev_implicit_interest_rate"] = safe_divide(
            pd.to_numeric(frame["AMT_ANNUITY"], errors="coerce") * pd.to_numeric(frame["CNT_PAYMENT"], errors="coerce") - pd.to_numeric(frame["AMT_CREDIT"], errors="coerce"),
            pd.to_numeric(frame["AMT_CREDIT"], errors="coerce")
        )
    approved = frame["NAME_CONTRACT_STATUS"].eq("Approved") if "NAME_CONTRACT_STATUS" in frame else pd.Series(False, index=frame.index)
    refused = frame["NAME_CONTRACT_STATUS"].eq("Refused") if "NAME_CONTRACT_STATUS" in frame else pd.Series(False, index=frame.index)
    canceled = frame["NAME_CONTRACT_STATUS"].eq("Canceled") if "NAME_CONTRACT_STATUS" in frame else pd.Series(False, index=frame.index)
    recent_365 = pd.to_numeric(frame["DAYS_DECISION"], errors="coerce").ge(-365)
    recent_730 = pd.to_numeric(frame["DAYS_DECISION"], errors="coerce").ge(-730)
    recency_weight = np.exp(pd.to_numeric(frame["DAYS_DECISION"], errors="coerce").clip(upper=0).fillna(-3650) / 365.25)
    frame["prev_approved_flag"] = approved.astype(int)
    frame["prev_refused_flag"] = refused.astype(int)
    frame["prev_canceled_flag"] = canceled.astype(int)
    frame["prev_recent_365_flag"] = recent_365.astype(int)
    frame["prev_recent_730_flag"] = recent_730.astype(int)
    frame["prev_recency_weight"] = recency_weight
    for source in ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "AMT_GOODS_PRICE", "CNT_PAYMENT", "prev_application_to_credit", "prev_credit_to_goods"]:
        if source in frame:
            numeric = pd.to_numeric(frame[source], errors="coerce")
            frame[f"prev_approved_{source}"] = numeric.where(approved)
            frame[f"prev_refused_{source}"] = numeric.where(refused)
            frame[f"prev_recent_365_{source}"] = numeric.where(recent_365)
            frame[f"prev_recent_730_{source}"] = numeric.where(recent_730)
            frame[f"prev_weighted_{source}"] = numeric * recency_weight

    numeric_cols = [
        "AMT_ANNUITY",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_DOWN_PAYMENT",
        "AMT_GOODS_PRICE",
        "HOUR_APPR_PROCESS_START",
        "NFLAG_LAST_APPL_IN_DAY",
        "RATE_DOWN_PAYMENT",
        "RATE_INTEREST_PRIMARY",
        "RATE_INTEREST_PRIVILEGED",
        "DAYS_DECISION",
        "CNT_PAYMENT",
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
        "NFLAG_INSURED_ON_APPROVAL",
        "prev_application_to_credit",
        "prev_credit_to_goods",
        "prev_down_payment_to_credit",
        "SELLERPLACE_AREA",
        "prev_approved_flag",
        "prev_refused_flag",
        "prev_canceled_flag",
        "prev_recent_365_flag",
        "prev_recent_730_flag",
        "prev_recency_weight",
        "prev_approved_AMT_ANNUITY",
        "prev_approved_AMT_APPLICATION",
        "prev_approved_AMT_CREDIT",
        "prev_approved_AMT_DOWN_PAYMENT",
        "prev_approved_AMT_GOODS_PRICE",
        "prev_approved_CNT_PAYMENT",
        "prev_approved_prev_application_to_credit",
        "prev_approved_prev_credit_to_goods",
        "prev_refused_AMT_APPLICATION",
        "prev_refused_AMT_CREDIT",
        "prev_refused_CNT_PAYMENT",
        "prev_recent_365_AMT_APPLICATION",
        "prev_recent_365_AMT_CREDIT",
        "prev_recent_365_CNT_PAYMENT",
        "prev_recent_365_prev_application_to_credit",
        "prev_recent_730_AMT_APPLICATION",
        "prev_recent_730_AMT_CREDIT",
        "prev_recent_730_CNT_PAYMENT",
        "prev_recent_730_prev_application_to_credit",
        "prev_weighted_AMT_ANNUITY",
        "prev_weighted_AMT_APPLICATION",
        "prev_weighted_AMT_CREDIT",
        "prev_weighted_AMT_DOWN_PAYMENT",
        "prev_weighted_AMT_GOODS_PRICE",
        "prev_weighted_CNT_PAYMENT",
        "prev_weighted_prev_application_to_credit",
        "prev_weighted_prev_credit_to_goods",
    ]
    out = aggregate_numeric_frame(frame, ID_COLUMN, numeric_cols, "prev")
    if "SK_ID_PREV" in frame:
        unique_prev = frame.groupby(ID_COLUMN, sort=False)["SK_ID_PREV"].nunique(dropna=True).rename("prev_unique_prev_loans").reset_index()
        out = left_join(out, unique_prev)
    if "prev_DAYS_DECISION_max" in out:
        out["prev_days_since_last_application"] = -out["prev_DAYS_DECISION_max"]
    if {"prev_DAYS_DECISION_max", "prev_DAYS_DECISION_min"}.issubset(out.columns):
        out["prev_days_between_first_and_last_application"] = out["prev_DAYS_DECISION_max"] - out["prev_DAYS_DECISION_min"]
    if {"prev_unique_prev_loans", "prev_days_between_first_and_last_application"}.issubset(out.columns):
        out["prev_application_frequency"] = safe_divide(out["prev_unique_prev_loans"], out["prev_days_between_first_and_last_application"].abs() + 1)
    aliases = {
        "prev_approved_count": "prev_prev_approved_flag_sum",
        "prev_refused_count": "prev_prev_refused_flag_sum",
        "prev_canceled_count": "prev_prev_canceled_flag_sum",
        "prev_recent_365_count": "prev_prev_recent_365_flag_sum",
        "prev_recent_730_count": "prev_prev_recent_730_flag_sum",
    }
    for alias, source in aliases.items():
        if source in out:
            out[alias] = out[source]
    for col in [
        "NAME_CONTRACT_STATUS",
        "NAME_CONTRACT_TYPE",
        "CHANNEL_TYPE",
        "NAME_CLIENT_TYPE",
        "NAME_PORTFOLIO",
        "NAME_PRODUCT_TYPE",
        "NAME_YIELD_GROUP",
        "CODE_REJECT_REASON",
        "FLAG_LAST_APPL_PER_CONTRACT",
        "NAME_CASH_LOAN_PURPOSE",
        "NAME_PAYMENT_TYPE",
        "NAME_TYPE_SUITE",
        "NAME_GOODS_CATEGORY",
        "NAME_SELLER_INDUSTRY",
        "PRODUCT_COMBINATION",
        "WEEKDAY_APPR_PROCESS_START",
    ]:
        out = left_join(out, category_count_frame(frame, ID_COLUMN, col, "prev"))
    if verbose:
        log(f"previous_application: complete rows={len(out):,} columns={len(out.columns):,}")
    return out
