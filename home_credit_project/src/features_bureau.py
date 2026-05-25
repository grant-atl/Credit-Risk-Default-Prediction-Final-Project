from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import (
    aggregate_numeric_frame,
    category_count_frame,
    chunked_category_counts,
    combine_chunk_summaries,
    finalize_chunk_summary,
    latest_values_by_group,
    left_join,
    max_consecutive_true_by_group,
    numeric_summary_for_chunk,
)
from .config import ID_COLUMN
from .utils import log, safe_divide


def aggregate_bureau(path: str | Path, ids: set[int] | None = None, verbose: bool = True) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log(f"bureau: reading {path}")
    frame = pd.read_csv(path)
    if ids is not None:
        frame = frame[frame[ID_COLUMN].isin(ids)]
    if frame.empty:
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log(f"bureau: aggregating rows={len(frame):,}")

    frame["bureau_debt_to_credit"] = safe_divide(frame["AMT_CREDIT_SUM_DEBT"], frame["AMT_CREDIT_SUM"])
    frame["bureau_overdue_to_credit"] = safe_divide(frame["AMT_CREDIT_SUM_OVERDUE"], frame["AMT_CREDIT_SUM"])
    frame["bureau_credit_duration"] = pd.to_numeric(frame["DAYS_CREDIT_ENDDATE"], errors="coerce") - pd.to_numeric(frame["DAYS_CREDIT"], errors="coerce")
    frame["bureau_overdue_credit_flag"] = (pd.to_numeric(frame["AMT_CREDIT_SUM_OVERDUE"], errors="coerce") > 0).astype(int)
    active = frame["CREDIT_ACTIVE"].eq("Active") if "CREDIT_ACTIVE" in frame else pd.Series(False, index=frame.index)
    closed = frame["CREDIT_ACTIVE"].eq("Closed") if "CREDIT_ACTIVE" in frame else pd.Series(False, index=frame.index)
    recent_365 = pd.to_numeric(frame["DAYS_CREDIT"], errors="coerce").ge(-365)
    recent_730 = pd.to_numeric(frame["DAYS_CREDIT"], errors="coerce").ge(-730)
    frame["bureau_active_flag"] = active.astype(int)
    frame["bureau_closed_flag"] = closed.astype(int)
    frame["bureau_recent_365_flag"] = recent_365.astype(int)
    frame["bureau_recent_730_flag"] = recent_730.astype(int)
    for source in ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "bureau_debt_to_credit", "bureau_overdue_to_credit"]:
        if source in frame:
            frame[f"bureau_active_{source}"] = np.where(active, pd.to_numeric(frame[source], errors="coerce"), np.nan)
            frame[f"bureau_closed_{source}"] = np.where(closed, pd.to_numeric(frame[source], errors="coerce"), np.nan)
            frame[f"bureau_recent_365_{source}"] = np.where(recent_365, pd.to_numeric(frame[source], errors="coerce"), np.nan)
            frame[f"bureau_recent_730_{source}"] = np.where(recent_730, pd.to_numeric(frame[source], errors="coerce"), np.nan)

    numeric_cols = [
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE",
        "DAYS_ENDDATE_FACT",
        "AMT_CREDIT_MAX_OVERDUE",
        "CNT_CREDIT_PROLONG",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "DAYS_CREDIT_UPDATE",
        "AMT_ANNUITY",
        "bureau_debt_to_credit",
        "bureau_overdue_to_credit",
        "bureau_credit_duration",
        "bureau_overdue_credit_flag",
        "bureau_active_flag",
        "bureau_closed_flag",
        "bureau_recent_365_flag",
        "bureau_recent_730_flag",
        "bureau_active_AMT_CREDIT_SUM",
        "bureau_active_AMT_CREDIT_SUM_DEBT",
        "bureau_active_AMT_CREDIT_SUM_OVERDUE",
        "bureau_active_bureau_debt_to_credit",
        "bureau_active_bureau_overdue_to_credit",
        "bureau_closed_AMT_CREDIT_SUM",
        "bureau_closed_AMT_CREDIT_SUM_DEBT",
        "bureau_closed_AMT_CREDIT_SUM_OVERDUE",
        "bureau_recent_365_AMT_CREDIT_SUM",
        "bureau_recent_365_AMT_CREDIT_SUM_DEBT",
        "bureau_recent_365_AMT_CREDIT_SUM_OVERDUE",
        "bureau_recent_365_bureau_debt_to_credit",
        "bureau_recent_730_AMT_CREDIT_SUM",
        "bureau_recent_730_AMT_CREDIT_SUM_DEBT",
        "bureau_recent_730_AMT_CREDIT_SUM_OVERDUE",
        "bureau_recent_730_bureau_debt_to_credit",
    ]
    out = aggregate_numeric_frame(frame, ID_COLUMN, numeric_cols, "bureau")
    
    # Add most recent features
    work_frame = frame.copy()
    work_frame["DAYS_CREDIT"] = pd.to_numeric(work_frame["DAYS_CREDIT"], errors="coerce")
    work_frame = work_frame.sort_values([ID_COLUMN, "DAYS_CREDIT"])
    latest_cols = ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "bureau_debt_to_credit", "CREDIT_TYPE"]
    out = left_join(out, latest_values_by_group(work_frame, ID_COLUMN, "DAYS_CREDIT", latest_cols, "bureau"))
    
    if {"bureau_AMT_CREDIT_SUM_DEBT_sum", "bureau_AMT_CREDIT_SUM_sum"}.issubset(out.columns):
        out["bureau_total_debt_to_credit"] = safe_divide(out["bureau_AMT_CREDIT_SUM_DEBT_sum"], out["bureau_AMT_CREDIT_SUM_sum"])
    if "bureau_DAYS_CREDIT_max" in out:
        out["bureau_days_since_last_credit"] = -out["bureau_DAYS_CREDIT_max"]
    if "bureau_DAYS_CREDIT_min" in out:
        out["bureau_days_since_first_credit"] = -out["bureau_DAYS_CREDIT_min"]
    if {"bureau_DAYS_CREDIT_max", "bureau_DAYS_CREDIT_min"}.issubset(out.columns):
        out["bureau_days_between_first_and_last_credit"] = out["bureau_DAYS_CREDIT_max"] - out["bureau_DAYS_CREDIT_min"]
    if {"bureau_row_count", "bureau_days_between_first_and_last_credit"}.issubset(out.columns):
        out["bureau_credit_frequency"] = safe_divide(out["bureau_row_count"], out["bureau_days_between_first_and_last_credit"].abs() + 1)
    if "bureau_active_flag_sum" in out:
        out["bureau_active_count"] = out["bureau_active_flag_sum"]
    if "bureau_closed_flag_sum" in out:
        out["bureau_closed_count"] = out["bureau_closed_flag_sum"]
    if "bureau_recent_365_flag_sum" in out:
        out["bureau_recent_365_count"] = out["bureau_recent_365_flag_sum"]
    if {"bureau_active_AMT_CREDIT_SUM_DEBT_sum", "bureau_active_AMT_CREDIT_SUM_sum"}.issubset(out.columns):
        out["bureau_active_total_debt_to_credit"] = safe_divide(out["bureau_active_AMT_CREDIT_SUM_DEBT_sum"], out["bureau_active_AMT_CREDIT_SUM_sum"])
    if {"bureau_recent_365_AMT_CREDIT_SUM_DEBT_sum", "bureau_recent_365_AMT_CREDIT_SUM_sum"}.issubset(out.columns):
        out["bureau_recent_365_total_debt_to_credit"] = safe_divide(out["bureau_recent_365_AMT_CREDIT_SUM_DEBT_sum"], out["bureau_recent_365_AMT_CREDIT_SUM_sum"])
    out = left_join(out, category_count_frame(frame, ID_COLUMN, "CREDIT_ACTIVE", "bureau"))
    out = left_join(out, category_count_frame(frame, ID_COLUMN, "CREDIT_TYPE", "bureau"))
    out = left_join(out, category_count_frame(frame, ID_COLUMN, "CREDIT_CURRENCY", "bureau"))
    if verbose:
        log(f"bureau: complete rows={len(out):,} columns={len(out.columns):,}")
    return out


def aggregate_bureau_balance(
    bureau_balance_path: str | Path,
    bureau_path: str | Path,
    ids: set[int] | None = None,
    chunksize: int = 500_000,
    verbose: bool = True,
) -> pd.DataFrame:
    if not Path(bureau_balance_path).exists() or not Path(bureau_path).exists():
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log("bureau_balance: loading bureau key mapping")
    mapping = pd.read_csv(bureau_path, usecols=["SK_ID_BUREAU", ID_COLUMN])
    if ids is not None:
        mapping = mapping[mapping[ID_COLUMN].isin(ids)]
    if mapping.empty:
        return pd.DataFrame(columns=[ID_COLUMN])
    if verbose:
        log(f"bureau_balance: key mapping rows={len(mapping):,}")

    numeric_acc = pd.DataFrame()
    cat_acc = pd.DataFrame()
    credit_numeric_acc = pd.DataFrame()
    credit_cat_acc = pd.DataFrame()
    streak_parts = []
    credit_streak_parts = []
    kept_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(bureau_balance_path, chunksize=chunksize), start=1):
        raw_rows = len(chunk)
        chunk = chunk.merge(mapping, on="SK_ID_BUREAU", how="inner")
        kept_rows += len(chunk)
        if verbose:
            log(f"bureau_balance: chunk {chunk_number} read_rows={raw_rows:,} joined_rows={len(chunk):,} joined_total={kept_rows:,}")
        if chunk.empty:
            continue
        chunk["bb_status_numeric"] = pd.to_numeric(chunk["STATUS"].replace({"C": 0, "X": np.nan}), errors="coerce")
        chunk["bb_late_status"] = chunk["bb_status_numeric"].fillna(0).ge(1).astype(int)
        chunk["bb_severe_status"] = chunk["bb_status_numeric"].fillna(0).ge(3).astype(int)
        streak_parts.append(chunk[[ID_COLUMN, "MONTHS_BALANCE", "bb_status_numeric", "bb_late_status", "bb_severe_status"]].copy())
        credit_streak_parts.append(chunk[["SK_ID_BUREAU", "MONTHS_BALANCE", "bb_status_numeric", "bb_late_status", "bb_severe_status"]].copy())
        recent_12 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-12)
        recent_24 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").ge(-24)
        older_12_24 = pd.to_numeric(chunk["MONTHS_BALANCE"], errors="coerce").between(-24, -13)
        chunk["bb_recent_12_status_numeric"] = np.where(recent_12, chunk["bb_status_numeric"], np.nan)
        chunk["bb_recent_12_late_status"] = np.where(recent_12, chunk["bb_late_status"], np.nan)
        chunk["bb_recent_12_severe_status"] = np.where(recent_12, chunk["bb_severe_status"], np.nan)
        chunk["bb_recent_24_status_numeric"] = np.where(recent_24, chunk["bb_status_numeric"], np.nan)
        chunk["bb_recent_24_late_status"] = np.where(recent_24, chunk["bb_late_status"], np.nan)
        chunk["bb_recent_24_severe_status"] = np.where(recent_24, chunk["bb_severe_status"], np.nan)
        chunk["bb_older_12_24_status_numeric"] = np.where(older_12_24, chunk["bb_status_numeric"], np.nan)
        chunk["bb_older_12_24_late_status"] = np.where(older_12_24, chunk["bb_late_status"], np.nan)
        chunk["bb_older_12_24_severe_status"] = np.where(older_12_24, chunk["bb_severe_status"], np.nan)
        numeric_cols = [
            "MONTHS_BALANCE",
            "bb_status_numeric",
            "bb_late_status",
            "bb_severe_status",
            "bb_recent_12_status_numeric",
            "bb_recent_12_late_status",
            "bb_recent_12_severe_status",
            "bb_recent_24_status_numeric",
            "bb_recent_24_late_status",
            "bb_recent_24_severe_status",
            "bb_older_12_24_status_numeric",
            "bb_older_12_24_late_status",
            "bb_older_12_24_severe_status",
        ]
        num = numeric_summary_for_chunk(
            chunk,
            ID_COLUMN,
            numeric_cols,
            "bb",
        )
        numeric_acc = combine_chunk_summaries(numeric_acc, num, id_col=ID_COLUMN)
        cats = category_count_frame(chunk, ID_COLUMN, "STATUS", "bb").set_index(ID_COLUMN)
        cat_acc = cats if cat_acc.empty else cat_acc.add(cats, fill_value=0)
        credit_num = numeric_summary_for_chunk(chunk, "SK_ID_BUREAU", numeric_cols, "bb_credit")
        credit_numeric_acc = combine_chunk_summaries(credit_numeric_acc, credit_num, id_col="SK_ID_BUREAU")
        credit_cats = category_count_frame(chunk, "SK_ID_BUREAU", "STATUS", "bb_credit").set_index("SK_ID_BUREAU")
        credit_cat_acc = credit_cats if credit_cat_acc.empty else credit_cat_acc.add(credit_cats, fill_value=0)

    out = finalize_chunk_summary(numeric_acc, id_col=ID_COLUMN)
    _add_bureau_balance_trends(out, "bb", source_prefix="bb")
    if "bb_bb_late_status_sum" in out:
        out["bb_late_count"] = out["bb_bb_late_status_sum"]
    if "bb_bb_severe_status_sum" in out:
        out["bb_severe_count"] = out["bb_bb_severe_status_sum"]
    if "bb_MONTHS_BALANCE_max" in out:
        out["bb_months_since_last_observed"] = -out["bb_MONTHS_BALANCE_max"]
    if streak_parts:
        streak_frame = pd.concat(streak_parts, ignore_index=True)
        out = left_join(out, latest_values_by_group(streak_frame, ID_COLUMN, "MONTHS_BALANCE", ["bb_status_numeric", "bb_late_status", "bb_severe_status"], "bb"))
        out = left_join(out, max_consecutive_true_by_group(streak_frame, ID_COLUMN, "MONTHS_BALANCE", "bb_late_status", "bb_consecutive_late_max"))
        out = left_join(out, max_consecutive_true_by_group(streak_frame, ID_COLUMN, "MONTHS_BALANCE", "bb_severe_status", "bb_consecutive_severe_max"))
    if not cat_acc.empty:
        count_cols = [col for col in cat_acc.columns if col.endswith("_count")]
        total = cat_acc[count_cols].sum(axis=1).replace(0, np.nan)
        for col in count_cols:
            cat_acc[col.replace("_count", "_share")] = cat_acc[col] / total
        out = left_join(out, cat_acc.reset_index())
    credit_features = finalize_chunk_summary(credit_numeric_acc, id_col="SK_ID_BUREAU")
    _add_bureau_balance_trends(credit_features, "bb_credit", source_prefix="bb")
    if not credit_cat_acc.empty:
        count_cols = [col for col in credit_cat_acc.columns if col.endswith("_count")]
        total = credit_cat_acc[count_cols].sum(axis=1).replace(0, np.nan)
        for col in count_cols:
            credit_cat_acc[col.replace("_count", "_share")] = credit_cat_acc[col] / total
        credit_features = left_join(credit_features, credit_cat_acc.reset_index(), id_col="SK_ID_BUREAU")
    if not credit_features.empty:
        if credit_streak_parts:
            credit_streak_frame = pd.concat(credit_streak_parts, ignore_index=True)
            credit_features = left_join(
                credit_features,
                latest_values_by_group(credit_streak_frame, "SK_ID_BUREAU", "MONTHS_BALANCE", ["bb_status_numeric", "bb_late_status", "bb_severe_status"], "bb_credit"),
                id_col="SK_ID_BUREAU",
            )
            credit_features = left_join(
                credit_features,
                max_consecutive_true_by_group(credit_streak_frame, "SK_ID_BUREAU", "MONTHS_BALANCE", "bb_late_status", "bb_credit_consecutive_late_max"),
                id_col="SK_ID_BUREAU",
            )
            credit_features = left_join(
                credit_features,
                max_consecutive_true_by_group(credit_streak_frame, "SK_ID_BUREAU", "MONTHS_BALANCE", "bb_severe_status", "bb_credit_consecutive_severe_max"),
                id_col="SK_ID_BUREAU",
            )
        credit_features = credit_features.merge(mapping, on="SK_ID_BUREAU", how="left")
        credit_numeric_cols = [col for col in credit_features.columns if col not in {"SK_ID_BUREAU", ID_COLUMN}]
        credit_rollup = aggregate_numeric_frame(credit_features, ID_COLUMN, credit_numeric_cols, "bb_per_credit")
        out = left_join(out, credit_rollup)
    if verbose:
        log(f"bureau_balance: complete rows={len(out):,} columns={len(out.columns):,}")
    return out


def _add_bureau_balance_trends(frame: pd.DataFrame, prefix: str, source_prefix: str) -> None:
    for metric in ["status_numeric", "late_status", "severe_status"]:
        recent = f"{prefix}_{source_prefix}_recent_12_{metric}_mean"
        older = f"{prefix}_{source_prefix}_older_12_24_{metric}_mean"
        if recent in frame and older in frame:
            frame[f"{prefix}_{metric}_trend_recent12_vs_older12_24"] = frame[recent] - frame[older]
