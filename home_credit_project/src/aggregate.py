from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import ID_COLUMN
from .utils import clean_name, log, safe_divide


DeriveFn = Callable[[pd.DataFrame], pd.DataFrame]


def aggregate_numeric_frame(frame: pd.DataFrame, id_col: str, numeric_cols: list[str], prefix: str) -> pd.DataFrame:
    cols = [col for col in numeric_cols if col in frame.columns]
    out = frame.groupby(id_col, sort=False).size().rename(f"{prefix}_row_count").to_frame()
    if cols:
        numeric = frame[[id_col, *cols]].copy()
        for col in cols:
            numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
        agg = numeric.groupby(id_col, sort=False)[cols].agg(["sum", "mean", "median", "max", "min", "std"])
        agg.columns = [f"{prefix}_{col}_{stat}" for col, stat in agg.columns]
        out = out.join(agg)
        additions = {}
        for col in cols:
            max_col = f"{prefix}_{col}_max"
            min_col = f"{prefix}_{col}_min"
            if max_col in out and min_col in out:
                additions[f"{prefix}_{col}_range"] = out[max_col] - out[min_col]
            additions[f"{prefix}_{col}_nonzero_count"] = numeric[col].fillna(0).ne(0).groupby(numeric[id_col], sort=False).sum()
        if additions:
            out = out.join(pd.DataFrame(additions))
    return out.reset_index()


def category_count_frame(frame: pd.DataFrame, id_col: str, column: str, prefix: str) -> pd.DataFrame:
    if column not in frame:
        return pd.DataFrame(columns=[id_col])
    values = frame[column].fillna("__missing__").map(clean_name)
    counts = pd.crosstab(frame[id_col], values)
    counts.columns = [f"{prefix}_{column}_{value}_count" for value in counts.columns]
    total = counts.sum(axis=1).replace(0, np.nan)
    for col in list(counts.columns):
        counts[col.replace("_count", "_share")] = counts[col] / total
    return counts.reset_index().rename(columns={"index": id_col})


def join_category_counts(out: pd.DataFrame, frame: pd.DataFrame, id_col: str, column: str, prefix: str) -> pd.DataFrame:
    counts = category_count_frame(frame, id_col, column, prefix)
    return left_join(out, counts)


def chunked_numeric_summary(
    path: str | Path,
    id_col: str,
    numeric_cols: list[str],
    prefix: str,
    ids: set[int] | None = None,
    chunksize: int = 500_000,
    derive: DeriveFn | None = None,
    verbose: bool = True,
    label: str | None = None,
) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[id_col])
    acc = pd.DataFrame()
    label = label or str(path)
    kept_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(path, chunksize=chunksize), start=1):
        raw_rows = len(chunk)
        if ids is not None:
            chunk = chunk[chunk[id_col].isin(ids)]
        kept_rows += len(chunk)
        if verbose:
            log(f"{label}: numeric chunk {chunk_number} read_rows={raw_rows:,} kept_rows={len(chunk):,} kept_total={kept_rows:,}")
        if chunk.empty:
            continue
        if derive is not None:
            chunk = derive(chunk)
        summary = numeric_summary_for_chunk(chunk, id_col, numeric_cols, prefix)
        acc = combine_chunk_summaries(acc, summary, id_col=id_col)
    out = finalize_chunk_summary(acc, id_col=id_col)
    if verbose:
        log(f"{label}: numeric aggregation complete rows={len(out):,} columns={len(out.columns):,}")
    return out


def numeric_summary_for_chunk(frame: pd.DataFrame, id_col: str, numeric_cols: list[str], prefix: str) -> pd.DataFrame:
    cols = [col for col in numeric_cols if col in frame.columns]
    out = frame.groupby(id_col, sort=False).size().rename(f"{prefix}_row_count").to_frame()
    for col in cols:
        temp = pd.DataFrame({id_col: frame[id_col], col: pd.to_numeric(frame[col], errors="coerce")})
        stats = temp.groupby(id_col, sort=False)[col].agg(["sum", "count", "max", "min"])
        stats.columns = [f"{prefix}_{col}_{stat}" for stat in stats.columns]
        stats[f"{prefix}_{col}_nonzero_count"] = temp[col].fillna(0).ne(0).groupby(temp[id_col], sort=False).sum()
        out = out.join(stats)
    return out.reset_index()


def combine_chunk_summaries(acc: pd.DataFrame, chunk: pd.DataFrame, id_col: str = ID_COLUMN) -> pd.DataFrame:
    if acc.empty:
        return chunk.set_index(id_col)
    chunk = chunk.set_index(id_col)
    all_index = acc.index.union(chunk.index)
    acc = acc.reindex(all_index)
    chunk = chunk.reindex(all_index)
    out = acc.copy()
    for col in chunk.columns:
        if col not in out:
            out[col] = chunk[col]
        elif col.endswith(("_sum", "_count", "_row_count", "_nonzero_count")):
            out[col] = out[col].fillna(0) + chunk[col].fillna(0)
        elif col.endswith("_max"):
            out[col] = pd.concat([out[col], chunk[col]], axis=1).max(axis=1)
        elif col.endswith("_min"):
            out[col] = pd.concat([out[col], chunk[col]], axis=1).min(axis=1)
    return out


def finalize_chunk_summary(acc: pd.DataFrame, id_col: str = ID_COLUMN) -> pd.DataFrame:
    if acc.empty:
        return pd.DataFrame(columns=[id_col])
    out = acc.copy()
    additions = {}
    for col in list(out.columns):
        if col.endswith("_sum"):
            base = col[: -len("_sum")]
            count_col = f"{base}_count"
            if count_col in out:
                additions[f"{base}_mean"] = safe_divide(out[col], out[count_col])
        elif col.endswith("_max"):
            base = col[: -len("_max")]
            min_col = f"{base}_min"
            if min_col in out:
                additions[f"{base}_range"] = out[col] - out[min_col]
    if additions:
        out = pd.concat([out, pd.DataFrame(additions, index=out.index)], axis=1)
    return out.reset_index().rename(columns={"index": id_col})


def latest_values_by_group(
    frame: pd.DataFrame,
    id_col: str,
    time_col: str,
    value_cols: list[str],
    prefix: str,
) -> pd.DataFrame:
    cols = [col for col in value_cols if col in frame.columns]
    if frame.empty or time_col not in frame or not cols:
        return pd.DataFrame(columns=[id_col])
    work = frame[[id_col, time_col, *cols]].copy()
    work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
    work = work.dropna(subset=[id_col, time_col]).sort_values([id_col, time_col])
    if work.empty:
        return pd.DataFrame(columns=[id_col])
    latest = work.groupby(id_col, sort=False).tail(1)
    rename = {time_col: f"{prefix}_latest_{time_col.lower()}"}
    rename.update({col: f"{prefix}_latest_{col.lower()}" for col in cols})
    return latest[[id_col, time_col, *cols]].rename(columns=rename).reset_index(drop=True)


def max_consecutive_true_by_group(
    frame: pd.DataFrame,
    id_col: str,
    time_col: str,
    flag_col: str,
    output_col: str,
) -> pd.DataFrame:
    if frame.empty or flag_col not in frame:
        return pd.DataFrame(columns=[id_col, output_col])
    work = frame[[id_col, time_col, flag_col]].copy()
    work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
    work[flag_col] = pd.to_numeric(work[flag_col], errors="coerce").fillna(0).gt(0).astype(np.int8)
    work = work.dropna(subset=[id_col, time_col]).sort_values([id_col, time_col])
    if work.empty:
        return pd.DataFrame(columns=[id_col, output_col])

    rows = []
    for group_id, group in work.groupby(id_col, sort=False):
        max_run = 0
        current_run = 0
        for value in group[flag_col].to_numpy(dtype=np.int8):
            if value:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0
        rows.append({id_col: group_id, output_col: int(max_run)})
    return pd.DataFrame(rows)


def chunked_category_counts(
    path: str | Path,
    id_col: str,
    column: str,
    prefix: str,
    ids: set[int] | None = None,
    chunksize: int = 500_000,
    verbose: bool = True,
    label: str | None = None,
) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[id_col])
    acc = pd.DataFrame()
    label = label or str(path)
    kept_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(path, usecols=lambda col: col in {id_col, column}, chunksize=chunksize), start=1):
        raw_rows = len(chunk)
        if ids is not None:
            chunk = chunk[chunk[id_col].isin(ids)]
        kept_rows += len(chunk)
        if verbose:
            log(f"{label}: category chunk {chunk_number} read_rows={raw_rows:,} kept_rows={len(chunk):,} kept_total={kept_rows:,}")
        if chunk.empty:
            continue
        counts = category_count_frame(chunk, id_col, column, prefix).set_index(id_col)
        acc = counts if acc.empty else acc.add(counts, fill_value=0)
    if acc.empty:
        return pd.DataFrame(columns=[id_col])
    count_cols = [col for col in acc.columns if col.endswith("_count")]
    total = acc[count_cols].sum(axis=1).replace(0, np.nan)
    for col in count_cols:
        acc[col.replace("_count", "_share")] = acc[col] / total
    out = acc.reset_index()
    if verbose:
        log(f"{label}: category aggregation complete rows={len(out):,} columns={len(out.columns):,}")
    return out


def chunked_unique_count(
    path: str | Path,
    id_col: str,
    value_col: str,
    output_col: str,
    ids: set[int] | None = None,
    chunksize: int = 500_000,
    verbose: bool = True,
    label: str | None = None,
) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=[id_col, output_col])
    acc = pd.Series(dtype=object)
    label = label or str(path)
    kept_rows = 0
    for chunk_number, chunk in enumerate(pd.read_csv(path, usecols=lambda col: col in {id_col, value_col}, chunksize=chunksize), start=1):
        raw_rows = len(chunk)
        if ids is not None:
            chunk = chunk[chunk[id_col].isin(ids)]
        kept_rows += len(chunk)
        if verbose:
            log(f"{label}: unique chunk {chunk_number} read_rows={raw_rows:,} kept_rows={len(chunk):,} kept_total={kept_rows:,}")
        if chunk.empty:
            continue
        grouped = chunk.groupby(id_col, sort=False)[value_col].agg(lambda values: set(pd.Series(values).dropna().astype("int64")))
        if acc.empty:
            acc = grouped
        else:
            all_index = acc.index.union(grouped.index)
            acc = acc.reindex(all_index)
            grouped = grouped.reindex(all_index)
            acc = pd.Series(
                [
                    (left if isinstance(left, set) else set()) | (right if isinstance(right, set) else set())
                    for left, right in zip(acc, grouped)
                ],
                index=all_index,
            )
    if acc.empty:
        return pd.DataFrame(columns=[id_col, output_col])
    out = acc.map(len).rename(output_col).reset_index()
    if verbose:
        log(f"{label}: unique aggregation complete rows={len(out):,}")
    return out


def left_join(left: pd.DataFrame, right: pd.DataFrame, id_col: str = ID_COLUMN) -> pd.DataFrame:
    if left.empty:
        return right
    if right.empty:
        return left
    return left.merge(right, on=id_col, how="left")
