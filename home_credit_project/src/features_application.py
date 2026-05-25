from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAYS_EMPLOYED_ANOMALY, ID_COLUMN
from .utils import safe_divide


def make_application_features(application: pd.DataFrame) -> pd.DataFrame:
    if ID_COLUMN not in application.columns:
        raise ValueError(f"Missing {ID_COLUMN}.")
    frame = application.copy()
    additions: dict[str, pd.Series] = {}

    if "CODE_GENDER" in frame:
        frame["CODE_GENDER"] = frame["CODE_GENDER"].replace({"XNA": np.nan})

    if "DAYS_EMPLOYED" in frame:
        additions["DAYS_EMPLOYED_ANOMALY"] = (frame["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).astype(int)
        frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_ANOMALY, np.nan)

    if "DAYS_BIRTH" in frame:
        additions["age_years"] = -pd.to_numeric(frame["DAYS_BIRTH"], errors="coerce") / 365.25
        additions["age_bin"] = pd.cut(
            additions["age_years"],
            bins=[0, 25, 35, 45, 55, 65, np.inf],
            labels=["under_25", "25_35", "35_45", "45_55", "55_65", "65_plus"],
            include_lowest=True,
        ).astype("string")

    if "DAYS_EMPLOYED" in frame and "DAYS_BIRTH" in frame:
        additions["employment_to_age"] = safe_divide(frame["DAYS_EMPLOYED"], frame["DAYS_BIRTH"])
    if "OWN_CAR_AGE" in frame and "DAYS_BIRTH" in frame:
        additions["car_to_age"] = safe_divide(frame["OWN_CAR_AGE"], np.abs(frame["DAYS_BIRTH"]))
    if "DAYS_LAST_PHONE_CHANGE" in frame and "DAYS_BIRTH" in frame:
        additions["phone_change_to_age"] = safe_divide(frame["DAYS_LAST_PHONE_CHANGE"], frame["DAYS_BIRTH"])

    # Flush basic demographic features so later blocks can reference them
    if additions:
        frame = pd.concat([frame, pd.DataFrame(additions, index=frame.index)], axis=1)
        additions = {}

    # Income features
    if "AMT_INCOME_TOTAL" in frame:
        income_numeric = pd.to_numeric(frame["AMT_INCOME_TOTAL"], errors="coerce")
        income_winsorized = income_numeric.clip(upper=income_numeric.quantile(0.99))
        additions["AMT_INCOME_TOTAL_winsorized"] = income_winsorized
        additions["log_income"] = np.log1p(income_winsorized.clip(lower=0))
        additions["income_bin"] = pd.qcut(
            income_numeric.rank(method="first"),
            q=5,
            labels=["income_q1", "income_q2", "income_q3", "income_q4", "income_q5"],
        ).astype("string")

    income_col = "AMT_INCOME_TOTAL_winsorized" if "AMT_INCOME_TOTAL_winsorized" in frame or "AMT_INCOME_TOTAL_winsorized" in additions else "AMT_INCOME_TOTAL"
    ratios = {
        "credit_to_income": ("AMT_CREDIT", income_col),
        "annuity_to_income": ("AMT_ANNUITY", income_col),
        "annuity_to_credit": ("AMT_ANNUITY", "AMT_CREDIT"),
        "goods_to_credit": ("AMT_GOODS_PRICE", "AMT_CREDIT"),
        "credit_term": ("AMT_CREDIT", "AMT_ANNUITY"),
        "goods_to_income": ("AMT_GOODS_PRICE", income_col),
        "income_per_family_member": (income_col, "CNT_FAM_MEMBERS"),
    }
    for name, (num, den) in ratios.items():
        src_num = additions.get(num, frame.get(num))
        src_den = additions.get(den, frame.get(den))
        if src_num is not None and src_den is not None:
            additions[name] = safe_divide(src_num, src_den)

    if "credit_to_income" in additions and "age_years" in frame:
        additions["credit_to_income_x_age"] = additions["credit_to_income"] * frame["age_years"]
    if "annuity_to_income" in additions and "CNT_CHILDREN" in frame:
        additions["annuity_to_income_x_children"] = additions["annuity_to_income"] * pd.to_numeric(frame["CNT_CHILDREN"], errors="coerce")
    if "DAYS_EMPLOYED" in frame and "DAYS_BIRTH" in frame:
        additions["days_employed_x_birth"] = pd.to_numeric(frame["DAYS_EMPLOYED"], errors="coerce") * pd.to_numeric(frame["DAYS_BIRTH"], errors="coerce")
    if "goods_to_credit" in additions and "credit_to_income" in additions:
        additions["goods_to_credit_x_credit_to_income"] = additions["goods_to_credit"] * additions["credit_to_income"]
    for ratio in ["credit_to_income", "annuity_to_income"]:
        if ratio in additions:
            additions[f"{ratio}_squared"] = additions[ratio] ** 2
    if "AMT_CREDIT" in frame and "AMT_GOODS_PRICE" in frame:
        additions["credit_minus_goods"] = pd.to_numeric(frame["AMT_CREDIT"], errors="coerce") - pd.to_numeric(frame["AMT_GOODS_PRICE"], errors="coerce")
        additions["credit_gt_goods_20pct_flag"] = (
            pd.to_numeric(frame["AMT_CREDIT"], errors="coerce")
            > 1.2 * pd.to_numeric(frame["AMT_GOODS_PRICE"], errors="coerce")
        ).astype(int)
    if "AMT_INCOME_TOTAL" in frame and "CNT_CHILDREN" in frame:
        additions["income_per_child"] = safe_divide(frame["AMT_INCOME_TOTAL"], frame["CNT_CHILDREN"] + 1)
    if "CNT_CHILDREN" in frame and "CNT_FAM_MEMBERS" in frame:
        additions["children_ratio"] = safe_divide(frame["CNT_CHILDREN"], frame["CNT_FAM_MEMBERS"])
        additions["single_no_children_flag"] = (
            pd.to_numeric(frame["CNT_CHILDREN"], errors="coerce").eq(0)
            & pd.to_numeric(frame["CNT_FAM_MEMBERS"], errors="coerce").eq(1)
        ).astype(int)
    if {"FLAG_OWN_CAR", "OWN_CAR_AGE"}.issubset(frame.columns):
        additions["own_car_age_missing_flag"] = (
            frame["FLAG_OWN_CAR"].astype("string").eq("Y")
            & pd.to_numeric(frame["OWN_CAR_AGE"], errors="coerce").isna()
        ).astype(int)
    if {"FLAG_EMP_PHONE", "DAYS_EMPLOYED"}.issubset(frame.columns):
        additions["emp_phone_without_employment_flag"] = (
            pd.to_numeric(frame["FLAG_EMP_PHONE"], errors="coerce").eq(1)
            & pd.to_numeric(frame["DAYS_EMPLOYED"], errors="coerce").isna()
        ).astype(int)

    if additions:
        frame = pd.concat([frame, pd.DataFrame(additions, index=frame.index)], axis=1)
        additions = {}

    # EXT_SOURCE features
    ext_cols = [col for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if col in frame]
    if ext_cols:
        ext = frame[ext_cols].apply(pd.to_numeric, errors="coerce")
        additions["external_sources_mean"] = ext.mean(axis=1)
        additions["external_sources_min"] = ext.min(axis=1)
        additions["external_sources_max"] = ext.max(axis=1)
        additions["external_sources_std"] = ext.std(axis=1)
        additions["external_sources_range"] = additions["external_sources_max"] - additions["external_sources_min"]
        additions["external_sources_product"] = ext.prod(axis=1, skipna=False)
        additions["external_sources_missing_count"] = ext.isna().sum(axis=1)
        if all(col in ext for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]):
            additions["external_sources_3way_product"] = ext["EXT_SOURCE_1"] * ext["EXT_SOURCE_2"] * ext["EXT_SOURCE_3"]
        for left in ext_cols:
            for right in ext_cols:
                if left < right:
                    additions[f"{left.lower()}_x_{right.lower()}"] = ext[left] * ext[right]
                    additions[f"{left.lower()}_to_{right.lower()}"] = safe_divide(ext[left], ext[right])
                    additions[f"{right.lower()}_to_{left.lower()}"] = safe_divide(ext[right], ext[left])
        for ext_col in ext_cols:
            clean = ext_col.lower()
            additions[f"{clean}_squared"] = ext[ext_col] ** 2
            additions[f"{clean}_cubed"] = ext[ext_col] ** 3
            if "AMT_CREDIT" in frame:
                additions[f"{clean}_to_credit"] = safe_divide(ext[ext_col], frame["AMT_CREDIT"])
            if "age_years" in frame:
                additions[f"{clean}_to_age"] = safe_divide(ext[ext_col], frame["age_years"])
        if "AMT_CREDIT" in frame:
            additions["external_sources_mean_to_credit"] = safe_divide(additions["external_sources_mean"], frame["AMT_CREDIT"])
        if "age_years" in frame:
            additions["external_sources_mean_to_age"] = safe_divide(additions["external_sources_mean"], frame["age_years"])
            additions["external_sources_mean_x_age"] = additions["external_sources_mean"] * frame["age_years"]
        for ext_col in ext_cols:
            clean = ext_col.lower()
            if "credit_to_income" in frame:
                additions[f"{clean}_x_credit_to_income"] = ext[ext_col] * frame["credit_to_income"]
            if "annuity_to_income" in frame:
                additions[f"{clean}_x_annuity_to_income"] = ext[ext_col] * frame["annuity_to_income"]
            if "age_years" in frame:
                additions[f"{clean}_x_age"] = ext[ext_col] * frame["age_years"]
            for raw_col in ["DAYS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]:
                if raw_col in frame:
                    additions[f"{clean}_x_{raw_col.lower()}"] = ext[ext_col] * pd.to_numeric(frame[raw_col], errors="coerce")
        for ratio_col in ["credit_to_income", "annuity_to_income", "annuity_to_credit", "goods_to_credit"]:
            if ratio_col in frame:
                additions[f"external_sources_mean_x_{ratio_col}"] = additions["external_sources_mean"] * frame[ratio_col]
                additions[f"external_sources_min_x_{ratio_col}"] = additions["external_sources_min"] * frame[ratio_col]

    if additions:
        frame = pd.concat([frame, pd.DataFrame(additions, index=frame.index)], axis=1)
        additions = {}

    # Document, contact, social features
    document_cols = [col for col in frame.columns if col.startswith("FLAG_DOCUMENT_")]
    if document_cols:
        additions["document_flag_count"] = frame[document_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        additions["no_document_flags"] = additions["document_flag_count"].eq(0).astype(int)
    contact_cols = [col for col in ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"] if col in frame]
    if contact_cols:
        additions["contact_flag_count"] = frame[contact_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    if "OBS_30_CNT_SOCIAL_CIRCLE" in frame and "DEF_30_CNT_SOCIAL_CIRCLE" in frame:
        additions["def_30_social_ratio"] = safe_divide(frame["DEF_30_CNT_SOCIAL_CIRCLE"], frame["OBS_30_CNT_SOCIAL_CIRCLE"])
    if "OBS_60_CNT_SOCIAL_CIRCLE" in frame and "DEF_60_CNT_SOCIAL_CIRCLE" in frame:
        additions["def_60_social_ratio"] = safe_divide(frame["DEF_60_CNT_SOCIAL_CIRCLE"], frame["OBS_60_CNT_SOCIAL_CIRCLE"])

    # Cross-column combinations
    if {"NAME_INCOME_TYPE", "OCCUPATION_TYPE"}.issubset(frame.columns):
        additions["income_type_x_occupation"] = (
            frame["NAME_INCOME_TYPE"].astype("string").fillna("__missing__")
            + "__"
            + frame["OCCUPATION_TYPE"].astype("string").fillna("__missing__")
        ).astype(object)
    if {"NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"}.issubset(frame.columns):
        additions["education_x_family_status"] = (
            frame["NAME_EDUCATION_TYPE"].astype("string").fillna("__missing__")
            + "__"
            + frame["NAME_FAMILY_STATUS"].astype("string").fillna("__missing__")
        ).astype(object)
    if {"REGION_RATING_CLIENT", "age_bin"}.issubset(frame.columns):
        additions["region_rating_x_age_bin"] = (
            frame["REGION_RATING_CLIENT"].astype("string").fillna("__missing__")
            + "__"
            + frame["age_bin"].astype("string").fillna("__missing__")
        ).astype(object)

    if additions:
        frame = pd.concat([frame, pd.DataFrame(additions, index=frame.index)], axis=1)
        additions = {}

    # Frequency encodings
    freq_additions = {}
    for col in [
        "ORGANIZATION_TYPE",
        "OCCUPATION_TYPE",
        "NAME_TYPE_SUITE",
        "income_type_x_occupation",
        "education_x_family_status",
        "region_rating_x_age_bin",
    ]:
        if col in frame:
            freq = frame[col].astype("string").fillna("__missing__").value_counts(normalize=True)
            freq_additions[f"{col.lower()}_frequency"] = frame[col].astype("string").fillna("__missing__").map(freq).astype(float)
    if freq_additions:
        frame = pd.concat([frame, pd.DataFrame(freq_additions, index=frame.index)], axis=1)

    # Building profile + missingness
    building_categorical = {"FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"}
    building_cols = [
        col
        for col in frame.columns
        if col not in building_categorical and (col.endswith("_AVG") or col.endswith("_MODE") or col.endswith("_MEDI"))
    ]
    profile_features: dict[str, pd.Series] = {}
    if building_cols:
        numeric_building = frame[building_cols].apply(pd.to_numeric, errors="coerce")
        profile_features["building_profile_missing_count"] = numeric_building.isna().sum(axis=1)
        profile_features["building_profile_missing_ratio"] = numeric_building.isna().mean(axis=1)
        profile_features["building_profile_mean"] = numeric_building.mean(axis=1)
        profile_features["building_profile_std"] = numeric_building.std(axis=1)

    profile_frame = pd.DataFrame(profile_features, index=frame.index)
    frame_for_missingness = pd.concat([frame, profile_frame], axis=1) if profile_features else frame
    missingness_features = pd.DataFrame(
        {
            "missingness_count": frame_for_missingness.isna().sum(axis=1),
            "missingness_ratio": frame_for_missingness.isna().mean(axis=1),
        },
        index=frame.index,
    )
    frame = pd.concat([frame, profile_frame, missingness_features], axis=1)

    numeric_cols = frame.select_dtypes(include=[np.number]).columns
    frame[numeric_cols] = frame[numeric_cols].replace([np.inf, -np.inf], np.nan)
    for col in frame.select_dtypes(include=["string"]).columns:
        frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)
    return frame
