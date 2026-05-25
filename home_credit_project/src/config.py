from __future__ import annotations

from pathlib import Path


RANDOM_STATE = 42
PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PACKAGE_DIR.parent
DEFAULT_DATA_DIR = REPO_DIR / "data" / "home_credit"
RESULTS_DIR = PACKAGE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

REQUIRED_FILES = {
    "application_train": "application_train.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
    "pos_cash_balance": "POS_CASH_balance.csv",
    "credit_card_balance": "credit_card_balance.csv",
    "column_descriptions": "HomeCredit_columns_description.csv",
}

DAYS_EMPLOYED_ANOMALY = 365243
VALIDATION_SWITCH_ROC_AUC = 0.80

DIRECT_SENSITIVE_COLUMNS = [
    "CODE_GENDER",
    "DAYS_BIRTH",
    "age_years",
    "age_bin",
]

FAIRNESS_AUDIT_ATTRIBUTES = [
    "CODE_GENDER",
    "age_bin",
    "income_bin",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_INCOME_TYPE",
    "NAME_HOUSING_TYPE",
    "REGION_RATING_CLIENT",
    "external_sources_missing_count",
    "bureau_has_history",
    "prev_has_history",
    "inst_has_history",
    "pos_has_history",
    "cc_has_history",
]
