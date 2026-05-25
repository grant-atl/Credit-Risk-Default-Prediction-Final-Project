import numpy as np
import pandas as pd

from home_credit_project.src.features_installments import aggregate_installments_payments
from home_credit_project.src.features_previous import aggregate_previous_application


def test_installment_aggregation_creates_late_and_underpaid_features(tmp_path):
    path = tmp_path / "installments_payments.csv"
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "SK_ID_PREV": [10, 10, 20],
            "NUM_INSTALMENT_VERSION": [1, 1, 1],
            "NUM_INSTALMENT_NUMBER": [1, 2, 1],
            "DAYS_INSTALMENT": [-10, -5, -10],
            "DAYS_ENTRY_PAYMENT": [-9, -8, -10],
            "AMT_INSTALMENT": [100.0, 100.0, 50.0],
            "AMT_PAYMENT": [80.0, 120.0, 50.0],
        }
    ).to_csv(path, index=False)

    agg = aggregate_installments_payments(path, chunksize=2)

    row = agg.set_index("SK_ID_CURR").loc[1]
    assert row["inst_row_count"] == 2
    assert row["inst_inst_paid_late_sum"] == 1
    assert row["inst_inst_underpaid_sum"] == 1


def test_previous_aggregation_has_one_row_per_current_id(tmp_path):
    path = tmp_path / "previous_application.csv"
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "AMT_ANNUITY": [10.0, 20.0, 30.0],
            "AMT_APPLICATION": [100.0, 200.0, 300.0],
            "AMT_CREDIT": [90.0, 180.0, 330.0],
            "AMT_DOWN_PAYMENT": [10.0, 20.0, np.nan],
            "AMT_GOODS_PRICE": [100.0, 200.0, 300.0],
            "DAYS_DECISION": [-10, -20, -30],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved"],
        }
    ).to_csv(path, index=False)

    agg = aggregate_previous_application(path)

    assert agg["SK_ID_CURR"].is_unique
    assert set(agg["SK_ID_CURR"]) == {1, 2}
    assert "prev_NAME_CONTRACT_STATUS_approved_count" in agg

