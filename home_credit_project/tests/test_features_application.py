import numpy as np
import pandas as pd

from home_credit_project.src.features_application import make_application_features


def test_application_features_handle_ratios_and_days_employed_anomaly():
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "CODE_GENDER": ["F", "XNA"],
            "AMT_CREDIT": [100.0, 200.0],
            "AMT_INCOME_TOTAL": [50.0, 100.0],
            "AMT_ANNUITY": [10.0, 20.0],
            "AMT_GOODS_PRICE": [80.0, 160.0],
            "CNT_CHILDREN": [0, 1],
            "CNT_FAM_MEMBERS": [1.0, 2.0],
            "DAYS_BIRTH": [-3652, -7305],
            "DAYS_EMPLOYED": [365243, -365],
            "DAYS_LAST_PHONE_CHANGE": [-100, -200],
            "OWN_CAR_AGE": [np.nan, 5.0],
            "FLAG_OWN_CAR": ["Y", "N"],
            "FLAG_EMP_PHONE": [1, 1],
            "FLAG_DOCUMENT_2": [0, 0],
            "FLAG_DOCUMENT_3": [0, 1],
            "EXT_SOURCE_1": [0.1, np.nan],
            "EXT_SOURCE_2": [0.2, 0.4],
            "EXT_SOURCE_3": [0.3, 0.6],
        }
    )

    features = make_application_features(frame)

    assert features.loc[0, "DAYS_EMPLOYED_ANOMALY"] == 1
    assert np.isnan(features.loc[0, "DAYS_EMPLOYED"])
    assert np.isclose(features.loc[0, "credit_to_income"], 2.0)
    assert np.isclose(features.loc[1, "children_ratio"], 0.5)
    assert features.loc[0, "own_car_age_missing_flag"] == 1
    assert features.loc[0, "emp_phone_without_employment_flag"] == 1
    assert features.loc[0, "no_document_flags"] == 1
    assert "external_sources_mean" in features
    assert features.loc[1, "CODE_GENDER"] is np.nan or pd.isna(features.loc[1, "CODE_GENDER"])
