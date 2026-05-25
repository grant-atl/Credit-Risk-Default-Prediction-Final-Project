import sys

import pandas as pd

from home_credit_project.src import feature_matrix as feature_matrix_module
from home_credit_project.src.feature_matrix import _safe_cache_name
from home_credit_project.src.train import parse_args
from home_credit_project.src.tune import sample_params


def test_cache_name_uses_id_fingerprint_and_data_dir(tmp_path):
    frame_a = pd.DataFrame({"SK_ID_CURR": [1, 2, 3]})
    frame_b = pd.DataFrame({"SK_ID_CURR": [1, 2, 4]})
    other_dir = tmp_path / "other"
    other_dir.mkdir()

    name_a = _safe_cache_name("application_only", frame_a, tmp_path)
    name_b = _safe_cache_name("application_only", frame_b, tmp_path)
    name_c = _safe_cache_name("application_only", frame_a, other_dir)

    assert name_a != name_b
    assert name_a != name_c


def test_cache_version_hashes_feature_source_files(tmp_path, monkeypatch):
    source = tmp_path / "feature_source.py"
    source.write_text("A = 1\n")
    monkeypatch.setattr(feature_matrix_module, "FEATURE_CACHE_SOURCE_FILES", [str(source)])

    version_a = feature_matrix_module._feature_cache_version()
    source.write_text("A = 2\n")
    version_b = feature_matrix_module._feature_cache_version()

    assert version_a != version_b


def test_quick_mode_does_not_imply_sample_rows(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--quick"])

    args = parse_args()

    assert args.quick is True
    assert args.sample_rows is None


def test_tuning_samples_real_hyperparameters():
    y = pd.Series([0] * 90 + [1] * 10)
    rng_a = __import__("numpy").random.default_rng(1)
    rng_b = __import__("numpy").random.default_rng(2)

    params_a = sample_params("lightgbm", rng_a, y)
    params_b = sample_params("lightgbm", rng_b, y)

    assert params_a != params_b
    assert "num_leaves" in params_a
    assert "reg_lambda" in params_a
    assert "scale_pos_weight" in params_a
