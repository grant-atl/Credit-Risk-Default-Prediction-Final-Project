from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import DEFAULT_DATA_DIR, REQUIRED_FILES, RESULTS_DIR, TARGET_COLUMN
from .data import sample_training_rows, write_data_setup
from .evaluate import top_k_capture_rates
from .feature_matrix import FEATURE_SETS, build_feature_matrix
from .models import build_model, prepare_model_frame
from .split import train_validation_frozen_test_split
from .thresholding import find_best_threshold, evaluate_at_threshold
from .utils import log, markdown_table


DEFAULT_ABLATION_SETS = [
    "application_only",
    "application_plus_bureau",
    "application_plus_previous",
    "application_plus_installments",
    "application_plus_pos_cash",
    "application_plus_credit_card",
    "all_relational",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Home Credit feature-group ablations.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, default=DEFAULT_ABLATION_SETS)
    parser.add_argument("--model", default="lightgbm")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=500_000)
    return parser.parse_args()


def _required_keys(feature_set: str) -> list[str]:
    keys = ["application_train"]
    if "bureau" in feature_set or feature_set == "all_relational":
        keys.extend(["bureau", "bureau_balance"])
    if "previous" in feature_set or feature_set == "all_relational":
        keys.append("previous_application")
    if "installments" in feature_set or feature_set == "all_relational":
        keys.append("installments_payments")
    if "pos_cash" in feature_set or feature_set == "all_relational":
        keys.append("pos_cash_balance")
    if "credit_card" in feature_set or feature_set == "all_relational":
        keys.append("credit_card_balance")
    return keys


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    log(f"ablation: start model={args.model} feature_sets={' '.join(args.feature_sets)} quick={args.quick} seed={args.seed}")
    raw_path = args.data_dir / REQUIRED_FILES["application_train"]
    if not raw_path.exists():
        write_data_setup([raw_path], args.data_dir)
        print(f"Missing {raw_path}; wrote DATA_SETUP.md")
        return

    raw = pd.read_csv(raw_path)
    raw = sample_training_rows(raw, args.sample_rows, args.seed)
    y = raw[TARGET_COLUMN].astype(int)
    application = raw.drop(columns=[TARGET_COLUMN])
    rows = []
    for feature_set in args.feature_sets:
        started = time.time()
        missing = [args.data_dir / REQUIRED_FILES[key] for key in _required_keys(feature_set) if not (args.data_dir / REQUIRED_FILES[key]).exists()]
        if missing:
            rows.append({"feature_set": feature_set, "model": args.model, "status": "skipped", "reason": "; ".join(map(str, missing))})
            continue
        log(f"ablation: building {feature_set} with {args.model}")
        matrix = build_feature_matrix(application, args.data_dir, feature_set=feature_set, chunksize=args.chunksize, cache=args.cache)
        log(f"ablation: {feature_set} matrix rows={matrix.shape[0]:,} columns={matrix.shape[1]:,}")
        splits = train_validation_frozen_test_split(matrix, y, seed=args.seed)
        X_train = prepare_model_frame(splits["X_train"])
        X_validation = prepare_model_frame(splits["X_validation"])
        X_test = prepare_model_frame(splits["X_frozen_test"])
        log(f"ablation: fitting {args.model} on {feature_set} features={X_train.shape[1]:,}")
        model = build_model(args.model, X_train, splits["y_train"], quick=args.quick, seed=args.seed)
        model.fit(X_train, splits["y_train"])
        val_proba = model.predict_proba(X_validation)[:, 1]
        test_proba = model.predict_proba(X_test)[:, 1]
        threshold = find_best_threshold(splits["y_validation"], val_proba, metric="f1")
        threshold_metrics = evaluate_at_threshold(splits["y_frozen_test"], test_proba, threshold)
        capture = top_k_capture_rates(splits["y_frozen_test"], test_proba, ks=(0.20,))
        rows.append(
            {
                "feature_set": feature_set,
                "model": args.model,
                "status": "ok",
                "n_features": X_train.shape[1],
                "validation_roc_auc": roc_auc_score(splits["y_validation"], val_proba),
                "validation_average_precision": average_precision_score(splits["y_validation"], val_proba),
                "frozen_test_roc_auc": roc_auc_score(splits["y_frozen_test"], test_proba),
                "frozen_test_average_precision": average_precision_score(splits["y_frozen_test"], test_proba),
                "top_20pct_capture_rate": capture["top_20pct_capture_rate"],
                **threshold_metrics,
            }
        )
        log(
            f"ablation: finished {feature_set} "
            f"validation_roc_auc={rows[-1]['validation_roc_auc']:.4f} "
            f"frozen_test_roc_auc={rows[-1]['frozen_test_roc_auc']:.4f} "
            f"elapsed_seconds={time.time() - started:.1f}"
        )

    report = pd.DataFrame(rows)
    report.to_csv(args.results_dir / "feature_group_ablation.csv", index=False)
    (args.results_dir / "feature_group_ablation.md").write_text("# Feature Group Ablation\n\n" + markdown_table(report) + "\n")
    log(f"ablation: wrote {args.results_dir / 'feature_group_ablation.csv'}")


if __name__ == "__main__":
    main()
