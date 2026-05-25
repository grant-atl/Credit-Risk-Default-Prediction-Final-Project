# Credit Risk Default Prediction

## TL;DR Findings

We built a Home Credit default-risk model to rank loan applicants by repayment-difficulty risk using the full relational Kaggle dataset.

Our selected XGBoost model reached `0.7949` validation ROC-AUC and `0.8002` frozen-test ROC-AUC, slightly above the `0.7947` UCI reference benchmark on the frozen test split. Average precision on the frozen test split was `0.2962`, compared with an `8.1%` base default rate.

The strongest result was ranking lift: the top `20%` highest-risk applicants captured `59.5%` of repayment-difficulty cases. This shows that the model successfully concentrates risk in the highest-scored applicant groups.

Main takeaway: the selected final model performed competitively against the benchmark and produced a clear, useful ranking of applicant default risk.

The selected May 3rd model result artifacts are in `May 3rd Model (Final Selected)/`. Fresh runs write new outputs to `home_credit_project/results/`, which is ignored by Git so new experiments stay separate from the selected final model artifacts.

## Data

Raw data is not included in this repo. Download the Home Credit Default Risk data from Kaggle after joining the competition, then place these files in the repo root:

```text
application_train.csv
application_test.csv
bureau.csv
bureau_balance.csv
previous_application.csv
POS_CASH_balance.csv
installments_payments.csv
credit_card_balance.csv
sample_submission.csv
HomeCredit_columns_description.csv
```

## Run

Install dependencies:

```bash
python3 -m pip install -r requirements_home_credit.txt
```

Run tests:

```bash
python3 -m pytest home_credit_project/tests
```

Run a quick sample model:

```bash
python3 -m home_credit_project.src.train \
  --data-dir . \
  --results-dir home_credit_project/results \
  --feature-set application_only \
  --models logistic \
  --sample-rows 5000 \
  --quick \
  --seed 42
```

Run to replicate our selected final model:

```bash
python3 -m home_credit_project.src.train \
  --data-dir . \
  --results-dir home_credit_project/results \
  --feature-set all_relational \
  --models xgboost \
  --cache \
  --ext-source-imputation \
  --target-encoding \
  --feature-selection \
  --corr-threshold 0.98 \
  --tune \
  --tuner optuna \
  --n-trials 20 \
  --cv-folds 3 \
  --calibration platt \
  --shap-sample-size 2000 \
  --bootstrap-samples 1000 \
  --seed 42
```
