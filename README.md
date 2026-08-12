# Telco Customer Churn — Retention Call List

machine learning project. A subscription business can only phone ~200 customers a month to try to retain them — this notebook builds a model that ranks currently active customers by risk of leaving, so the retention team knows who to call first.

Dataset: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Result

Logistic Regression, trained on scaled + one-hot-encoded features:

| | Accuracy |
|---|---|
| Baseline ("always predict no churn") | 73.46% |
| Model | 80.55% |

Confusion matrix on the test set: `[[926, 109], [165, 209]]`

## What I think is actually worth reading here

Not the accuracy number, it's fairly ordinary. The more interesting parts are the mistakes:

- **A data quality check that had a real explanation.** 11 rows had a blank `TotalCharges`. Turned out all 11 had `tenure == 0` — brand new customers who genuinely hadn't been billed yet. Filled with 0, not the column average, because that's what's actually true.
- **I shipped a broken version of the deliverable before catching it myself.** My first ranked list took the test set's top 200 by predicted risk — but 145 of those 200 had already churned. You can't call someone who's already gone. Fixed by scoring only currently-active customers instead.
- **The model's real weakness isn't visible in the accuracy score.** It catches 89.5% of customers who stay, but only 55.9% of customers who actually leave — and the ones it misses are a specific, identifiable group: long-tenure, contracted customers who leave anyway, despite looking loyal on paper. The full breakdown is in the notebook.
- **A setting that looked like a big deal turned out not to matter.** `class_weight='balanced'` moved the confusion matrix a lot (accuracy dropped, but missed leavers nearly halved), but barely changed which customers ended up in the actual top-200 ranked list. Worth knowing before trusting a metric that isn't the one you're actually shipping.

## Files

- `churn_prediction.ipynb` — full analysis: data cleaning, exploration, train/test split, model training, evaluation, and the final ranked list
- `top_200_customers_to_call.csv` — the actual deliverable: 200 currently-active customers ranked by predicted churn risk

## What I'd do differently

Compare against a second model type (Random Forest), properly tune the decision threshold against the actual cost of each mistake rather than the default 50%, and dig into *why* the long-tenure churners are leaving — nothing in this dataset explains that, which is a real limit on what this model can ever catch.
