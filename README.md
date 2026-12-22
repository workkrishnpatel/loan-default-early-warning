# Loan Default Early Warning

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay

## Overview

This portfolio project studies early delinquency and roll to default in a collections setting. It joins loan account plans with monthly payment and DPD stage logs, builds tenure style survival cohort curves by product, trains an interpretable logistic risk model, compares tree ensembles, and allocates a fixed collections budget across cure offers to maximize expected loss avoided.

## Business questions

1. Which products and tenure windows show the steepest roll to default rates?
2. How do payment stress, DPD stage progression, utilization, and prior delinquency relate to roll risk?
3. Can an interpretable model rank accounts by roll risk with useful discrimination?
4. Given a collections budget, which cure offer and which accounts maximize expected loss avoided?

## Data

Synthetic data live under `data/raw/` and are created by `data/raw/generate_data.py` with a fixed seed of 42.

* `loan_accounts.csv`: account profiles, product, payment plan, tenure, balances, rates, risk drivers, early delinquency and roll labels
* `payment_logs.csv`: monthly amount due and paid, days past due, DPD stage, delinquency status, contacts, promise to pay flags

Processed feature tables and train or test splits are written to `data/processed/`.

## Synthetic data interview section

Interviewers often ask why a portfolio project uses synthetic data. A strong answer covers purpose, realism, and limits.

**Why synthetic data**

* Banks rarely publish account level payment histories with DPD stages. Synthetic data lets the full pipeline ship publicly without privacy risk.
* A fixed seed makes every metric, figure, and notebook reproducible for interview walkthroughs.
* The generator encodes known collections mechanics: progressive late stages (Current, DPD 30, DPD 60, DPD 90), payment shortfalls, contact intensity, and product specific risk tilts.

**What realism is designed in**

* Product mix across Personal, Auto, Home Equity, Credit Card, and SME with different terms and balances.
* Tenure survival style risk that concentrates early for thin payment habits and later for stressed high balance accounts.
* Behavioral features such as DPD trend, pay ratio decay, promise to pay, and partial payments that collections teams actually monitor.
* Class imbalance on roll to default so precision, recall, and average precision stay meaningful evaluation targets.

**Limits to state clearly**

* Cure rates and recovery rates are scenario assumptions, not estimates from a live experiment.
* There is no bureau refresh history, hardship program flag, or legal action timeline.
* Coefficients show directional drivers under the data generating process; they are not production scorecard points.
* Fairness and adverse action workflows would need protected attribute policy and human review before any live use.

**How to defend the project in an interview**

1. Start from the business decision: who to contact and which cure offer to fund under a budget.
2. Show the cohort survival curves and DPD stage mix as descriptive evidence before modeling.
3. Prefer the logistic model for operator facing explanation; cite tree models as a discrimination ceiling check.
4. Walk the ROI math: expected loss avoided equals roll probability times cure rate times balance times recovery rate, minus offer cost.
5. Close with what you would validate next on real data: calibration by product, save rate lift tests, and capacity constrained dialer queues.

## Repository layout

```
loan_default_early_warning/
  data/raw/
  data/processed/
  notebooks/
  src/
  outputs/figures/
  requirements.txt
  LICENSE
  README.md
```

## Notebooks

1. `01_exploratory_data_analysis.ipynb`: exploratory views of roll risk, tenure, product mix, and DPD stages
2. `02_data_preprocessing_and_feature_engineering.ipynb`: cleaning, joins, feature construction, cohort curves
3. `03_model_training_and_evaluation.ipynb`: logistic regression plus forest and boosting comparison
4. `04_optimization_and_statistical_analysis.ipynb`: cure offer scoring and collections budget allocation
5. `05_business_insights_and_recommendations.ipynb`: prioritized collections strategy and executive takeaways

## Setup

```bash
cd loan_default_early_warning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce results

```bash
python data/raw/generate_data.py
python -m src.run_pipeline
```

The pipeline writes:

* `outputs/metrics.json`
* `outputs/default_logistic.joblib`
* figures under `outputs/figures/`
* processed tables under `data/processed/`

Open the notebooks in order after the pipeline has run, or execute each notebook top to bottom from the project root so `src` imports resolve.

## Method summary

* Cohort survival curves by tenure month and product type
* Feature set combining DPD progression, payment ratios, utilization, and plan fields
* Primary model: class balanced logistic regression for coefficient level interpretation
* Comparison models: random forest and gradient boosting
* ROI layer: expected loss avoided equals roll probability times cure rate times balance times recovery rate, minus offer cost
* Budget allocator: greedy selection of positive net value accounts until the budget is spent

## Resume pointers

1. Built loan early warning cohorts and an interpretable logistic roll risk model with cure offer ROI ranking.
2. Joined account plans to monthly DPD logs to explain roll risk by tenure, product type, and payment stress.
3. Compared logistic, forest, and boosting models; shipped coefficients plus a 100k USD collections budget plan.
4. Quantified expected loss avoided from cure offers using roll probability and recovery rate assumptions carefully.
5. Delivered five notebooks covering EDA, features, models, collections budget optimization, and business insights.

## License

MIT License. Copyright (c) 2026 Krishn Patel.
