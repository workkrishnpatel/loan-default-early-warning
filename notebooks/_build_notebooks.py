#!/usr/bin/env python3
"""Build the five project notebooks with hyphen free markdown narrative."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def md(text: str) -> dict:
    # Enforce no hyphens in markdown narrative at build time
    if "-" in text:
        raise ValueError(f"Hyphen found in markdown: {text!r}")
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    if not text.endswith("\n"):
        text = text + "\n"
    lines = text.splitlines(keepends=True)
    return lines


def nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


HEADER = """# Loan Default Early Warning

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay
"""


def write(name: str, cells: list[dict]) -> None:
    path = OUT / name
    path.write_text(json.dumps(nb(cells), indent=2), encoding="utf-8")
    print(f"Wrote {path}")


def build_01() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 01: Exploratory Data Analysis\n\n"
            + "This notebook profiles early delinquency, roll to default, tenure, product mix, and DPD stages. "
            + "The goal is to surface payment stress patterns before modeling."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import SEED, FIGURES_DIR
from src.preprocess import (
    load_accounts,
    load_payments,
    clean_accounts,
    clean_payments,
    build_modeling_frame,
)
from src.plots import (
    plot_default_by_product,
    plot_tenure_distribution,
    plot_dpd_box,
    plot_dpd_stage_mix,
)

sns.set_theme(style="whitegrid")
print("SEED", SEED)
"""
        ),
        md(
            "## Load raw tables\n\n"
            "Account profiles carry product, plan, tenure, and balance fields. "
            "Payment logs carry monthly DPD stages and delinquency status."
        ),
        code(
            """accounts = clean_accounts(load_accounts())
payments = clean_payments(load_payments())
print(accounts.shape, payments.shape)
accounts.head()
"""
        ),
        md(
            "## Roll rates and product mix\n\n"
            "Compare roll to default rates across product types and summarize early delinquency prevalence."
        ),
        code(
            """early_rate = accounts["early_delinquency"].mean()
roll_rate = accounts["rolled_to_default"].mean()
print(f"Early delinquency rate: {early_rate:.3f}")
print(f"Roll to default rate: {roll_rate:.3f}")
display(accounts.groupby("product_type", observed=True)["rolled_to_default"].agg(["count", "mean"]))
plot_default_by_product(accounts)
plot_dpd_stage_mix(payments)
"""
        ),
        md(
            "## Tenure and balance stress\n\n"
            "Early tenure cohorts often roll faster. High utilization and prior delinquency are early warning signals."
        ),
        code(
            """plot_tenure_distribution(accounts)
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=accounts, x="rolled_to_default", y="utilization", ax=ax)
ax.set_title("Utilization by roll to default status")
plt.show()
"""
        ),
        md(
            "## Payment behavior snapshot\n\n"
            "Join to aggregated payment features and compare mean DPD for active versus rolled accounts."
        ),
        code(
            """frame = build_modeling_frame()
print(frame[["mean_dpd", "dpd_trend", "pay_ratio", "rolled_to_default"]].groupby("rolled_to_default").mean())
plot_dpd_box(frame)
frame.describe().T.head(15)
"""
        ),
        md(
            "## EDA takeaways\n\n"
            "* Credit Card and SME products tend to show higher roll rates than Auto or Home Equity.\n"
            "* Short tenure windows concentrate more early delinquency.\n"
            "* Rising DPD trend and falling pay ratio align with higher roll risk.\n"
            "* Utilization and prior delinquency rise among accounts that roll to default."
        ),
    ]
    write("01_exploratory_data_analysis.ipynb", cells)


def build_02() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 02: Preprocessing and Feature Engineering\n\n"
            + "This notebook cleans raw tables, aggregates monthly payment logs, builds modeling features, "
            + "and constructs tenure survival cohort curves by product type."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, PROCESSED_DIR, SEED
from src.preprocess import build_modeling_frame
from src.features import (
    cohort_survival_table,
    tenure_bucket,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.plots import plot_cohort_curves, plot_correlation_heatmap

print("SEED", SEED)
"""
        ),
        md(
            "## Build the modeling frame\n\n"
            "Account rows are joined to payment aggregates such as mean DPD, recent trend, pay ratio, and stage months."
        ),
        code(
            """frame = build_modeling_frame()
frame["tenure_bucket"] = tenure_bucket(frame["tenure_months"])
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
frame.to_csv(FEATURES_CSV, index=False)
print(frame.shape)
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", list(CATEGORICAL_FEATURES))
frame.head()
"""
        ),
        md(
            "## Tenure survival cohort curves\n\n"
            "For each product type, track the share not yet rolled across tenure months among accounts that reached that month."
        ),
        code(
            """cohort = cohort_survival_table(frame)
cohort.to_csv(PROCESSED_DIR / "cohort_survival.csv", index=False)
plot_cohort_curves(cohort)
cohort.head(12)
"""
        ),
        md(
            "## Feature relationships\n\n"
            "Inspect correlations among tenure, DPD stress, pay ratio, utilization, balance, and the roll label."
        ),
        code(
            """cols = [
    "tenure_months",
    "mean_dpd",
    "dpd_trend",
    "pay_ratio",
    "utilization",
    "prior_delinq_count",
    "current_balance",
    "rolled_to_default",
]
plot_correlation_heatmap(frame, cols)
frame.groupby("tenure_bucket", observed=True)["rolled_to_default"].mean()
"""
        ),
        md(
            "## Preprocessing takeaways\n\n"
            "* DPD trend and recent pay ratio capture payment stress near roll.\n"
            "* Tenure buckets separate early risk from mature accounts.\n"
            "* Cohort curves show product specific survival shapes useful for collections strategy design."
        ),
    ]
    write("02_data_preprocessing_and_feature_engineering.ipynb", cells)


def build_03() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 03: Model Training and Comparison\n\n"
            + "Train a class balanced logistic regression as the primary interpretable roll risk model. "
            + "Compare against random forest and gradient boosting on held out metrics."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, PROCESSED_DIR, SEED
from src.features import split_xy, feature_importance_from_logistic
from src.model import (
    build_logistic,
    build_random_forest,
    build_gradient_boosting,
    fit_and_score,
    save_model,
)
from src.plots import plot_roc, plot_confusion, plot_coefficient_bars, plot_model_comparison

print("SEED", SEED)
"""
        ),
        md(
            "## Train and test split\n\n"
            "Use a stratified split so roll prevalence matches across partitions."
        ),
        code(
            """frame = pd.read_csv(FEATURES_CSV)
for col in [
    "product_type",
    "payment_plan",
    "region",
    "income_band",
    "credit_score_band",
    "employment_type",
]:
    frame[col] = frame[col].astype(str)

X_train, X_test, y_train, y_test = split_xy(frame)
print(X_train.shape, X_test.shape, y_train.mean(), y_test.mean())
"""
        ),
        md(
            "## Fit models\n\n"
            "Logistic regression supplies signed coefficients. Tree ensembles provide a performance reference."
        ),
        code(
            """logistic, logistic_metrics, logistic_proba = fit_and_score(
    build_logistic(), X_train, y_train, X_test, y_test
)
rf, rf_metrics, _ = fit_and_score(
    build_random_forest(), X_train, y_train, X_test, y_test
)
gb, gb_metrics, _ = fit_and_score(
    build_gradient_boosting(), X_train, y_train, X_test, y_test
)

metrics_map = {
    "Logistic": logistic_metrics,
    "Random forest": rf_metrics,
    "Gradient boosting": gb_metrics,
}
pd.DataFrame(metrics_map).T
"""
        ),
        md(
            "## Interpretation and diagnostics\n\n"
            "Review ROC, confusion counts, and the largest absolute logistic coefficients."
        ),
        code(
            """save_model(logistic)
importance = feature_importance_from_logistic(logistic, [])
importance.to_csv(PROCESSED_DIR / "logistic_coefficients.csv", index=False)
plot_roc(y_test, logistic_proba, label="Logistic regression")
plot_confusion(y_test, logistic_proba, threshold=0.5)
plot_coefficient_bars(importance)
plot_model_comparison(metrics_map)
importance.head(15)
"""
        ),
        md(
            "## Modeling takeaways\n\n"
            "* Logistic regression remains the reporting model because coefficients are easy to explain to collections operators.\n"
            "* Tree models may edge discrimination slightly; gaps should be weighed against interpretability needs.\n"
            "* DPD progression, pay ratio decay, and short tenure typically rank among top risk drivers."
        ),
    ]
    write("03_model_training_and_evaluation.ipynb", cells)


def build_04() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 04: Collections Budget and Cure Offer ROI\n\n"
            + "Translate roll probabilities into expected loss impact. Score cure offers and allocate a fixed "
            + "collections budget to the highest net value accounts."
        ),
        code(
            """from pathlib import Path
import sys
import pandas as pd
import joblib

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import FEATURES_CSV, PROCESSED_DIR, OUTPUTS_DIR, SEED
from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, tenure_bucket
from src.roi import (
    intervention_scenarios,
    score_offers,
    allocate_budget,
    prioritize_segments,
)
from src.plots import plot_budget_frontier, plot_segment_priority

print("SEED", SEED)
"""
        ),
        md(
            "## Score accounts\n\n"
            "Load the fitted logistic model and attach roll probabilities to the feature table."
        ),
        code(
            """frame = pd.read_csv(FEATURES_CSV)
for col in [
    "product_type",
    "payment_plan",
    "region",
    "income_band",
    "credit_score_band",
    "employment_type",
]:
    frame[col] = frame[col].astype(str)
if "tenure_bucket" not in frame.columns:
    frame["tenure_bucket"] = tenure_bucket(frame["tenure_months"])

model = joblib.load(OUTPUTS_DIR / "default_logistic.joblib")
feature_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
frame["default_prob"] = model.predict_proba(frame[feature_cols])[:, 1]
frame[["account_id", "current_balance", "default_prob", "rolled_to_default"]].head()
"""
        ),
        md(
            "## Cure offer catalog and expected value\n\n"
            "Each offer has a cost and an assumed relative cure rate. Expected loss avoided uses balance times a recovery rate."
        ),
        code(
            """offers = score_offers(frame["default_prob"], frame["current_balance"])
offers.to_csv(PROCESSED_DIR / "offer_scores.csv", index=False)
display(intervention_scenarios())
offers
"""
        ),
        md(
            "## Budget frontier\n\n"
            "Sweep budgets and record expected net value under the best average offer."
        ),
        code(
            """best = offers.iloc[0]
budgets = [25000, 50000, 100000, 200000, 400000]
rows = []
for b in budgets:
    alloc = allocate_budget(
        risk_prob=frame["default_prob"],
        current_balance=frame["current_balance"],
        account_ids=frame["account_id"],
        budget=float(b),
        cost_per_account=float(best["cost_per_account"]),
        cure_rate=float(best["relative_cure_rate"]),
        recovery_rate=0.22,
    )
    rows.append({
        "budget": b,
        "expected_net": alloc["expected_net"],
        "expected_loss_avoided": alloc["expected_loss_avoided"],
        "n_treated": alloc["n_treated"],
        "roi": alloc["roi"],
    })
frontier = pd.DataFrame(rows)
frontier.to_csv(PROCESSED_DIR / "budget_frontier.csv", index=False)
plot_budget_frontier(frontier)
frontier
"""
        ),
        md(
            "## Segment priority\n\n"
            "Rank product and tenure segments by risk weighted balance exposure to guide campaign design."
        ),
        code(
            """segments = prioritize_segments(frame)
segments.to_csv(PROCESSED_DIR / "priority_segments.csv", index=False)
plot_segment_priority(segments)
recommended = allocate_budget(
    risk_prob=frame["default_prob"],
    current_balance=frame["current_balance"],
    account_ids=frame["account_id"],
    budget=100000.0,
    cost_per_account=float(best["cost_per_account"]),
    cure_rate=float(best["relative_cure_rate"]),
    recovery_rate=0.22,
)
recommended
"""
        ),
        md(
            "## ROI takeaways\n\n"
            "* Treat only positive net value accounts; stop when the budget is exhausted.\n"
            "* Higher cure rate offers can win even with higher unit cost if risk and balance are high.\n"
            "* A 100000 USD example budget yields a concrete treated count, spend, and expected net value."
        ),
    ]
    write("04_optimization_and_statistical_analysis.ipynb", cells)


def build_05() -> None:
    cells = [
        md(
            HEADER
            + "\n## Notebook 05: Business Insights and Collections Strategy\n\n"
            + "Consolidate model drivers, cohort patterns, and budget math into a prioritized collections plan "
            + "with quantified loss impact."
        ),
        code(
            """from pathlib import Path
import sys
import json
import pandas as pd

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR, OUTPUTS_DIR, METRICS_PATH, SEED

print("SEED", SEED)
metrics = json.loads(METRICS_PATH.read_text())
coef = pd.read_csv(PROCESSED_DIR / "logistic_coefficients.csv")
segments = pd.read_csv(PROCESSED_DIR / "priority_segments.csv")
frontier = pd.read_csv(PROCESSED_DIR / "budget_frontier.csv")
offers = pd.read_csv(PROCESSED_DIR / "offer_scores.csv")
"""
        ),
        md(
            "## Why accounts roll\n\n"
            "Roll risk rises when DPD climbs, pay ratio decays, tenure is short, utilization is high, "
            "and prior delinquency accumulates. Product type still matters after those controls."
        ),
        code(
            """print("Early delinquency rate:", round(metrics["early_delinquency_rate"], 3))
print("Roll to default rate:", round(metrics["roll_to_default_rate"], 3))
print("Logistic ROC AUC:", round(metrics["models"]["logistic_regression"]["roc_auc"], 3))
coef.head(10)
"""
        ),
        md(
            "## Collections strategy\n\n"
            "Prioritize high risk exposure segments first. Pair early DPD with low cost outreach, "
            "and pair serious delinquency with payment plans or settlement discounts."
        ),
        code(
            """display(segments.head(8))
display(offers)
rec = metrics["recommended_budget_allocation"]
pd.Series(rec)
"""
        ),
        md(
            "## Quantified impact\n\n"
            "Report expected loss avoided and net value under the recommended budget. "
            "Use the frontier to show diminishing returns as spend rises."
        ),
        code(
            """display(frontier)
print(
    f"Recommended spend {rec['spend']:.0f} USD on {rec['n_treated']} accounts "
    f"avoids about {rec['expected_loss_avoided']:.0f} USD in expected loss "
    f"(net {rec['expected_net']:.0f} USD, ROI {rec['roi']:.2f})."
)
"""
        ),
        md(
            "## Executive summary\n\n"
            "* Instrument DPD progression and pay ratio decay as leading roll indicators.\n"
            "* Keep logistic scores as the operator facing risk ranker; monitor tree models as a ceiling check.\n"
            "* Allocate collections budget to positive net value accounts in the top risk exposure segments.\n"
            "* Reestimate cure rates from live experiments and refresh coefficients each quarter."
        ),
    ]
    write("05_business_insights_and_recommendations.ipynb", cells)


if __name__ == "__main__":
    build_01()
    build_02()
    build_03()
    build_04()
    build_05()
