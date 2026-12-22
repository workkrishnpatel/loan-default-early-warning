#!/usr/bin/env python3
"""
End to end Loan Default Early Warning pipeline: data, features, models, ROI, metrics.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    FEATURES_CSV,
    FIGURES_DIR,
    METRICS_PATH,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    SEED,
    TEST_CSV,
    TRAIN_CSV,
)
from src.features import (  # noqa: E402
    cohort_survival_table,
    feature_importance_from_logistic,
    split_xy,
    tenure_bucket,
)
from src.model import (  # noqa: E402
    build_gradient_boosting,
    build_logistic,
    build_random_forest,
    fit_and_score,
    save_metrics,
    save_model,
)
from src.plots import (  # noqa: E402
    plot_budget_frontier,
    plot_coefficient_bars,
    plot_cohort_curves,
    plot_confusion,
    plot_correlation_heatmap,
    plot_default_by_product,
    plot_dpd_box,
    plot_dpd_stage_mix,
    plot_model_comparison,
    plot_roc,
    plot_segment_priority,
    plot_tenure_distribution,
)
from src.preprocess import build_modeling_frame, load_payments  # noqa: E402
from src.roi import allocate_budget, intervention_scenarios, prioritize_segments, score_offers  # noqa: E402


def ensure_raw_data() -> None:
    """Generate CSVs if missing."""
    import runpy

    acc = ROOT / "data" / "raw" / "loan_accounts.csv"
    pay = ROOT / "data" / "raw" / "payment_logs.csv"
    if not acc.exists() or not pay.exists():
        runpy.run_path(str(ROOT / "data" / "raw" / "generate_data.py"), run_name="__main__")


def _as_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Cast categoricals to strings for sklearn encoders."""
    out = df.copy()
    for col in [
        "product_type",
        "payment_plan",
        "region",
        "income_band",
        "credit_score_band",
        "employment_type",
    ]:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def run() -> dict:
    np.random.seed(SEED)
    ensure_raw_data()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    frame = _as_model_frame(build_modeling_frame())
    frame["tenure_bucket"] = tenure_bucket(frame["tenure_months"])
    frame.to_csv(FEATURES_CSV, index=False)

    payments = load_payments()
    plot_default_by_product(frame)
    plot_tenure_distribution(frame)
    plot_dpd_box(frame)
    plot_dpd_stage_mix(payments)
    corr_cols = [
        "tenure_months",
        "mean_dpd",
        "dpd_trend",
        "pay_ratio",
        "utilization",
        "prior_delinq_count",
        "current_balance",
        "rolled_to_default",
    ]
    plot_correlation_heatmap(frame, corr_cols)

    cohort = cohort_survival_table(frame)
    cohort.to_csv(PROCESSED_DIR / "cohort_survival.csv", index=False)
    plot_cohort_curves(cohort)

    X_train, X_test, y_train, y_test = split_xy(frame)
    X_train = _as_model_frame(X_train)
    X_test = _as_model_frame(X_test)
    train_out = X_train.copy()
    train_out["rolled_to_default"] = y_train.values
    test_out = X_test.copy()
    test_out["rolled_to_default"] = y_test.values
    train_out.to_csv(TRAIN_CSV, index=False)
    test_out.to_csv(TEST_CSV, index=False)

    logistic, logistic_metrics, logistic_proba = fit_and_score(
        build_logistic(), X_train, y_train, X_test, y_test
    )
    rf, rf_metrics, _ = fit_and_score(
        build_random_forest(), X_train, y_train, X_test, y_test
    )
    gb, gb_metrics, _ = fit_and_score(
        build_gradient_boosting(), X_train, y_train, X_test, y_test
    )

    save_model(logistic)
    importance = feature_importance_from_logistic(logistic, [])
    importance.to_csv(PROCESSED_DIR / "logistic_coefficients.csv", index=False)

    plot_roc(y_test, logistic_proba, label="Logistic regression")
    plot_confusion(y_test, logistic_proba, threshold=0.5)
    plot_coefficient_bars(importance)
    plot_model_comparison(
        {
            "Logistic": logistic_metrics,
            "Random forest": rf_metrics,
            "Gradient boosting": gb_metrics,
        }
    )

    feature_cols = [c for c in X_train.columns if c != "account_id"]
    frame_features = _as_model_frame(frame[feature_cols])
    frame["default_prob"] = logistic.predict_proba(frame_features)[:, 1]

    offers = score_offers(frame["default_prob"], frame["current_balance"])
    offers.to_csv(PROCESSED_DIR / "offer_scores.csv", index=False)

    best_offer = offers.iloc[0]
    budgets = [25000, 50000, 100000, 200000, 400000]
    frontier_rows = []
    for b in budgets:
        alloc = allocate_budget(
            risk_prob=frame["default_prob"],
            current_balance=frame["current_balance"],
            account_ids=frame["account_id"],
            budget=float(b),
            cost_per_account=float(best_offer["cost_per_account"]),
            cure_rate=float(best_offer["relative_cure_rate"]),
            recovery_rate=0.22,
        )
        frontier_rows.append(
            {
                "budget": b,
                "expected_net": alloc["expected_net"],
                "expected_loss_avoided": alloc["expected_loss_avoided"],
                "n_treated": alloc["n_treated"],
                "roi": alloc["roi"],
            }
        )
    frontier = pd.DataFrame(frontier_rows)
    frontier.to_csv(PROCESSED_DIR / "budget_frontier.csv", index=False)
    plot_budget_frontier(frontier)

    segments = prioritize_segments(frame)
    segments.to_csv(PROCESSED_DIR / "priority_segments.csv", index=False)
    plot_segment_priority(segments)

    recommended = allocate_budget(
        risk_prob=frame["default_prob"],
        current_balance=frame["current_balance"],
        account_ids=frame["account_id"],
        budget=100000.0,
        cost_per_account=float(best_offer["cost_per_account"]),
        cure_rate=float(best_offer["relative_cure_rate"]),
        recovery_rate=0.22,
    )

    metrics = {
        "seed": SEED,
        "n_accounts": int(len(frame)),
        "n_payment_rows": int(payments.shape[0]),
        "early_delinquency_rate": float(frame["early_delinquency"].mean()),
        "roll_to_default_rate": float(frame["rolled_to_default"].mean()),
        "models": {
            "logistic_regression": logistic_metrics,
            "random_forest": rf_metrics,
            "gradient_boosting": gb_metrics,
        },
        "primary_model": "logistic_regression",
        "top_coefficients": importance.head(10).to_dict(orient="records"),
        "best_offer": best_offer.to_dict(),
        "recommended_budget_allocation": recommended,
        "budget_frontier": frontier_rows,
        "top_segments": segments.head(5).to_dict(orient="records"),
        "intervention_catalog": intervention_scenarios().to_dict(orient="records"),
    }
    save_metrics(metrics)

    # Resume pointers for portfolio (105 to 120 chars, no hyphens in prose)
    pointers = [
        "Built loan early warning cohorts and an interpretable logistic roll risk model with cure offer ROI ranking.",
        "Joined account plans to monthly DPD logs to explain roll risk by tenure, product type, and payment stress.",
        "Compared logistic, forest, and boosting models; shipped coefficients plus a 100k USD collections budget plan.",
        "Quantified expected loss avoided from cure offers using roll probability and recovery rate assumptions carefully.",
        "Delivered five notebooks covering EDA, features, models, collections budget optimization, and business insights.",
    ]
    for i, p in enumerate(pointers, 1):
        assert 105 <= len(p) <= 120, f"pointer {i} length {len(p)}: {p}"
        assert "-" not in p, f"pointer {i} has hyphen: {p}"
    (OUTPUTS_DIR / "resume_pointers.json").write_text(
        json.dumps({"pointers": pointers, "lengths": [len(p) for p in pointers]}, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "metrics_path": str(METRICS_PATH),
                "roll_to_default_rate": metrics["roll_to_default_rate"],
                "logistic_auc": logistic_metrics["roc_auc"],
            },
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    run()
