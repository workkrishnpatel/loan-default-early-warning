"""
Feature matrix construction and train or test splits.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, TEST_SIZE

NUMERIC_FEATURES: Sequence[str] = (
    "term_months",
    "tenure_months",
    "original_balance",
    "current_balance",
    "interest_rate",
    "monthly_payment",
    "collateral_flag",
    "prior_delinq_count",
    "utilization",
    "inquiries_6m",
    "months_logged",
    "mean_dpd",
    "std_dpd",
    "pay_ratio",
    "promise_rate",
    "partial_pay_rate",
    "months_dpd30",
    "months_dpd60",
    "recent_mean_dpd",
    "prior_mean_dpd",
    "dpd_trend",
    "recent_pay_ratio",
    "prior_pay_ratio",
    "pay_trend",
    "balance_to_original",
    "payment_to_balance",
    "tenure_share",
    "contacts_per_month",
    "dpd30_share",
)

CATEGORICAL_FEATURES: Sequence[str] = (
    "product_type",
    "payment_plan",
    "region",
    "income_band",
    "credit_score_band",
    "employment_type",
)

TARGET = "rolled_to_default"


def select_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Keep modeling columns plus id and target."""
    cols = ["account_id", TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for modeling: {missing}")
    return df[cols].copy()


def make_preprocessor() -> ColumnTransformer:
    """Build a column transformer for numeric and categorical inputs."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )


def split_xy(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train or test split on roll to default labels."""
    frame = select_feature_frame(df)
    y = frame[TARGET].astype(int)
    X = frame.drop(columns=[TARGET])
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def tenure_bucket(months: pd.Series) -> pd.Series:
    """Map tenure months into early, mid, and late buckets."""
    return pd.cut(
        months,
        bins=[0, 6, 12, 24, 100],
        labels=["0to6", "7to12", "13to24", "25plus"],
        right=True,
    )


def cohort_survival_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate survival (not rolled to default) by tenure month and product.

    Among accounts that reached tenure month t, estimate the share that have
    not yet rolled to default by that month. Rolled accounts are assumed to
    fail near the end of their observed tenure.
    """
    rows = []
    for product, g in df.groupby("product_type", observed=True):
        for t in range(1, int(g["tenure_months"].max()) + 1):
            reached = g[g["tenure_months"] >= t]
            if reached.empty:
                continue
            still_ok = reached[
                (reached["rolled_to_default"] == 0)
                | ((reached["rolled_to_default"] == 1) & (reached["tenure_months"] > t))
            ]
            rows.append(
                {
                    "product_type": product,
                    "tenure_month": t,
                    "n_reached": len(reached),
                    "n_surviving": len(still_ok),
                    "survival_rate": len(still_ok) / len(reached),
                }
            )
    return pd.DataFrame(rows)


def feature_importance_from_logistic(
    model, feature_names: Sequence[str]
) -> pd.DataFrame:
    """Absolute coefficient ranking for a fitted logistic pipeline."""
    clf = model.named_steps["clf"]
    pre = model.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    coefs = clf.coef_.ravel()
    out = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }
    ).sort_values("abs_coefficient", ascending=False)
    return out.reset_index(drop=True)
