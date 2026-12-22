"""
Load, clean, and join raw loan default early warning tables.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import LOAN_ACCOUNTS_CSV, PAYMENT_LOGS_CSV


def load_accounts(path: Path | None = None) -> pd.DataFrame:
    """Load loan account profiles and plan fields."""
    path = path or LOAN_ACCOUNTS_CSV
    df = pd.read_csv(path, parse_dates=["origination_date"])
    df["account_id"] = df["account_id"].astype(str)
    for col in [
        "product_type",
        "payment_plan",
        "region",
        "income_band",
        "credit_score_band",
        "employment_type",
    ]:
        df[col] = df[col].astype("category")
    return df


def load_payments(path: Path | None = None) -> pd.DataFrame:
    """Load monthly payment and delinquency status logs."""
    path = path or PAYMENT_LOGS_CSV
    df = pd.read_csv(path)
    df["account_id"] = df["account_id"].astype(str)
    df["dpd_bucket"] = df["dpd_bucket"].astype("category")
    df["delinquency_status"] = df["delinquency_status"].astype("category")
    return df


def clean_accounts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop impossible rows and cast labels."""
    out = df.copy()
    out = out[out["tenure_months"] >= 1]
    out = out[out["original_balance"] > 0]
    out = out[out["current_balance"] > 0]
    out = out[out["monthly_payment"] > 0]
    out["collateral_flag"] = out["collateral_flag"].fillna(0).astype(int)
    out["prior_delinq_count"] = out["prior_delinq_count"].fillna(0).astype(int)
    out["inquiries_6m"] = out["inquiries_6m"].fillna(0).astype(int)
    out["utilization"] = out["utilization"].fillna(0.0).clip(0, 2.0)
    out["early_delinquency"] = out["early_delinquency"].astype(int)
    out["rolled_to_default"] = out["rolled_to_default"].astype(int)
    return out.reset_index(drop=True)


def clean_payments(df: pd.DataFrame) -> pd.DataFrame:
    """Clamp payment metrics to plausible ranges."""
    out = df.copy()
    out["amount_due"] = out["amount_due"].clip(lower=0)
    out["amount_paid"] = out["amount_paid"].clip(lower=0)
    out["days_past_due"] = out["days_past_due"].clip(lower=0)
    out["outstanding_balance"] = out["outstanding_balance"].clip(lower=0)
    out["contact_attempts"] = out["contact_attempts"].clip(0, 30)
    out["promise_to_pay"] = out["promise_to_pay"].fillna(0).astype(int)
    out["partial_payment"] = out["partial_payment"].fillna(0).astype(int)
    return out.reset_index(drop=True)


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """Roll monthly logs into account level payment and DPD features."""
    g = payments.groupby("account_id", as_index=False)
    agg = g.agg(
        months_logged=("month_index", "max"),
        mean_amount_due=("amount_due", "mean"),
        mean_amount_paid=("amount_paid", "mean"),
        mean_dpd=("days_past_due", "mean"),
        max_dpd=("days_past_due", "max"),
        std_dpd=("days_past_due", "std"),
        mean_balance=("outstanding_balance", "mean"),
        total_contacts=("contact_attempts", "sum"),
        promise_rate=("promise_to_pay", "mean"),
        partial_pay_rate=("partial_payment", "mean"),
        months_dpd30=("days_past_due", lambda s: int((s >= 30).sum())),
        months_dpd60=("days_past_due", lambda s: int((s >= 60).sum())),
        months_dpd90=("days_past_due", lambda s: int((s >= 90).sum())),
    )
    agg["std_dpd"] = agg["std_dpd"].fillna(0.0)
    agg["pay_ratio"] = (agg["mean_amount_paid"] / agg["mean_amount_due"].clip(lower=1e-6)).clip(
        0, 2.0
    )

    recent_rows = []
    for aid, group in payments.groupby("account_id"):
        recent_rows.append(_recent_vs_prior(aid, group))
    recent = pd.DataFrame(recent_rows)
    return agg.merge(recent, on="account_id", how="left")


def _recent_vs_prior(account_id: str, group: pd.DataFrame) -> dict:
    """Compare last three months of DPD and payment ratio to prior history."""
    g = group.sort_values("month_index").copy()
    g["pay_ratio_m"] = g["amount_paid"] / g["amount_due"].clip(lower=1e-6)
    if len(g) == 1:
        return {
            "account_id": account_id,
            "recent_mean_dpd": float(g["days_past_due"].iloc[-1]),
            "prior_mean_dpd": float(g["days_past_due"].iloc[-1]),
            "dpd_trend": 0.0,
            "recent_pay_ratio": float(g["pay_ratio_m"].iloc[-1]),
            "prior_pay_ratio": float(g["pay_ratio_m"].iloc[-1]),
            "pay_trend": 0.0,
        }
    recent = g.tail(min(3, len(g)))
    prior = g.iloc[: max(1, len(g) - len(recent))]
    recent_dpd = float(recent["days_past_due"].mean())
    prior_dpd = float(prior["days_past_due"].mean())
    recent_pay = float(recent["pay_ratio_m"].mean())
    prior_pay = float(prior["pay_ratio_m"].mean())
    return {
        "account_id": account_id,
        "recent_mean_dpd": recent_dpd,
        "prior_mean_dpd": prior_dpd,
        "dpd_trend": recent_dpd - prior_dpd,
        "recent_pay_ratio": recent_pay,
        "prior_pay_ratio": prior_pay,
        "pay_trend": recent_pay - prior_pay,
    }


def build_modeling_frame(
    accounts: pd.DataFrame | None = None,
    payments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join cleaned accounts with aggregated payment features."""
    acc = clean_accounts(accounts if accounts is not None else load_accounts())
    pay = clean_payments(payments if payments is not None else load_payments())
    beh = aggregate_payments(pay)
    frame = acc.merge(beh, on="account_id", how="left")

    eng_cols = [
        "months_logged",
        "mean_amount_due",
        "mean_amount_paid",
        "mean_dpd",
        "max_dpd",
        "std_dpd",
        "mean_balance",
        "total_contacts",
        "promise_rate",
        "partial_pay_rate",
        "months_dpd30",
        "months_dpd60",
        "months_dpd90",
        "pay_ratio",
        "recent_mean_dpd",
        "prior_mean_dpd",
        "dpd_trend",
        "recent_pay_ratio",
        "prior_pay_ratio",
        "pay_trend",
    ]
    for c in eng_cols:
        if c not in frame.columns:
            frame[c] = 0.0
        frame[c] = frame[c].fillna(0.0)

    frame["balance_to_original"] = frame["current_balance"] / frame["original_balance"].clip(
        lower=1.0
    )
    frame["payment_to_balance"] = frame["monthly_payment"] / frame["current_balance"].clip(
        lower=1.0
    )
    frame["tenure_share"] = frame["tenure_months"] / frame["term_months"].clip(lower=1)
    frame["contacts_per_month"] = frame["total_contacts"] / frame["tenure_months"].clip(lower=1)
    frame["dpd30_share"] = frame["months_dpd30"] / frame["months_logged"].clip(lower=1)
    return frame
