#!/usr/bin/env python3
"""
Loan Default Early Warning — synthetic data generator.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay

Creates two CSVs under data/raw/:
  1. loan_accounts.csv — accounts, product, tenure, balance, plan fields
  2. payment_logs.csv — monthly payment behavior and DPD stage logs

Progressive late stages: current -> DPD 30 -> DPD 60 -> DPD 90.
Fixed seed ensures reproducibility.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ACCOUNTS = 6000
MAX_MONTHS = 24


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _dpd_bucket(days: int) -> str:
    if days <= 0:
        return "Current"
    if days < 30:
        return "DPD1to29"
    if days < 60:
        return "DPD30"
    if days < 90:
        return "DPD60"
    return "DPD90"


def generate_loan_accounts(rng: np.random.Generator, n: int = N_ACCOUNTS) -> pd.DataFrame:
    """Build loan account table with product, tenure, balance, and risk drivers."""
    products = np.array(["Personal", "Auto", "Home Equity", "Credit Card", "SME"])
    product_probs = np.array([0.32, 0.22, 0.12, 0.24, 0.10])
    regions = np.array(["North", "South", "East", "West", "Central"])
    income_bands = np.array(["Low", "Mid", "High"])
    score_bands = np.array(["Subprime", "Near Prime", "Prime", "Super Prime"])
    employment = np.array(["Salaried", "Self Employed", "Contract", "Gig"])
    payment_plans = np.array(["Standard", "Step Up", "Interest Only", "Balloon"])

    product = rng.choice(products, size=n, p=product_probs)
    region = rng.choice(regions, size=n, p=[0.22, 0.24, 0.18, 0.20, 0.16])
    income_band = rng.choice(income_bands, size=n, p=[0.28, 0.48, 0.24])
    score_band = rng.choice(score_bands, size=n, p=[0.18, 0.27, 0.40, 0.15])
    emp_type = rng.choice(employment, size=n, p=[0.52, 0.22, 0.16, 0.10])
    payment_plan = rng.choice(payment_plans, size=n, p=[0.55, 0.18, 0.15, 0.12])

    term_by_product = {
        "Personal": 36,
        "Auto": 60,
        "Home Equity": 120,
        "Credit Card": 24,
        "SME": 48,
    }
    term_months = np.array([term_by_product[p] for p in product], dtype=int)
    # Observed tenure so far (capped by term)
    tenure_months = np.minimum(
        rng.integers(3, MAX_MONTHS + 1, size=n),
        term_months,
    )

    orig_balance = {
        "Personal": (8000, 45000),
        "Auto": (12000, 65000),
        "Home Equity": (40000, 220000),
        "Credit Card": (1500, 18000),
        "SME": (20000, 150000),
    }
    original_balance = np.array(
        [rng.uniform(*orig_balance[p]) for p in product]
    ).round(2)

    interest_rate = np.clip(
        rng.normal(14.5, 4.5, size=n)
        + np.array(
            [
                {
                    "Subprime": 6.0,
                    "Near Prime": 2.5,
                    "Prime": 0.0,
                    "Super Prime": -2.5,
                }[s]
                for s in score_band
            ]
        ),
        5.5,
        32.0,
    ).round(2)

    # Approximate EMI style installment
    monthly_rate = interest_rate / 100.0 / 12.0
    monthly_payment = (
        original_balance
        * (monthly_rate * (1 + monthly_rate) ** term_months)
        / ((1 + monthly_rate) ** term_months - 1)
    ).round(2)

    # Remaining balance declines with tenure
    remaining_frac = np.clip(1.0 - (tenure_months / term_months) * rng.uniform(0.7, 1.05, size=n), 0.08, 1.0)
    current_balance = (original_balance * remaining_frac).round(2)

    collateral_flag = np.array(
        [{"Personal": 0, "Auto": 1, "Home Equity": 1, "Credit Card": 0, "SME": 0}[p] for p in product]
    )
    prior_delinq_count = rng.poisson(0.45, size=n).clip(0, 8)
    utilization = np.clip(rng.beta(2.2, 2.8, size=n), 0.02, 1.25).round(3)
    inquiries_6m = rng.poisson(1.1, size=n).clip(0, 10)

    # Latent risk for roll to DPD90 / default style outcome
    product_risk = np.array(
        [
            {
                "Personal": 0.10,
                "Auto": 0.06,
                "Home Equity": 0.04,
                "Credit Card": 0.14,
                "SME": 0.12,
            }[p]
            for p in product
        ]
    )
    score_risk = np.array(
        [
            {
                "Subprime": 0.18,
                "Near Prime": 0.10,
                "Prime": 0.04,
                "Super Prime": 0.015,
            }[s]
            for s in score_band
        ]
    )
    income_risk = np.array(
        [{"Low": 0.08, "Mid": 0.03, "High": 0.01}[b] for b in income_band]
    )
    emp_risk = np.array(
        [
            {
                "Salaried": 0.02,
                "Self Employed": 0.06,
                "Contract": 0.05,
                "Gig": 0.09,
            }[e]
            for e in emp_type
        ]
    )
    plan_risk = np.array(
        [
            {
                "Standard": 0.02,
                "Step Up": 0.05,
                "Interest Only": 0.07,
                "Balloon": 0.09,
            }[p]
            for p in payment_plan
        ]
    )
    tenure_risk = np.where(tenure_months <= 6, 0.10, np.where(tenure_months <= 12, 0.05, 0.02))
    util_risk = 0.12 * utilization
    prior_risk = 0.05 * prior_delinq_count
    inquiry_risk = 0.02 * inquiries_6m
    collateral_shield = -0.04 * collateral_flag
    rate_risk = 0.008 * (interest_rate - 12.0)

    # Latent payment stress used when simulating monthly DPD path
    base_stress = np.clip(
        0.15
        + product_risk
        + score_risk
        + income_risk
        + emp_risk
        + plan_risk
        + tenure_risk
        + util_risk
        + prior_risk
        + inquiry_risk
        + collateral_shield
        + rate_risk
        + rng.normal(0, 0.08, size=n),
        0.02,
        0.95,
    )

    logit = (
        -3.2
        + 2.8 * base_stress
        + rng.normal(0, 0.40, size=n)
    )
    roll_prob = 1.0 / (1.0 + np.exp(-logit))
    rolled_to_default = (rng.random(n) < roll_prob).astype(int)

    # Early delinquency: ever reaches DPD30+ (includes those who later cure or roll)
    early_delinq_prob = np.clip(0.08 + 0.55 * roll_prob + 0.20 * base_stress, 0.04, 0.75)
    early_delinquency = np.where(
        rolled_to_default == 1,
        1,
        (rng.random(n) < early_delinq_prob).astype(int),
    )

    orig_start = np.datetime64("2021-01-01")
    orig_offsets = rng.integers(0, 1100, size=n)
    origination_dates = orig_start + orig_offsets.astype("timedelta64[D]")

    df = pd.DataFrame(
        {
            "account_id": [f"LN{str(i).zfill(5)}" for i in range(1, n + 1)],
            "origination_date": pd.to_datetime(origination_dates),
            "product_type": product,
            "payment_plan": payment_plan,
            "region": region,
            "income_band": income_band,
            "credit_score_band": score_band,
            "employment_type": emp_type,
            "term_months": term_months,
            "tenure_months": tenure_months,
            "original_balance": original_balance,
            "current_balance": current_balance,
            "interest_rate": interest_rate,
            "monthly_payment": monthly_payment,
            "collateral_flag": collateral_flag,
            "prior_delinq_count": prior_delinq_count,
            "utilization": utilization,
            "inquiries_6m": inquiries_6m,
            "base_stress": np.round(base_stress, 4),
            "early_delinquency": early_delinquency,
            "rolled_to_default": rolled_to_default,
        }
    )
    return df


def generate_payment_logs(
    rng: np.random.Generator, accounts: pd.DataFrame
) -> pd.DataFrame:
    """Build monthly payment and DPD stage logs linked to loan accounts."""
    rows = []
    for _, acc in accounts.iterrows():
        months = int(acc["tenure_months"])
        stress = float(acc["base_stress"])
        early = int(acc["early_delinquency"])
        rolled = int(acc["rolled_to_default"])
        aid = acc["account_id"]
        due = float(acc["monthly_payment"])
        bal = float(acc["current_balance"])

        # Decide when delinquency begins for troubled accounts
        if rolled == 1:
            start_late = int(rng.integers(max(1, months - 8), max(2, months - 1)))
            peak_dpd = int(rng.integers(90, 150))
        elif early == 1:
            start_late = int(rng.integers(max(1, months // 3), max(2, months)))
            peak_dpd = int(rng.integers(30, 75))
        else:
            start_late = months + 5
            peak_dpd = 0

        dpd = 0
        for m in range(1, months + 1):
            # Payment behavior worsens after start_late
            if m >= start_late:
                miss_p = min(0.92, 0.35 + 0.55 * stress)
                paid_frac = float(rng.choice([0.0, 0.25, 0.5, 0.75], p=[0.45, 0.25, 0.20, 0.10]))
                if rng.random() > miss_p:
                    paid_frac = float(rng.uniform(0.9, 1.05))
                # Progressive DPD climb toward peak
                progress = (m - start_late + 1) / max(1, months - start_late + 1)
                target = int(peak_dpd * min(1.0, progress))
                dpd = max(dpd + int(rng.integers(5, 35)), target) if paid_frac < 0.9 else max(0, dpd - int(rng.integers(10, 40)))
                if rolled == 1 and m >= months - 1:
                    dpd = max(dpd, 90)
            else:
                # Mostly current with rare small delays
                if rng.random() < 0.08 + 0.1 * stress:
                    paid_frac = float(rng.uniform(0.7, 0.95))
                    dpd = int(rng.integers(1, 15))
                else:
                    paid_frac = float(rng.uniform(0.98, 1.05))
                    dpd = 0

            amount_paid = round(due * paid_frac, 2)
            days_past_due = int(max(0, dpd))
            bucket = _dpd_bucket(days_past_due)
            if days_past_due >= 90:
                status = "Default Risk"
            elif days_past_due >= 60:
                status = "Serious Delinquency"
            elif days_past_due >= 30:
                status = "Early Delinquency"
            elif days_past_due > 0:
                status = "Late"
            else:
                status = "Current"

            # Contact and cure attempt flags for collections context
            contact_attempts = int(rng.poisson(0.2 + 0.04 * days_past_due))
            promise_to_pay = int(days_past_due >= 15 and rng.random() < 0.25)
            partial_payment = int(0 < paid_frac < 0.95)

            rows.append(
                {
                    "account_id": aid,
                    "month_index": m,
                    "amount_due": round(due, 2),
                    "amount_paid": amount_paid,
                    "days_past_due": days_past_due,
                    "dpd_bucket": bucket,
                    "delinquency_status": status,
                    "outstanding_balance": round(bal * (1.0 - 0.03 * (m - 1) + rng.normal(0, 0.01)), 2),
                    "contact_attempts": min(contact_attempts, 12),
                    "promise_to_pay": promise_to_pay,
                    "partial_payment": partial_payment,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate loan default early warning synthetic CSVs")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n", type=int, default=N_ACCOUNTS)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()

    rng = _rng(args.seed)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    accounts = generate_loan_accounts(rng, n=args.n)
    payments = generate_payment_logs(rng, accounts)

    accounts_out = accounts.drop(columns=["base_stress"])

    acc_path = out_dir / "loan_accounts.csv"
    pay_path = out_dir / "payment_logs.csv"
    accounts_out.to_csv(acc_path, index=False)
    payments.to_csv(pay_path, index=False)

    print(f"Wrote {acc_path} ({len(accounts_out):,} rows)")
    print(f"Wrote {pay_path} ({len(payments):,} rows)")
    print(f"Early delinquency rate: {accounts_out['early_delinquency'].mean():.3f}")
    print(f"Roll to default rate: {accounts_out['rolled_to_default'].mean():.3f}")
    print(f"Seed: {args.seed}")


if __name__ == "__main__":
    main()
