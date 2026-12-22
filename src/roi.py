"""
Collections budget and cure offer ROI helpers.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def intervention_scenarios() -> pd.DataFrame:
    """Catalog of collections outreach and cure offers with cost and cure rates."""
    return pd.DataFrame(
        [
            {
                "offer": "Reminder SMS and call",
                "cost_per_account": 8.0,
                "relative_cure_rate": 0.08,
                "notes": "Low cost early stage outreach",
            },
            {
                "offer": "Fee waiver",
                "cost_per_account": 40.0,
                "relative_cure_rate": 0.16,
                "notes": "Waive late fees for mild delinquency",
            },
            {
                "offer": "Payment plan restructure",
                "cost_per_account": 75.0,
                "relative_cure_rate": 0.25,
                "notes": "Extend tenor or lower installment",
            },
            {
                "offer": "Settlement discount",
                "cost_per_account": 180.0,
                "relative_cure_rate": 0.36,
                "notes": "Deep cure for high balance risk",
            },
        ]
    )


def score_offers(
    risk_prob: np.ndarray | pd.Series,
    current_balance: np.ndarray | pd.Series,
    recovery_rate: float = 0.22,
    offers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    For each offer, estimate expected net value of treating everyone.

    Expected loss avoided = P(roll) * cure_rate * balance * recovery_rate
    Net value = expected loss avoided - cost
    """
    offers = offers if offers is not None else intervention_scenarios()
    p = np.asarray(risk_prob, dtype=float)
    bal = np.asarray(current_balance, dtype=float)
    rows = []
    for _, offer in offers.iterrows():
        cure = float(offer["relative_cure_rate"])
        cost = float(offer["cost_per_account"])
        saved = p * cure * bal * recovery_rate
        net = saved - cost
        rows.append(
            {
                "offer": offer["offer"],
                "cost_per_account": cost,
                "relative_cure_rate": cure,
                "mean_expected_saved": float(saved.mean()),
                "mean_net_value": float(net.mean()),
                "total_net_value": float(net.sum()),
                "positive_net_share": float((net > 0).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("total_net_value", ascending=False)


def allocate_budget(
    risk_prob: np.ndarray | pd.Series,
    current_balance: np.ndarray | pd.Series,
    account_ids: Iterable[str],
    budget: float,
    cost_per_account: float,
    cure_rate: float,
    recovery_rate: float = 0.22,
) -> dict:
    """
    Greedy allocation: rank by expected net value, spend until budget.

    Returns treated count, spend, expected loss avoided, and ROI.
    """
    p = np.asarray(risk_prob, dtype=float)
    bal = np.asarray(current_balance, dtype=float)
    ids = np.asarray(list(account_ids))
    expected_saved = p * cure_rate * bal * recovery_rate
    net = expected_saved - cost_per_account
    order = np.argsort(-net)

    spend = 0.0
    treated = []
    saved_total = 0.0
    for idx in order:
        if spend + cost_per_account > budget:
            break
        if net[idx] <= 0:
            continue
        spend += cost_per_account
        treated.append(str(ids[idx]))
        saved_total += float(expected_saved[idx])

    roi = (saved_total - spend) / spend if spend > 0 else 0.0
    return {
        "budget": float(budget),
        "cost_per_account": float(cost_per_account),
        "cure_rate": float(cure_rate),
        "recovery_rate": float(recovery_rate),
        "n_treated": int(len(treated)),
        "spend": float(spend),
        "expected_loss_avoided": float(saved_total),
        "expected_net": float(saved_total - spend),
        "roi": float(roi),
        "treated_ids_sample": treated[:10],
    }


def prioritize_segments(df: pd.DataFrame, risk_col: str = "default_prob") -> pd.DataFrame:
    """Summarize risk and exposure by product type and tenure bucket."""
    g = (
        df.groupby(["product_type", "tenure_bucket"], observed=True)
        .agg(
            n=("account_id", "count"),
            default_rate=("rolled_to_default", "mean"),
            early_rate=("early_delinquency", "mean"),
            mean_risk=(risk_col, "mean"),
            mean_balance=("current_balance", "mean"),
            total_balance=("current_balance", "sum"),
        )
        .reset_index()
    )
    g["risk_exposure"] = g["mean_risk"] * g["total_balance"]
    return g.sort_values("risk_exposure", ascending=False).reset_index(drop=True)
