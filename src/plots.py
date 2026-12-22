"""
Figure helpers for Loan Default Early Warning.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, confusion_matrix

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_default_by_product(df: pd.DataFrame) -> Path:
    """Bar chart of roll to default rate by product type."""
    rates = df.groupby("product_type", observed=True)["rolled_to_default"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rates.plot(kind="barh", ax=ax, color="#1A5276")
    ax.set_xlabel("Roll to default rate")
    ax.set_ylabel("Product type")
    ax.set_title("Roll to default rate by product type")
    return _save(fig, "default_by_product.png")


def plot_tenure_distribution(df: pd.DataFrame) -> Path:
    """Histogram of tenure by default status."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, color in [(0, "#1A5276"), (1, "#C0392B")]:
        subset = df.loc[df["rolled_to_default"] == label, "tenure_months"]
        ax.hist(
            subset,
            bins=range(1, 26),
            alpha=0.55,
            label=f"rolled_to_default={label}",
            color=color,
        )
    ax.set_xlabel("Tenure months")
    ax.set_ylabel("Count")
    ax.set_title("Tenure distribution by roll to default")
    ax.legend()
    return _save(fig, "tenure_by_default.png")


def plot_dpd_box(df: pd.DataFrame) -> Path:
    """Boxplot of mean DPD by roll to default."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        data=df,
        x="rolled_to_default",
        y="mean_dpd",
        hue="rolled_to_default",
        ax=ax,
        palette=["#1A5276", "#C0392B"],
        legend=False,
    )
    ax.set_xlabel("Rolled to default")
    ax.set_ylabel("Mean days past due")
    ax.set_title("Payment stress versus roll to default")
    return _save(fig, "dpd_vs_default.png")


def plot_cohort_curves(cohort: pd.DataFrame) -> Path:
    """Survival curves by product type across tenure months."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for product, g in cohort.groupby("product_type"):
        g = g.sort_values("tenure_month")
        ax.plot(g["tenure_month"], g["survival_rate"], marker="o", label=str(product))
    ax.set_xlabel("Tenure month")
    ax.set_ylabel("Survival rate (not rolled)")
    ax.set_title("Tenure survival cohort curves by product")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Product")
    return _save(fig, "cohort_survival_curves.png")


def plot_correlation_heatmap(df: pd.DataFrame, cols: list[str]) -> Path:
    """Correlation heatmap for key numeric drivers."""
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, cmap="RdBu_r", center=0, annot=False)
    ax.set_title("Feature correlation heatmap")
    return _save(fig, "feature_correlation.png")


def plot_roc(y_true, y_prob, label: str = "Logistic") -> Path:
    """ROC curve for the primary model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, name=label, ax=ax)
    ax.set_title("ROC curve")
    return _save(fig, "roc_curve.png")


def plot_confusion(y_true, y_prob, threshold: float = 0.5) -> Path:
    """Confusion matrix at a fixed threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold={threshold:.2f})")
    return _save(fig, "confusion_matrix.png")


def plot_coefficient_bars(importance: pd.DataFrame, top_n: int = 15) -> Path:
    """Horizontal bar chart of top absolute logistic coefficients."""
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#C0392B" if c > 0 else "#1A5276" for c in top["coefficient"]]
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.set_xlabel("Coefficient")
    ax.set_title("Top logistic regression coefficients")
    return _save(fig, "logistic_coefficients.png")


def plot_model_comparison(metrics_map: dict[str, dict]) -> Path:
    """Grouped bar chart comparing model metrics."""
    rows = []
    for name, m in metrics_map.items():
        rows.append({"model": name, "metric": "ROC AUC", "value": m["roc_auc"]})
        rows.append({"model": name, "metric": "Average precision", "value": m["average_precision"]})
        rows.append({"model": name, "metric": "F1", "value": m["f1"]})
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="metric", y="value", hue="model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison")
    return _save(fig, "model_comparison.png")


def plot_budget_frontier(rows: pd.DataFrame) -> Path:
    """Expected net value versus collections budget spend."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rows["budget"], rows["expected_net"], marker="o", color="#1A5276")
    ax.set_xlabel("Collections budget (USD)")
    ax.set_ylabel("Expected net value (USD)")
    ax.set_title("Collections budget frontier")
    return _save(fig, "budget_frontier.png")


def plot_segment_priority(segments: pd.DataFrame) -> Path:
    """Top segments by risk weighted exposure."""
    top = segments.head(10).iloc[::-1]
    labels = top["product_type"].astype(str) + " | " + top["tenure_bucket"].astype(str)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels, top["risk_exposure"], color="#C0392B")
    ax.set_xlabel("Risk weighted balance exposure")
    ax.set_title("Priority segments for collections spend")
    return _save(fig, "segment_priority.png")


def plot_dpd_stage_mix(payments: pd.DataFrame) -> Path:
    """Share of monthly logs in each DPD stage."""
    mix = payments["dpd_bucket"].value_counts(normalize=True).sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mix.plot(kind="bar", ax=ax, color="#2874A6")
    ax.set_xlabel("DPD stage")
    ax.set_ylabel("Share of monthly logs")
    ax.set_title("Payment log mix by DPD stage")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, "dpd_stage_mix.png")
