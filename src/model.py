"""
Interpretable delinquency risk models and evaluation helpers.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import METRICS_PATH, OUTPUTS_DIR, RANDOM_STATE
from src.features import make_preprocessor


def build_logistic() -> Pipeline:
    """Primary interpretable model: logistic regression with scaled inputs."""
    return Pipeline(
        steps=[
            ("pre", make_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def build_random_forest() -> Pipeline:
    """Tree ensemble baseline for comparison."""
    return Pipeline(
        steps=[
            ("pre", make_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=20,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_gradient_boosting() -> Pipeline:
    """Boosted trees comparison model."""
    return Pipeline(
        steps=[
            ("pre", make_preprocessor()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=120,
                    learning_rate=0.06,
                    max_depth=3,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_binary(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
    }


def fit_and_score(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[Pipeline, dict[str, float], np.ndarray]:
    """Fit a pipeline and return metrics plus test probabilities."""
    feature_cols = [c for c in X_train.columns if c != "account_id"]
    model.fit(X_train[feature_cols], y_train)
    proba = model.predict_proba(X_test[feature_cols])[:, 1]
    metrics = evaluate_binary(y_test, proba)
    return model, metrics, proba


def save_model(model: Pipeline, path: Path | None = None) -> Path:
    """Persist the fitted primary model."""
    path = path or (OUTPUTS_DIR / "default_logistic.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def save_metrics(payload: dict[str, Any], path: Path | None = None) -> Path:
    """Write metrics.json for portfolio reporting."""
    path = path or METRICS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
