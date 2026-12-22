"""
Project wide configuration and fixed seed.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

LOAN_ACCOUNTS_CSV = RAW_DIR / "loan_accounts.csv"
PAYMENT_LOGS_CSV = RAW_DIR / "payment_logs.csv"
FEATURES_CSV = PROCESSED_DIR / "account_features.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

TEST_SIZE = 0.25
RANDOM_STATE = SEED
