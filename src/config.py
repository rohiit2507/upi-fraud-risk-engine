"""Shared paths and configuration for the UPI fraud scoring project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "paysim_raw.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paysim_sampled.parquet"
)
FEATURED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paysim_featured.parquet"
)
MODEL_PATH = PROJECT_ROOT / "models" / "xgb_fraud_model.joblib"
EXPLAINER_PATH = PROJECT_ROOT / "models" / "shap_explainer.joblib"

RANDOM_SEED = 42
LEGIT_SAMPLE_SIZE = 150_000
TEST_SIZE = 0.2

STEP_UP_THRESHOLD = 350
AUTO_BLOCK_THRESHOLD = 750

AVG_FRAUD_TICKET_INR = 25_000
OTP_FRICTION_COST_INR = 15
FALSE_BLOCK_CHURN_COST_INR = 1_200

PAYSIM_COLUMNS = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

HIGH_RISK_TX_TYPES = ("TRANSFER", "CASH_OUT")
TRANSACTION_TYPES = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)
NIGHT_HOURS = (0, 1, 2, 3, 4, 5)

FEATURE_COLUMNS = (
    "amount_to_balance_ratio",
    "orig_balance_discrepancy",
    "dest_balance_discrepancy",
    "is_zero_balance_after",
    "hour_of_day",
    "is_night_transaction",
    "is_high_risk_tx_type",
    "tx_type_CASH_IN",
    "tx_type_CASH_OUT",
    "tx_type_DEBIT",
    "tx_type_PAYMENT",
    "tx_type_TRANSFER",
    "amount_vs_type_median_ratio",
    "tx_velocity_1h_proxy",
    "amount_vs_user_avg_ratio",
)
