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

TARGET_COLUMN = "isFraud"
REF_STATS_PATH = PROJECT_ROOT / "models" / "ref_stats.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
VALIDATION_PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "val_predictions.parquet"
)

REASON_CODE_LABELS = {
    "amount_to_balance_ratio": "High Account Drain Ratio",
    "orig_balance_discrepancy": "Sender Ledger Balance Mismatch",
    "dest_balance_discrepancy": "Destination Mule Pass-Through Anomaly",
    "is_zero_balance_after": "Complete Account Balance Sweep",
    "hour_of_day": "Transaction Hour Anomaly",
    "is_night_transaction": (
        "Unusual Late-Night Activity (12 AM - 5 AM)"
    ),
    "is_high_risk_tx_type": "High-Risk Transfer/Cash-Out Channel",
    "tx_type_CASH_IN": "Cash-In Transaction Type",
    "tx_type_CASH_OUT": "Cash-Out Transaction Type",
    "tx_type_DEBIT": "Debit Transaction Type",
    "tx_type_PAYMENT": "Payment Transaction Type",
    "tx_type_TRANSFER": "Transfer Transaction Type",
    "amount_vs_type_median_ratio": "Amount Spike vs Channel Median",
    "tx_velocity_1h_proxy": "Elevated 1-Hour Transaction Velocity",
    "amount_vs_user_avg_ratio": (
        "Ticket Size Spike vs User 30-Day Average"
    ),
}
