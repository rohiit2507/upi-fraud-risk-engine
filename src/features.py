"""Deterministic PaySim feature engineering for training and live scoring."""

import logging

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    FEATURED_DATA_PATH,
    HIGH_RISK_TX_TYPES,
    NIGHT_HOURS,
    PROCESSED_DATA_PATH,
    TRANSACTION_TYPES,
)

LOGGER = logging.getLogger(__name__)
REFERENCE_GLOBAL_KEY = "__global__"
REQUIRED_COLUMNS = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)


def _validate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize raw input fields needed by feature formulas."""
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in df
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required transaction columns: {missing_columns}"
        )
    if df.empty:
        raise ValueError("Transaction data must contain at least one row.")

    transactions = df.loc[:, REQUIRED_COLUMNS].copy()
    numeric_columns = (
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
    for column in numeric_columns:
        values = pd.to_numeric(transactions[column], errors="raise")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"Column {column!r} must contain finite values.")
        transactions[column] = values.astype("float64")

    if (transactions["step"] % 1 != 0).any():
        raise ValueError("Transaction steps must be integers.")
    if (transactions["amount"] < 0).any():
        raise ValueError("Transaction amounts must be non-negative.")
    balance_columns = (
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
    if (transactions.loc[:, balance_columns] < 0).any().any():
        raise ValueError("Transaction balances must be non-negative.")
    if transactions["type"].isna().any():
        raise ValueError("Transaction types must not be missing.")
    if transactions["nameOrig"].isna().any():
        raise ValueError("Origin account identifiers must not be missing.")
    return transactions


def compute_reference_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute per-type and global amount medians from the supplied data.

    Pass only the training split to this function. Unknown or absent
    transaction types use the global amount median as their fallback.
    """
    if "type" not in df or "amount" not in df:
        raise ValueError("Reference data must contain 'type' and 'amount'.")
    if df.empty:
        raise ValueError("Reference data must contain at least one row.")

    amounts = pd.to_numeric(df["amount"], errors="raise")
    if amounts.isna().any() or not np.isfinite(amounts.to_numpy()).all():
        raise ValueError("Reference amounts must contain finite values.")
    if (amounts < 0).any():
        raise ValueError("Reference amounts must be non-negative.")
    if df["type"].isna().any():
        raise ValueError("Reference transaction types must not be missing.")

    global_median = float(amounts.median())
    medians = (
        pd.DataFrame({"type": df["type"], "amount": amounts})
        .groupby("type", observed=True)["amount"]
        .median()
    )
    stats = {
        str(tx_type): float(medians.get(tx_type, global_median))
        for tx_type in TRANSACTION_TYPES
    }
    stats[REFERENCE_GLOBAL_KEY] = global_median
    return stats


def _validate_reference_stats(ref_stats: dict[str, float]) -> float:
    """Validate supplied medians and return the global fallback median."""
    if REFERENCE_GLOBAL_KEY not in ref_stats:
        raise ValueError(
            f"Reference stats must include {REFERENCE_GLOBAL_KEY!r}."
        )
    values = np.asarray(list(ref_stats.values()), dtype="float64")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Reference medians must be finite and non-negative.")
    return float(ref_stats[REFERENCE_GLOBAL_KEY])


def _type_median(tx_type: str, ref_stats: dict[str, float]) -> float:
    """Get a transaction-type median, falling back to the global median."""
    return float(ref_stats.get(tx_type, ref_stats[REFERENCE_GLOBAL_KEY]))


def _make_features(
    transactions: pd.DataFrame,
    ref_stats: dict[str, float],
    tx_velocity: np.ndarray,
    user_avg_amounts: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build ordered features from normalized transactions and references."""
    _validate_reference_stats(ref_stats)
    tx_types = transactions["type"].astype(str)
    amounts = transactions["amount"].to_numpy(dtype="float64")
    type_medians = np.array(
        [_type_median(tx_type, ref_stats) for tx_type in tx_types],
        dtype="float64",
    )
    if user_avg_amounts is None:
        user_avg_amounts = type_medians

    features = pd.DataFrame(index=transactions.index)
    features["amount_to_balance_ratio"] = amounts / (
        transactions["oldbalanceOrg"].to_numpy(dtype="float64") + 1.0
    )
    features["orig_balance_discrepancy"] = (
        transactions["oldbalanceOrg"].to_numpy(dtype="float64")
        - amounts
        - transactions["newbalanceOrig"].to_numpy(dtype="float64")
    )
    features["dest_balance_discrepancy"] = (
        transactions["oldbalanceDest"].to_numpy(dtype="float64")
        + amounts
        - transactions["newbalanceDest"].to_numpy(dtype="float64")
    )
    features["is_zero_balance_after"] = (
        (transactions["newbalanceOrig"].to_numpy(dtype="float64") == 0)
        & (amounts > 0)
    )
    hours = np.mod(transactions["step"].to_numpy(dtype="float64"), 24)
    features["hour_of_day"] = hours
    features["is_night_transaction"] = np.isin(hours, NIGHT_HOURS)
    features["is_high_risk_tx_type"] = tx_types.isin(
        HIGH_RISK_TX_TYPES
    ).to_numpy()

    for tx_type in TRANSACTION_TYPES:
        features[f"tx_type_{tx_type}"] = (tx_types == tx_type).to_numpy()

    features["amount_vs_type_median_ratio"] = amounts / (
        type_medians + 1.0
    )
    features["tx_velocity_1h_proxy"] = np.log1p(tx_velocity)
    features["amount_vs_user_avg_ratio"] = amounts / (
        np.asarray(user_avg_amounts, dtype="float64") + 1.0
    )

    ordered = features.loc[:, FEATURE_COLUMNS].astype("float32")
    if not np.isfinite(ordered.to_numpy()).all():
        raise ValueError("Engineered features contain non-finite values.")
    return ordered


def engineer_features(
    df: pd.DataFrame,
    ref_stats: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Engineer an ordered float32 feature matrix from batch transactions.

    The batch velocity proxy is the log of one plus the number of transactions
    from the same origin account in the same PaySim hour (`step`).
    """
    transactions = _validate_transactions(df)
    stats = ref_stats if ref_stats is not None else compute_reference_stats(df)
    velocity = (
        transactions.groupby(
            ["step", "nameOrig"], sort=False, dropna=False
        )["nameOrig"]
        .transform("size")
        .to_numpy(dtype="float64")
    )
    return _make_features(transactions, stats, velocity)


def build_single_transaction_features(
    tx: dict[str, object],
    ref_stats: dict[str, float],
) -> pd.DataFrame:
    """Build the same ordered feature vector for a live transaction.

    `tx_count_1h` defaults to one. `user_avg_amount_30d`, when present and
    non-None, replaces the transaction-type median fallback for its ratio.
    """
    required = set(REQUIRED_COLUMNS) - {"nameOrig"}
    missing_columns = sorted(required - tx.keys())
    if missing_columns:
        raise ValueError(
            f"Transaction is missing required fields: {missing_columns}"
        )

    numeric_fields = (
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
    numeric_values: dict[str, float] = {}
    for field in numeric_fields:
        try:
            numeric_values[field] = float(tx[field])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Transaction field {field!r} must be numeric."
            ) from error
        if not np.isfinite(numeric_values[field]):
            raise ValueError(
                f"Transaction field {field!r} must be finite."
            )

    step = numeric_values["step"]
    amount = numeric_values["amount"]
    old_balance_org = numeric_values["oldbalanceOrg"]
    new_balance_org = numeric_values["newbalanceOrig"]
    old_balance_dest = numeric_values["oldbalanceDest"]
    new_balance_dest = numeric_values["newbalanceDest"]
    if step % 1 != 0:
        raise ValueError("Transaction step must be an integer.")
    if amount < 0:
        raise ValueError("Transaction amount must be non-negative.")
    if min(
        old_balance_org,
        new_balance_org,
        old_balance_dest,
        new_balance_dest,
    ) < 0:
        raise ValueError("Transaction balances must be non-negative.")

    raw_type = tx["type"]
    if raw_type is None or pd.isna(raw_type):
        raise ValueError("Transaction type must not be missing.")
    tx_type = str(raw_type)
    if "nameOrig" in tx and tx["nameOrig"] is None:
        raise ValueError("Origin account identifier must not be missing.")

    tx_count = tx.get("tx_count_1h", 1)
    try:
        tx_count_value = float(tx_count)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "tx_count_1h must be a non-negative number."
        ) from error
    if not np.isfinite(tx_count_value) or tx_count_value < 0:
        raise ValueError("tx_count_1h must be a finite, non-negative number.")

    _validate_reference_stats(ref_stats)
    baseline = tx.get("user_avg_amount_30d")
    if baseline is None:
        baseline_value = _type_median(tx_type, ref_stats)
    else:
        try:
            baseline_value = float(baseline)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "user_avg_amount_30d must be a finite, non-negative number."
            ) from error
        if not np.isfinite(baseline_value) or baseline_value < 0:
            raise ValueError(
                "user_avg_amount_30d must be a finite, non-negative number."
            )

    type_median = _type_median(tx_type, ref_stats)
    hour = step % 24
    feature_values = [
        amount / (old_balance_org + 1.0),
        (old_balance_org - amount) - new_balance_org,
        (old_balance_dest + amount) - new_balance_dest,
        float(new_balance_org == 0 and amount > 0),
        hour,
        float(hour in NIGHT_HOURS),
        float(tx_type in HIGH_RISK_TX_TYPES),
        *[float(tx_type == item) for item in TRANSACTION_TYPES],
        amount / (type_median + 1.0),
        float(np.log1p(tx_count_value)),
        amount / (baseline_value + 1.0),
    ]
    values = np.asarray(feature_values, dtype="float32")
    if not np.isfinite(values).all():
        raise ValueError("Engineered features contain non-finite values.")
    return pd.DataFrame([values], columns=FEATURE_COLUMNS, dtype="float32")


def main() -> int:
    """Create and summarize the featured PaySim Parquet dataset."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not PROCESSED_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Processed data not found: {PROCESSED_DATA_PATH}"
        )

    data = pd.read_parquet(PROCESSED_DATA_PATH)
    if "isFraud" not in data:
        raise ValueError("Processed data must include the 'isFraud' label.")
    ref_stats = compute_reference_stats(data)
    features = engineer_features(data, ref_stats)
    FEATURED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURED_DATA_PATH, index=False)

    summary = features.describe().T
    labels = pd.to_numeric(data["isFraud"], errors="raise").to_numpy(
        dtype="float64"
    )
    correlations = {}
    for column in FEATURE_COLUMNS:
        values = features[column].to_numpy(dtype="float64")
        if np.std(values) == 0 or np.std(labels) == 0:
            correlations[column] = np.nan
        else:
            correlations[column] = float(np.corrcoef(values, labels)[0, 1])
    correlations = pd.Series(
        correlations, name="correlation_with_isFraud"
    )
    print("Feature summary statistics:")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nCorrelation with isFraud:")
    print(correlations.to_string(float_format=lambda value: f"{value:.4f}"))
    LOGGER.info(
        "Saved %s rows and %s ordered float32 features to %s",
        len(features),
        len(FEATURE_COLUMNS),
        FEATURED_DATA_PATH,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
