"""Download or synthesize PaySim data and create a stratified
Parquet sample.
"""

import argparse
import logging
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import (
    LEGIT_SAMPLE_SIZE,
    PAYSIM_COLUMNS,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
)

LOGGER = logging.getLogger(__name__)
SYNTHETIC_ROW_COUNT = 200_000
INTEGER_COLUMNS = ("step", "isFraud", "isFlaggedFraud")
FLOAT_COLUMNS = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)
STRING_COLUMNS = ("type", "nameOrig", "nameDest")


def configure_logging() -> None:
    """Configure concise console logging for the command-line pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def generate_synthetic_data(
    row_count: int = SYNTHETIC_ROW_COUNT,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate deterministic, PaySim-shaped transactions for local testing.

    Fraud labels are limited to TRANSFER and CASH_OUT transactions and are
    intentionally rare; the generated rate is suitable for exercising the
    pipeline, not for estimating production fraud prevalence.
    """
    if row_count <= 0:
        raise ValueError("row_count must be greater than zero.")

    rng = np.random.default_rng(random_seed)
    transaction_types = rng.choice(
        ("PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"),
        size=row_count,
        p=(0.35, 0.20, 0.15, 0.20, 0.10),
    )
    amount = np.clip(
        rng.lognormal(mean=7.2, sigma=1.5, size=row_count),
        1.0,
        1_500_000.0,
    )
    old_balance_org = rng.lognormal(mean=8.0, sigma=1.7, size=row_count)
    old_balance_dest = rng.lognormal(mean=8.0, sigma=1.7, size=row_count)

    origin_adds_funds = transaction_types == "CASH_IN"
    new_balance_org = np.where(
        origin_adds_funds,
        old_balance_org + amount,
        np.maximum(old_balance_org - amount, 0.0),
    )
    destination_loses_funds = transaction_types == "CASH_OUT"
    new_balance_dest = np.where(
        destination_loses_funds,
        np.maximum(old_balance_dest - amount, 0.0),
        old_balance_dest + amount,
    )

    fraud_eligible = np.isin(transaction_types, ("TRANSFER", "CASH_OUT"))
    fraud_labels = (
        fraud_eligible & (rng.random(row_count) < 0.005)
    ).astype(np.int32)

    data = {
        "step": rng.integers(1, 745, size=row_count, dtype=np.int32),
        "type": transaction_types,
        "amount": amount,
        "nameOrig": np.array(
            [f"C{index:010d}" for index in range(row_count)], dtype=object
        ),
        "oldbalanceOrg": old_balance_org,
        "newbalanceOrig": new_balance_org,
        "nameDest": np.array(
            [f"M{index:010d}" for index in range(row_count)], dtype=object
        ),
        "oldbalanceDest": old_balance_dest,
        "newbalanceDest": new_balance_dest,
        "isFraud": fraud_labels,
        "isFlaggedFraud": np.zeros(row_count, dtype=np.int32),
    }
    return pd.DataFrame(data, columns=PAYSIM_COLUMNS)


def download_dataset() -> Path:
    """Download the Kaggle PaySim dataset and move its CSV to the raw path."""
    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "kagglehub is required for --download; install requirements.txt."
        ) from error

    download_path = Path(kagglehub.dataset_download("ealaxi/paysim1"))
    candidates = sorted(download_path.rglob("*.csv"))
    for candidate in candidates:
        columns = tuple(pd.read_csv(candidate, nrows=0).columns)
        if columns == PAYSIM_COLUMNS:
            RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(candidate), str(RAW_DATA_PATH))
            LOGGER.info("Downloaded PaySim CSV to %s", RAW_DATA_PATH)
            return RAW_DATA_PATH

    raise FileNotFoundError(
        "The Kaggle download did not contain a CSV with the expected "
        f"PaySim columns. Searched {download_path}."
    )


def ensure_raw_data(
    download: bool = False,
    synthetic_fallback: bool = False,
) -> Path:
    """Ensure the raw CSV exists, optionally downloading or generating it."""
    if RAW_DATA_PATH.is_file():
        LOGGER.info("Using existing raw data at %s", RAW_DATA_PATH)
        return RAW_DATA_PATH

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if download:
        return download_dataset()
    if synthetic_fallback:
        LOGGER.info(
            "Generating %s synthetic transactions", SYNTHETIC_ROW_COUNT
        )
        generate_synthetic_data().to_csv(RAW_DATA_PATH, index=False)
        LOGGER.info("Saved synthetic raw data to %s", RAW_DATA_PATH)
        return RAW_DATA_PATH

    raise FileNotFoundError(
        f"Raw data not found at {RAW_DATA_PATH}. Run with --download or "
        "--synthetic-fallback."
    )


def optimize_dtypes(data: pd.DataFrame) -> pd.DataFrame:
    """Cast PaySim numeric columns to compact dtypes and text to strings."""
    optimized = data.loc[:, PAYSIM_COLUMNS].copy()

    for column in INTEGER_COLUMNS:
        values = pd.to_numeric(optimized[column], errors="raise")
        if values.isna().any():
            raise ValueError(f"Column {column!r} contains missing values.")
        if (values % 1 != 0).any():
            raise ValueError(f"Column {column!r} contains non-integer values.")
        if not values.between(
            np.iinfo(np.int32).min, np.iinfo(np.int32).max
        ).all():
            raise ValueError(f"Column {column!r} exceeds the int32 range.")
        optimized[column] = values.astype("int32")

    for column in FLOAT_COLUMNS:
        values = pd.to_numeric(optimized[column], errors="raise")
        if values.isna().any():
            raise ValueError(f"Column {column!r} contains missing values.")
        optimized[column] = values.astype("float32")
        if not np.isfinite(optimized[column].to_numpy()).all():
            raise ValueError(f"Column {column!r} contains non-finite values.")

    for column in STRING_COLUMNS:
        optimized[column] = optimized[column].astype("string")

    if not optimized["isFraud"].isin((0, 1)).all():
        raise ValueError("Column 'isFraud' must contain only 0 and 1.")
    return optimized


def stratified_sample(data: pd.DataFrame) -> pd.DataFrame:
    """Keep every fraud row and sample a fixed number of legitimate rows."""
    if "isFraud" not in data.columns:
        raise ValueError("Input data must contain an 'isFraud' column.")
    if not data["isFraud"].isin((0, 1)).all():
        raise ValueError("Column 'isFraud' must contain only 0 and 1.")

    fraud = data.loc[data["isFraud"] == 1]
    legitimate = data.loc[data["isFraud"] == 0]
    if len(legitimate) < LEGIT_SAMPLE_SIZE:
        raise ValueError(
            f"Need at least {LEGIT_SAMPLE_SIZE:,} legitimate rows to sample; "
            f"found {len(legitimate):,}."
        )

    legitimate_sample = legitimate.sample(
        n=LEGIT_SAMPLE_SIZE,
        random_state=RANDOM_SEED,
    )
    return (
        pd.concat((fraud, legitimate_sample), ignore_index=True)
        .sample(frac=1, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )


def print_summary(data: pd.DataFrame, output_path: Path) -> None:
    """Print row, fraud-rate, memory, and output-path summary metrics."""
    total_rows = len(data)
    fraud_count = int(data["isFraud"].sum())
    fraud_percentage = (fraud_count / total_rows * 100) if total_rows else 0.0
    memory_mib = data.memory_usage(index=True, deep=True).sum() / (1024**2)
    rows = (
        ("Total rows", f"{total_rows:,}"),
        ("Fraud count", f"{fraud_count:,}"),
        ("Fraud percentage", f"{fraud_percentage:.3f}%"),
        ("In-memory size", f"{memory_mib:.2f} MiB"),
        ("Parquet output", str(output_path)),
    )
    label_width = max(len(label) for label, _ in rows)
    value_width = max(len(value) for _, value in rows)
    border = f"+{'-' * (label_width + 2)}+{'-' * (value_width + 2)}+"
    print(border)
    print(f"| {'Metric':<{label_width}} | {'Value':<{value_width}} |")
    print(border)
    for label, value in rows:
        print(f"| {label:<{label_width}} | {value:<{value_width}} |")
    print(border)


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for obtaining the raw PaySim data."""
    parser = argparse.ArgumentParser(
        description="Build the stratified PaySim fraud-detection dataset."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--download",
        action="store_true",
        help="Download PaySim from Kaggle if the raw CSV is missing.",
    )
    source_group.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help=(
            "Generate a reproducible synthetic PaySim-shaped raw CSV if "
            "needed."
        ),
    )
    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> int:
    """Run data acquisition, sampling, dtype optimization, and save steps."""
    configure_logging()
    options = parse_args(args)
    raw_path = ensure_raw_data(
        download=options.download,
        synthetic_fallback=options.synthetic_fallback,
    )

    raw_data = pd.read_csv(raw_path)
    missing_columns = [
        column for column in PAYSIM_COLUMNS if column not in raw_data
    ]
    if missing_columns:
        raise ValueError(
            f"Raw CSV is missing PaySim columns: {missing_columns}"
        )

    sampled_data = stratified_sample(raw_data.loc[:, PAYSIM_COLUMNS])
    sampled_data = optimize_dtypes(sampled_data)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    sampled_data.to_parquet(PROCESSED_DATA_PATH, index=False)
    print_summary(sampled_data, PROCESSED_DATA_PATH)
    LOGGER.info("Saved stratified sample to %s", PROCESSED_DATA_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
