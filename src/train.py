"""Train, evaluate, explain, and persist the fraud-risk model."""

import json
import logging
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import (
    AUTO_BLOCK_THRESHOLD,
    EXPLAINER_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    REF_STATS_PATH,
    STEP_UP_THRESHOLD,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_PREDICTIONS_PATH,
)
from src.features import compute_reference_stats, engineer_features

LOGGER = logging.getLogger(__name__)
TIER_NAMES = ("Auto-Approve", "Step-Up Auth", "Auto-Block")
SHAP_VALIDATION_SAMPLE_SIZE = 256


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and validation outputs produced by model training."""

    model: XGBClassifier
    explainer: shap.TreeExplainer
    ref_stats: dict[str, float]
    metrics: dict[str, Any]
    validation_predictions: pd.DataFrame


def find_optimal_f2_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """Choose the probability threshold that maximizes validation F2."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    if thresholds.size == 0:
        raise ValueError("Cannot find an F2 threshold without predictions.")

    precision = precision[:-1]
    recall = recall[:-1]
    denominator = 4 * precision + recall
    f2_values = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_index = int(np.argmax(f2_values))
    threshold = float(thresholds[best_index])
    predictions = probabilities >= threshold
    best_f2 = float(
        fbeta_score(y_true, predictions, beta=2, zero_division=0)
    )
    return threshold, best_f2


def route_risk_scores(risk_scores: np.ndarray) -> np.ndarray:
    """Route integer risk scores from 0 to 1000 into configured tiers."""
    return np.select(
        [
            risk_scores >= AUTO_BLOCK_THRESHOLD,
            risk_scores >= STEP_UP_THRESHOLD,
        ],
        ["Auto-Block", "Step-Up Auth"],
        default="Auto-Approve",
    )


def _validate_dataset(data: pd.DataFrame) -> None:
    """Check that the raw dataset has the columns and labels required."""
    required_columns = (
        TARGET_COLUMN,
        "amount",
        "type",
        "step",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
    missing_columns = [
        column for column in required_columns if column not in data
    ]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )
    if data.empty:
        raise ValueError("Training dataset must contain at least one row.")

    labels = pd.to_numeric(data[TARGET_COLUMN], errors="raise")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1.")
    if labels.value_counts().reindex((0, 1), fill_value=0).min() < 2:
        raise ValueError(
            "At least two examples from each target class are required "
            "for a stratified split."
        )


def train_and_evaluate(data: pd.DataFrame) -> TrainingResult:
    """Split without leakage, fit XGBoost, and evaluate validation results."""
    _validate_dataset(data)
    labels = pd.to_numeric(data[TARGET_COLUMN], errors="raise").astype("int32")
    train_df, val_df = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    y_train = labels.loc[train_df.index]
    y_val = labels.loc[val_df.index]

    ref_stats = compute_reference_stats(train_df)
    X_train = engineer_features(train_df, ref_stats).loc[:, FEATURE_COLUMNS]
    X_val = engineer_features(val_df, ref_stats).loc[:, FEATURE_COLUMNS]

    num_fraud = int((y_train == 1).sum())
    num_legit = int((y_train == 0).sum())
    model = XGBClassifier(
        scale_pos_weight=num_legit / max(num_fraud, 1),
        n_estimators=250,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    LOGGER.info(
        "Training on %s rows (%s fraud, %s legitimate); validating on %s",
        len(train_df),
        num_fraud,
        num_legit,
        len(val_df),
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    threshold, f2_value = find_optimal_f2_threshold(y_val, probabilities)
    predictions = probabilities >= threshold
    risk_scores = np.round(probabilities * 1000).astype("int32")
    tiers = route_risk_scores(risk_scores)
    tier_distribution = {
        tier: int(np.count_nonzero(tiers == tier)) for tier in TIER_NAMES
    }

    explainer = shap.TreeExplainer(model)
    shap_sample = X_val.iloc[:SHAP_VALIDATION_SAMPLE_SIZE]
    shap_output = explainer.shap_values(shap_sample)
    if isinstance(shap_output, list):
        shap_output = shap_output[-1]
    elif hasattr(shap_output, "values"):
        shap_output = shap_output.values
    shap_values = np.asarray(shap_output)
    if shap_values.ndim == 3 and shap_values.shape[-1] == 2:
        shap_values = shap_values[:, :, 1]
    expected_shape = (len(shap_sample), len(FEATURE_COLUMNS))
    if shap_values.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP validation values contain non-finite values.")
    LOGGER.info("Validated SHAP output shape %s", shap_values.shape)

    feature_importances = {
        feature: float(importance)
        for feature, importance in sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }
    metrics: dict[str, Any] = {
        "pr_auc": float(average_precision_score(y_val, probabilities)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "optimal_f2_threshold": threshold,
        "f2_score": f2_value,
        "precision": float(
            precision_score(y_val, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_val, predictions, zero_division=0)),
        "feature_importances": feature_importances,
        "tier_distribution": tier_distribution,
        "validation_rows": int(len(val_df)),
        "training_rows": int(len(train_df)),
    }

    validation_predictions = val_df.loc[
        :, [TARGET_COLUMN, "amount", "type"]
    ].copy()
    validation_predictions["fraud_prob"] = probabilities
    validation_predictions["risk_score"] = risk_scores
    validation_predictions = pd.concat(
        (validation_predictions, X_val),
        axis=1,
    ).reset_index(drop=True)

    return TrainingResult(
        model=model,
        explainer=explainer,
        ref_stats=ref_stats,
        metrics=metrics,
        validation_predictions=validation_predictions,
    )


def save_artifacts(result: TrainingResult) -> None:
    """Serialize the model, explainer, references, metrics, and scores."""
    for path in (MODEL_PATH, EXPLAINER_PATH, REF_STATS_PATH, METRICS_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.model, MODEL_PATH, compress=3)
    joblib.dump(result.explainer, EXPLAINER_PATH, compress=3)
    joblib.dump(result.ref_stats, REF_STATS_PATH, compress=3)
    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(result.metrics, metrics_file, indent=2, allow_nan=False)
        metrics_file.write("\n")
    result.validation_predictions.to_parquet(
        VALIDATION_PREDICTIONS_PATH,
        index=False,
    )
    LOGGER.info("Saved model artifacts under %s", MODEL_PATH.parent)


def print_executive_summary(metrics: dict[str, Any]) -> None:
    """Print validation metrics, decision counts, and top features."""
    rows = [
        ("PR-AUC", f"{metrics['pr_auc']:.4f}"),
        ("ROC-AUC", f"{metrics['roc_auc']:.4f}"),
        ("Optimal F2 threshold", f"{metrics['optimal_f2_threshold']:.6f}"),
        ("F2 score", f"{metrics['f2_score']:.4f}"),
        ("Precision", f"{metrics['precision']:.4f}"),
        ("Recall", f"{metrics['recall']:.4f}"),
    ]
    label_width = max(len(label) for label, _ in rows)
    value_width = max(len(value) for _, value in rows)
    border = f"+{'-' * (label_width + 2)}+{'-' * (value_width + 2)}+"
    print("\nValidation executive summary")
    print(border)
    print(f"| {'Metric':<{label_width}} | {'Value':<{value_width}} |")
    print(border)
    for label, value in rows:
        print(f"| {label:<{label_width}} | {value:<{value_width}} |")
    print(border)

    print("\nThree-tier validation distribution")
    for tier, count in metrics["tier_distribution"].items():
        print(f"  {tier}: {count:,}")

    print("\nTop 5 feature importances")
    for feature, importance in list(
        metrics["feature_importances"].items()
    )[:5]:
        print(f"  {feature}: {importance:.4f}")


def main() -> int:
    """Run the full Phase 3 training and artifact-generation pipeline."""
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
    result = train_and_evaluate(data)
    save_artifacts(result)
    print_executive_summary(result.metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
