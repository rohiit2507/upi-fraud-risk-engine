"""Load the trained fraud model and score individual transactions."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    AUTO_BLOCK_THRESHOLD,
    EXPLAINER_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    REASON_CODE_LABELS,
    REF_STATS_PATH,
    STEP_UP_THRESHOLD,
)
from src.features import build_single_transaction_features

LOGGER = logging.getLogger(__name__)


def _class_one_shap_values(
    explainer: Any,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return one binary-class SHAP row across supported SHAP shapes."""
    output = explainer.shap_values(features)
    if isinstance(output, list):
        if not output:
            raise ValueError("SHAP returned an empty list of contributions.")
        values = np.asarray(output[-1])
    else:
        if hasattr(output, "values"):
            output = output.values
        values = np.asarray(output)

    if values.shape == (1, len(FEATURE_COLUMNS)):
        contributions = values[0].astype("float64")
    elif values.shape == (1, len(FEATURE_COLUMNS), 2):
        contributions = values[0, :, 1].astype("float64")
    else:
        raise ValueError(
            "Unexpected SHAP output shape "
            f"{values.shape}; expected a single row for "
            f"{len(FEATURE_COLUMNS)} features, optionally with two class "
            "outputs."
        )
    if not np.isfinite(contributions).all():
        raise ValueError("SHAP output contains non-finite contributions.")
    return contributions


def _format_feature_value(feature: str, value: float) -> str:
    """Format feature values for concise customer-support reason codes."""
    if feature == "amount_to_balance_ratio":
        return f"{value * 100:.1f}% of balance"
    if feature in (
        "orig_balance_discrepancy",
        "dest_balance_discrepancy",
    ):
        return f"₹{value:,.0f} discrepancy"
    if feature == "hour_of_day":
        return f"{int(value):02d}:00"
    if feature == "tx_velocity_1h_proxy":
        return f"{np.expm1(value):.1f} same-hour transactions"
    if feature.startswith("tx_type_") or feature in (
        "is_zero_balance_after",
        "is_night_transaction",
        "is_high_risk_tx_type",
    ):
        return "present" if value >= 0.5 else "not present"
    if feature.endswith("_ratio"):
        return f"{value:.2f}x"
    return f"{value:.2f}"


def _reason_code(
    feature: str,
    value: float,
) -> str:
    """Create a plain-English reason code including its feature value."""
    label = REASON_CODE_LABELS[feature]
    return f"{label} ({_format_feature_value(feature, value)})"


def route_risk_score(
    risk_score: int,
    step_up_threshold: int = STEP_UP_THRESHOLD,
    auto_block_threshold: int = AUTO_BLOCK_THRESHOLD,
) -> tuple[str, str]:
    """Return the tier and operational action for an integer risk score."""
    if not 0 <= step_up_threshold < auto_block_threshold <= 1000:
        raise ValueError(
            "Thresholds must satisfy 0 <= step-up < auto-block <= 1000."
        )
    if not 0 <= risk_score <= 1000:
        raise ValueError("Risk score must be between 0 and 1000.")
    if risk_score >= auto_block_threshold:
        return "Auto-Block", "Decline Transaction & Temporary VPA Lock"
    if risk_score >= step_up_threshold:
        return (
            "Step-Up Auth",
            "Trigger Dynamic OTP + 30s Cooling-Off Prompt",
        )
    return "Auto-Approve", "Instant NPCI Settlement"


class FraudScoringEngine:
    """Hold model assets in memory and score single transactions."""

    def __init__(self) -> None:
        """Load model, explainer, and training-only reference statistics."""
        for path in (MODEL_PATH, EXPLAINER_PATH, REF_STATS_PATH):
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"Required scoring artifact is missing: {path}"
                )

        self.model = joblib.load(MODEL_PATH)
        self.explainer = joblib.load(EXPLAINER_PATH)
        self.ref_stats: dict[str, float] = joblib.load(REF_STATS_PATH)
        if "__global__" not in self.ref_stats:
            raise ValueError("Saved reference statistics lack '__global__'.")
        if not callable(getattr(self.model, "predict_proba", None)):
            raise TypeError("Loaded model does not provide predict_proba().")
        self.model.set_params(n_jobs=1)
        warm_features = pd.DataFrame(
            np.zeros((1, len(FEATURE_COLUMNS)), dtype="float32"),
            columns=FEATURE_COLUMNS,
        )
        self.model.predict_proba(warm_features)
        _class_one_shap_values(self.explainer, warm_features)
        LOGGER.info(
            "Loaded and warmed fraud scoring artifacts from %s",
            MODEL_PATH.parent,
        )

    def score_transaction(
        self,
        tx: dict[str, Any],
        step_up_threshold: int = STEP_UP_THRESHOLD,
        auto_block_threshold: int = AUTO_BLOCK_THRESHOLD,
    ) -> dict[str, Any]:
        """Feature, score, route, explain, and time a single transaction."""
        started_at = time.perf_counter()
        if not 0 <= step_up_threshold < auto_block_threshold <= 1000:
            raise ValueError(
                "Thresholds must satisfy 0 <= step-up < auto-block <= 1000."
            )

        features = build_single_transaction_features(tx, self.ref_stats)
        features = features.loc[:, FEATURE_COLUMNS]
        fraud_prob = float(self.model.predict_proba(features)[:, 1][0])
        if not np.isfinite(fraud_prob) or not 0 <= fraud_prob <= 1:
            raise ValueError("Model returned an invalid fraud probability.")
        risk_score = int(round(fraud_prob * 1000))
        tier, action = route_risk_score(
            risk_score,
            step_up_threshold,
            auto_block_threshold,
        )

        shap_values = _class_one_shap_values(self.explainer, features)
        contributions = [
            {
                "feature": column,
                "label": REASON_CODE_LABELS[column],
                "value": float(features.iloc[0][column]),
                "shap_impact": float(impact),
            }
            for column, impact in zip(FEATURE_COLUMNS, shap_values)
        ]
        contributions.sort(
            key=lambda item: abs(item["shap_impact"]),
            reverse=True,
        )
        reason_codes = [
            _reason_code(item["feature"], item["value"])
            for item in contributions
            if item["shap_impact"] > 0
        ][:3]

        result = {
            "fraud_prob": fraud_prob,
            "risk_score": risk_score,
            "tier": tier,
            "action": action,
            "latency_ms": 0.0,
            "shap_contributions": contributions,
            "reason_codes": reason_codes,
        }
        result["latency_ms"] = (
            time.perf_counter() - started_at
        ) * 1000
        if result["latency_ms"] > 50:
            LOGGER.warning(
                "Scoring latency %.2f ms exceeded the 50 ms target.",
                result["latency_ms"],
            )
        return result


def main() -> int:
    """Run a smoke test with normal and suspicious sample transactions."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    engine = FraudScoringEngine()
    transactions = {
        "normal_chai_payment": {
            "type": "PAYMENT",
            "amount": 120,
            "step": 14,
            "nameOrig": "chai_user@upi",
            "oldbalanceOrg": 15_000,
            "newbalanceOrig": 14_880,
            "oldbalanceDest": 2_000,
            "newbalanceDest": 2_120,
            "tx_count_1h": 1,
            "user_avg_amount_30d": 250,
        },
        "suspicious_midnight_drain": {
            "type": "CASH_OUT",
            "amount": 94_500,
            "step": 2,
            "nameOrig": "drained_user@upi",
            "oldbalanceOrg": 95_000,
            "newbalanceOrig": 0,
            "oldbalanceDest": 0,
            "newbalanceDest": 94_500,
            "tx_count_1h": 7,
            "user_avg_amount_30d": 2_000,
        },
    }

    for name, transaction in transactions.items():
        result = engine.score_transaction(transaction)
        print(f"\n{name}:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
