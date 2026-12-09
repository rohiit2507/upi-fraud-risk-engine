"""Fast integration checks for the complete fraud-scoring workflow."""

import importlib
import time
import unittest
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AUTO_BLOCK_THRESHOLD,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    REASON_CODE_LABELS,
    STEP_UP_THRESHOLD,
    TEST_SIZE,
)
from src.features import (
    build_single_transaction_features,
    compute_reference_stats,
    engineer_features,
)
from src.inference import FraudScoringEngine, route_risk_score


class PipelineIntegrationTests(unittest.TestCase):
    """Verify feature, inference, and portfolio components together."""

    def test_config_contract(self) -> None:
        """Check model schema, labels, seed, split, and routing thresholds."""
        self.assertEqual(RANDOM_SEED, 42)
        self.assertEqual(TEST_SIZE, 0.2)
        self.assertEqual(len(FEATURE_COLUMNS), 15)
        self.assertEqual(set(REASON_CODE_LABELS), set(FEATURE_COLUMNS))
        self.assertTrue(
            0 < STEP_UP_THRESHOLD < AUTO_BLOCK_THRESHOLD < 1000
        )

    def test_single_features_match_batch(self) -> None:
        """Prove live and batch calculations agree for the same transaction."""
        transactions = pd.DataFrame(
            [
                {
                    "step": 14,
                    "type": "PAYMENT",
                    "amount": 120.0,
                    "nameOrig": "chai_user@upi",
                    "oldbalanceOrg": 15_000.0,
                    "newbalanceOrig": 14_880.0,
                    "oldbalanceDest": 2_000.0,
                    "newbalanceDest": 2_120.0,
                }
            ]
        )
        reference_stats = compute_reference_stats(transactions)
        batch_features = engineer_features(
            transactions,
            reference_stats,
        )
        single_features = build_single_transaction_features(
            transactions.iloc[0].to_dict(),
            reference_stats,
        )

        self.assertEqual(tuple(single_features.columns), FEATURE_COLUMNS)
        self.assertTrue(
            all(
                dtype == np.dtype("float32")
                for dtype in single_features.dtypes
            )
        )
        np.testing.assert_array_equal(
            single_features.to_numpy(),
            batch_features.to_numpy(),
        )

    def test_scoring_schema_latency_and_tiers(self) -> None:
        """Check score response fields, SHAP output, speed, and tier edges."""
        engine = FraudScoringEngine()
        result: dict[str, Any] = engine.score_transaction(
            {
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
            }
        )

        self.assertEqual(
            set(result),
            {
                "fraud_prob",
                "risk_score",
                "tier",
                "action",
                "latency_ms",
                "shap_contributions",
                "reason_codes",
            },
        )
        self.assertGreaterEqual(result["fraud_prob"], 0)
        self.assertLessEqual(result["fraud_prob"], 1)
        self.assertGreaterEqual(result["risk_score"], 0)
        self.assertLessEqual(result["risk_score"], 1000)
        self.assertLess(result["latency_ms"], 100)
        self.assertEqual(
            len(result["shap_contributions"]),
            len(FEATURE_COLUMNS),
        )
        self.assertLessEqual(len(result["reason_codes"]), 3)

        self.assertEqual(route_risk_score(100)[0], "Auto-Approve")
        self.assertEqual(route_risk_score(500)[0], "Step-Up Auth")
        self.assertEqual(route_risk_score(900)[0], "Auto-Block")

    def test_dashboard_import_and_roi_calculation(self) -> None:
        """Import the app and check exact portfolio savings and costs."""
        dashboard = importlib.import_module("app")
        predictions = pd.DataFrame(
            {
                "risk_score": [100, 400, 800, 800],
                "isFraud": [0, 1, 1, 0],
            }
        )
        table, kpis = dashboard.simulate_portfolio(
            predictions,
            STEP_UP_THRESHOLD,
            AUTO_BLOCK_THRESHOLD,
        )
        rupee = chr(0x20B9)

        self.assertEqual(kpis["fraud_capture_rate"], 1.0)
        self.assertEqual(kpis["step_up_traffic"], 0.25)
        self.assertEqual(
            table.iloc[-1][f"Fraud Saved ({rupee})"],
            50_000,
        )
        self.assertEqual(
            table.iloc[-1][f"Customer Cost ({rupee})"],
            1_215,
        )
        self.assertEqual(
            table.iloc[-1][f"Net Financial Impact ({rupee})"],
            48_785,
        )


def main() -> int:
    """Run all integration checks and report elapsed time."""
    started_at = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        PipelineIntegrationTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    elapsed = time.perf_counter() - started_at
    print(f"\nPipeline checks completed in {elapsed:.2f} seconds.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
