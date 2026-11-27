"""Unit tests for Block 3 (Classical ML): dataset, trained model, and MLRiskPredictor."""

import json
import unittest
from pathlib import Path

import pandas as pd

from block1_environment import EnvironmentManager
from block3_ml_dl.ml_predictor import DEFAULT_ML_MODEL_PATH, MLRiskPredictor
from block3_ml_dl.ml_train import DATA_PATH, FEATURE_COLUMNS, REPORT_ASSETS_DIR
from shared.constants import (
    KEY_CONFIDENCE,
    KEY_PROBABILITIES,
    KEY_RISK_LEVEL,
    PRED_ML_RISK,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LEVELS,
    RISK_LOW,
    RISK_MEDIUM,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


class TestBlock3ML(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = MLRiskPredictor(DEFAULT_ML_MODEL_PATH)

    def test_dataset_and_report_assets_exist(self) -> None:
        self.assertTrue(DATA_PATH.exists(), "tabular_patients.csv should exist")
        df = pd.read_csv(DATA_PATH)
        self.assertGreaterEqual(len(df), 2000)
        for col in FEATURE_COLUMNS + ["risk_level"]:
            self.assertIn(col, df.columns)
        self.assertEqual(set(df["risk_level"].unique()), set(RISK_LEVELS))

        self.assertTrue((REPORT_ASSETS_DIR / "ml_confusion_matrix.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "ml_model_comparison.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "ml_feature_importance.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "ml_metrics.json").exists())

    def test_prediction_contract_on_static_scenario(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)

        results = {}
        for pid, patient in mgr.state.patients.items():
            pred, details = self.predictor.predict(patient)
            results[pid] = (pred, details)

            # Verify Predicate contract
            self.assertEqual(pred.name, PRED_ML_RISK)
            self.assertEqual(pred.args[0], pid)
            self.assertIn(pred.args[1], RISK_LEVELS)
            self.assertGreaterEqual(pred.args[2], 0.0)
            self.assertLessEqual(pred.args[2], 1.0)

            # Verify details dict contract
            self.assertEqual(details[KEY_RISK_LEVEL], pred.args[1])
            self.assertAlmostEqual(
                sum(details[KEY_PROBABILITIES].values()), 1.0, places=2
            )
            self.assertGreaterEqual(details[KEY_CONFIDENCE], 0.0)

        # Verify clinically coherent triage on P1, P2, P3
        self.assertIn(results["P1"][0].args[1], {RISK_HIGH, RISK_CRITICAL})
        self.assertGreaterEqual(results["P1"][0].args[2], 0.70)
        self.assertEqual(results["P2"][0].args[1], RISK_MEDIUM)
        self.assertEqual(results["P3"][0].args[1], RISK_LOW)

    def test_dynamic_shock_updates_ml_predictions(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        # Shock A: newly arrived P4 should be High or Critical
        mgr_a = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_a.apply_dynamic_event(dyn["events"]["shock_a_resource_loss_and_arrival"])
        pred_p4, _ = self.predictor.predict(mgr_a.state.patients["P4"])
        self.assertIn(pred_p4.args[1], {RISK_HIGH, RISK_CRITICAL})

        # Shock B: deteriorated P2 should escalate from Medium to High or Critical
        mgr_b = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_b.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])
        pred_p2_after, _ = self.predictor.predict(mgr_b.state.patients["P2"])
        self.assertIn(pred_p2_after.args[1], {RISK_HIGH, RISK_CRITICAL})


if __name__ == "__main__":
    unittest.main()
