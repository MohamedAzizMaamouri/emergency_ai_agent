"""Unit tests for Block 3 (Deep Learning): temporal dataset, LSTM model, DLRiskPredictor, and Block 2 integration."""

import json
import unittest
from pathlib import Path

import numpy as np

from block1_environment import EnvironmentManager
from block2_reasoning import ReasoningEngine
from block3_ml_dl import DLRiskPredictor, MLRiskPredictor
from block3_ml_dl.dl_predictor import DEFAULT_DL_MODEL_PATH
from block3_ml_dl.dl_train import DATA_PATH, REPORT_ASSETS_DIR
from shared.constants import (
    DL_CONFIDENCE_THRESHOLD,
    KEY_CONFIDENCE,
    KEY_PROBABILITIES,
    KEY_RISK_LEVEL,
    PRED_CRITICAL_RISK,
    PRED_DL_RISK,
    PRED_REQ_ICU,
    RISK_CRITICAL,
    RISK_LEVELS,
    RISK_LOW,
    RISK_MEDIUM,
    VITAL_FEATURE_NAMES,
    VITALS_SEQUENCE_LENGTH,
)
from shared.schemas import PatientData, Predicate, VitalSnapshot

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


class TestBlock3DL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dl_predictor = DLRiskPredictor(DEFAULT_DL_MODEL_PATH)
        cls.ml_predictor = MLRiskPredictor()

    def test_dataset_and_report_assets_exist(self) -> None:
        self.assertTrue(DATA_PATH.exists(), "temporal_patients.npz should exist")
        data = np.load(DATA_PATH)
        X, y = data["X"], data["y"]
        self.assertEqual(X.ndim, 3)
        self.assertGreaterEqual(X.shape[0], 2000)
        self.assertEqual(X.shape[1], VITALS_SEQUENCE_LENGTH)
        self.assertEqual(X.shape[2], len(VITAL_FEATURE_NAMES))
        self.assertEqual(y.shape, (X.shape[0],))
        self.assertEqual(set(y.tolist()), {0, 1, 2, 3})

        self.assertTrue(DEFAULT_DL_MODEL_PATH.exists())
        self.assertTrue((REPORT_ASSETS_DIR / "dl_training_curves.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "dl_confusion_matrix.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "dl_metrics.json").exists())

    def test_prediction_contract_on_static_scenario(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)

        results = {}
        for pid, patient in mgr.state.patients.items():
            pred, details = self.dl_predictor.predict(patient)
            results[pid] = (pred, details)

            # Verify Predicate contract
            self.assertEqual(pred.name, PRED_DL_RISK)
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

        # P1 deteriorating trajectory must be Critical >= 0.75 (triggers KB Rule R5)
        self.assertEqual(results["P1"][0].args[1], RISK_CRITICAL)
        self.assertGreaterEqual(results["P1"][0].args[2], DL_CONFIDENCE_THRESHOLD)
        self.assertEqual(results["P2"][0].args[1], RISK_MEDIUM)
        self.assertEqual(results["P3"][0].args[1], RISK_LOW)

    def test_temporal_direction_deteriorating_vs_recovering(self) -> None:
        deteriorating = PatientData(
            patient_id="P_DET",
            age=65,
            current_vitals=VitalSnapshot(136.0, 82.0, 86.0, 39.2, 29.0),
            vitals_history=[
                VitalSnapshot(104.0, 112.0, 95.0, 38.2, 20.0),
                VitalSnapshot(112.0, 104.0, 93.0, 38.5, 22.0),
                VitalSnapshot(120.0, 96.0, 91.0, 38.7, 25.0),
                VitalSnapshot(128.0, 88.0, 88.0, 39.0, 27.0),
                VitalSnapshot(136.0, 82.0, 86.0, 39.2, 29.0),
            ],
        )
        recovering = PatientData(
            patient_id="P_REC",
            age=65,
            current_vitals=VitalSnapshot(92.0, 118.0, 96.5, 37.9, 18.0),
            vitals_history=[
                VitalSnapshot(118.0, 96.0, 91.5, 38.9, 25.0),
                VitalSnapshot(111.0, 102.0, 93.0, 38.6, 23.0),
                VitalSnapshot(104.0, 108.0, 94.5, 38.4, 21.0),
                VitalSnapshot(98.0, 113.0, 95.5, 38.1, 19.0),
                VitalSnapshot(92.0, 118.0, 96.5, 37.9, 18.0),
            ],
        )

        pred_det, _ = self.dl_predictor.predict(deteriorating)
        pred_rec, _ = self.dl_predictor.predict(recovering)

        self.assertEqual(pred_det.args[1], RISK_CRITICAL)
        self.assertIn(pred_rec.args[1], {RISK_LOW, RISK_MEDIUM})

    def test_dynamic_shocks_update_dl_predictions(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        # Shock A: newly arrived P4 must be Critical >= 0.75
        mgr_a = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_a.apply_dynamic_event(dyn["events"]["shock_a_resource_loss_and_arrival"])
        pred_p4, _ = self.dl_predictor.predict(mgr_a.state.patients["P4"])
        self.assertEqual(pred_p4.args[1], RISK_CRITICAL)
        self.assertGreaterEqual(pred_p4.args[2], DL_CONFIDENCE_THRESHOLD)

        # Shock B: deteriorated P2 must escalate from Medium to Critical >= 0.75
        mgr_b = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_b.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])
        pred_p2_after, _ = self.dl_predictor.predict(mgr_b.state.patients["P2"])
        self.assertEqual(pred_p2_after.args[1], RISK_CRITICAL)
        self.assertGreaterEqual(pred_p2_after.args[2], DL_CONFIDENCE_THRESHOLD)

    def test_sequence_padding_for_short_history(self) -> None:
        snap = VitalSnapshot(80.0, 120.0, 99.0, 36.8, 15.0)
        short_patient = PatientData(
            patient_id="P_SHORT",
            age=28,
            current_vitals=snap,
            vitals_history=[snap, snap],
        )
        seq = self.dl_predictor.extract_sequence(short_patient)
        self.assertEqual(seq.shape, (1, VITALS_SEQUENCE_LENGTH, len(VITAL_FEATURE_NAMES)))
        pred, _ = self.dl_predictor.predict(short_patient)
        self.assertEqual(pred.args[1], RISK_LOW)

    def test_end_to_end_dl_bridge_to_block2_reasoning(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        facts = mgr.to_predicates()
        for patient in mgr.state.patients.values():
            ml_pred, _ = self.ml_predictor.predict(patient)
            dl_pred, _ = self.dl_predictor.predict(patient)
            facts.add(ml_pred)
            facts.add(dl_pred)

        engine = ReasoningEngine()
        out = engine.run(facts)

        self.assertIn(Predicate(PRED_CRITICAL_RISK, ("P1",)), out.all_facts)
        self.assertIn(Predicate(PRED_REQ_ICU, ("P1",)), out.all_facts)
        proven, trace = out.resolution_traces[str(Predicate(PRED_REQ_ICU, ("P1",)))]
        self.assertTrue(proven)
        self.assertGreater(len(trace), 0)
        self.assertEqual(out.requirements["P1"].risk_level, RISK_CRITICAL)


if __name__ == "__main__":
    unittest.main()
