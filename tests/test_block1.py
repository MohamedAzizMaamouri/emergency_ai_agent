"""Unit tests for Block 1: EnvironmentManager, PredicateConverter, and Scenarios."""

import json
import tempfile
import unittest
from pathlib import Path

from block1_environment import EnvironmentManager, format_predicates
from shared.constants import (
    PRED_AVAILABLE,
    PRED_BED_RESERVED,
    PRED_BED_TYPE,
    PRED_DOC_ASSIGNED,
    PRED_HAS_SYMPTOM,
    PRED_LOW_BP,
    PRED_LOW_SPO2,
    PRED_PATIENT,
    PRED_PATIENT_UNDER_TREATMENT,
    PRED_PATIENT_WAITING,
    PRED_SPECIALTY,
    RES_BED,
    SPEC_CARDIOLOGY,
    STATUS_UNDER_TREATMENT,
    SYMPTOM_CHEST_PAIN,
    SYMPTOM_SHORTNESS_OF_BREATH,
    VITALS_SEQUENCE_LENGTH,
)
from shared.schemas import PatientData, Predicate, ResourceAllocation, VitalSnapshot

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


class TestBlock1Environment(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = EnvironmentManager.load_from_json(STATIC_SCENARIO)

    def test_static_scenario_loads_all_entities(self) -> None:
        state = self.manager.state
        self.assertEqual(set(state.patients.keys()), {"P1", "P2", "P3"})
        self.assertEqual(set(state.doctors.keys()), {"D1", "D2"})
        self.assertEqual(set(state.nurses.keys()), {"N1", "N2"})
        self.assertEqual(set(state.beds.keys()), {"ICU1", "EB1", "EB2", "EX1"})
        self.assertEqual(set(state.equipment.keys()), {"EQ1", "EQ2"})

        for patient in state.patients.values():
            self.assertEqual(len(patient.vitals_history), VITALS_SEQUENCE_LENGTH)

    def test_predicate_conversion_matches_clinical_thresholds(self) -> None:
        facts = self.manager.to_predicates()

        # P1 has critical vitals & symptoms
        self.assertIn(Predicate(PRED_PATIENT, ("P1",)), facts)
        self.assertIn(Predicate(PRED_LOW_BP, ("P1",)), facts)
        self.assertIn(Predicate(PRED_LOW_SPO2, ("P1",)), facts)
        self.assertIn(Predicate(PRED_HAS_SYMPTOM, ("P1", SYMPTOM_CHEST_PAIN)), facts)
        self.assertIn(Predicate(PRED_HAS_SYMPTOM, ("P1", SYMPTOM_SHORTNESS_OF_BREATH)), facts)
        self.assertIn(Predicate(PRED_PATIENT_WAITING, ("P1",)), facts)

        # P2 & P3 are stable -> should NOT have LowBP or LowSpO2
        self.assertNotIn(Predicate(PRED_LOW_BP, ("P2",)), facts)
        self.assertNotIn(Predicate(PRED_LOW_SPO2, ("P2",)), facts)
        self.assertNotIn(Predicate(PRED_LOW_BP, ("P3",)), facts)
        self.assertNotIn(Predicate(PRED_LOW_SPO2, ("P3",)), facts)

        # Doctors & Beds
        self.assertIn(Predicate(PRED_SPECIALTY, ("D1", SPEC_CARDIOLOGY)), facts)
        self.assertIn(Predicate(PRED_BED_TYPE, ("ICU1", "ICU")), facts)
        self.assertIn(Predicate(PRED_AVAILABLE, ("ICU1",)), facts)
        self.assertTrue(len(format_predicates(facts)) == len(facts))

    def test_dynamic_vital_update_keeps_rolling_window_of_five(self) -> None:
        new_snap = VitalSnapshot(140.0, 78.0, 84.0, 39.5, 32.0)
        self.manager.update_patient_vitals("P1", new_snap)

        p1 = self.manager.state.patients["P1"]
        self.assertEqual(len(p1.vitals_history), VITALS_SEQUENCE_LENGTH)
        self.assertEqual(p1.current_vitals.heart_rate, 140.0)
        self.assertEqual(p1.vitals_history[-1].heart_rate, 140.0)
        # Oldest t1 (105) should have been shifted out; new t1 should be old t2 (112)
        self.assertEqual(p1.vitals_history[0].heart_rate, 112.0)

    def test_add_patient_pads_short_vitals_history(self) -> None:
        snap = VitalSnapshot(85.0, 120.0, 98.0, 37.0, 16.0)
        p_new = PatientData(
            patient_id="P99",
            age=25,
            current_vitals=snap,
            vitals_history=[snap],
            symptoms=[],
        )
        self.manager.add_patient(p_new)
        self.assertEqual(
            len(self.manager.state.patients["P99"].vitals_history),
            VITALS_SEQUENCE_LENGTH,
        )

    def test_resource_availability_and_assignments_update_predicates(self) -> None:
        self.manager.set_resource_availability(RES_BED, "ICU1", False)
        facts = self.manager.to_predicates()
        self.assertNotIn(Predicate(PRED_AVAILABLE, ("ICU1",)), facts)

        # Restore ICU1 and record an assignment
        self.manager.set_resource_availability(RES_BED, "ICU1", True)
        self.manager.record_assignment(
            ResourceAllocation(patient_id="P1", doctor_id="D1", bed_id="ICU1"),
            mark_under_treatment=True,
        )
        facts2 = self.manager.to_predicates()
        self.assertNotIn(Predicate(PRED_AVAILABLE, ("ICU1",)), facts2)
        self.assertNotIn(Predicate(PRED_AVAILABLE, ("D1",)), facts2)
        self.assertIn(Predicate(PRED_DOC_ASSIGNED, ("P1", "D1")), facts2)
        self.assertIn(Predicate(PRED_BED_RESERVED, ("P1", "ICU1")), facts2)
        self.assertIn(Predicate(PRED_PATIENT_UNDER_TREATMENT, ("P1",)), facts2)
        self.assertNotIn(Predicate(PRED_PATIENT_WAITING, ("P1",)), facts2)
        self.assertEqual(self.manager.state.patients["P1"].status, STATUS_UNDER_TREATMENT)

    def test_dynamic_shocks_a_and_b(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        # Shock A: ICU1 unavailable + P4 arrives
        mgr_a = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_a.apply_dynamic_event(dyn["events"]["shock_a_resource_loss_and_arrival"])
        facts_a = mgr_a.to_predicates()
        self.assertNotIn(Predicate(PRED_AVAILABLE, ("ICU1",)), facts_a)
        self.assertIn("P4", mgr_a.state.patients)
        self.assertIn(Predicate(PRED_LOW_BP, ("P4",)), facts_a)
        self.assertIn(Predicate(PRED_LOW_SPO2, ("P4",)), facts_a)

        # Shock B: P2 deteriorates into LowBP + LowSpO2
        mgr_b = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr_b.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])
        facts_b = mgr_b.to_predicates()
        self.assertIn(Predicate(PRED_LOW_BP, ("P2",)), facts_b)
        self.assertIn(Predicate(PRED_LOW_SPO2, ("P2",)), facts_b)
        self.assertEqual(
            len(mgr_b.state.patients["P2"].vitals_history), VITALS_SEQUENCE_LENGTH
        )

    def test_json_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "roundtrip.json"
            self.manager.save_to_json(out_path)
            reloaded = EnvironmentManager.load_from_json(out_path)
            self.assertEqual(self.manager.to_predicates(), reloaded.to_predicates())


if __name__ == "__main__":
    unittest.main()
