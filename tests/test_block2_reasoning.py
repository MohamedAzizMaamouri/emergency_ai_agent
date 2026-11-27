"""Unit tests for Block 2: Unification, Deduction, Resolution, and ReasoningEngine."""

import json
import unittest
from pathlib import Path

from block1_environment import EnvironmentManager
from block2_reasoning import (
    KnowledgeBase,
    ReasoningEngine,
    forward_chain,
    is_variable,
    resolve_query,
    substitute,
    unify,
)
from block3_ml_dl import MLRiskPredictor
from shared.constants import (
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    PRED_CRITICAL_RISK,
    PRED_DL_RISK,
    PRED_HIGH_RISK,
    PRED_LOW_RISK,
    PRED_MEDIUM_RISK,
    PRED_PATIENT,
    PRED_PATIENT_WAITING,
    PRED_REQ_EMERG_BED,
    PRED_REQ_EXAM_ROOM,
    PRED_REQ_ICU,
    PRED_REQ_SPECIALIST,
    PRED_REQ_URGENT_EVAL,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    SPEC_CARDIOLOGY,
)
from shared.schemas import Predicate

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


class TestBlock2Reasoning(unittest.TestCase):
    def test_unification_project_pdf_example(self) -> None:
        # Exact example from Project.pdf pages 3-4
        p_var = Predicate(PRED_REQ_SPECIALIST, ("x", SPEC_CARDIOLOGY))
        p_const = Predicate(PRED_REQ_SPECIALIST, ("P1", SPEC_CARDIOLOGY))

        self.assertTrue(is_variable("x"))
        self.assertFalse(is_variable("P1"))
        self.assertFalse(is_variable(SPEC_CARDIOLOGY))

        subst = unify(p_var, p_const)
        self.assertEqual(subst, {"x": "P1"})
        self.assertEqual(substitute(p_var, subst), p_const)

        # Mismatched predicate names or polarity must fail
        self.assertIsNone(unify(p_var, p_const.negate()))
        self.assertIsNone(
            unify(p_var, Predicate(PRED_REQ_ICU, ("P1",)))
        )

    def test_threshold_conditions_enforced_in_deduction_and_resolution(self) -> None:
        low_conf_facts = {
            Predicate(PRED_PATIENT, ("P9",)),
            Predicate(PRED_PATIENT_WAITING, ("P9",)),
            Predicate(PRED_DL_RISK, ("P9", RISK_CRITICAL, 0.50)),  # below 0.75 threshold
        }
        kb = KnowledgeBase(facts=low_conf_facts)
        all_facts, derived, _ = forward_chain(kb)
        self.assertNotIn(Predicate(PRED_CRITICAL_RISK, ("P9",)), all_facts)
        self.assertNotIn(Predicate(PRED_REQ_ICU, ("P9",)), derived)

        proven, _ = resolve_query(kb, Predicate(PRED_REQ_ICU, ("P9",)))
        self.assertFalse(proven)

        # High confidence (>= 0.75) MUST prove RequiresICU(P9)
        high_conf_facts = {
            Predicate(PRED_PATIENT, ("P9",)),
            Predicate(PRED_PATIENT_WAITING, ("P9",)),
            Predicate(PRED_DL_RISK, ("P9", RISK_CRITICAL, 0.91)),
        }
        kb_hi = KnowledgeBase(facts=high_conf_facts)
        proven_hi, trace_hi = resolve_query(kb_hi, Predicate(PRED_REQ_ICU, ("P9",)))
        self.assertTrue(proven_hi)
        self.assertTrue(any("EMPTY CLAUSE" in line for line in trace_hi))

    def test_end_to_end_block1_ml_dl_to_block2_static_scenario(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        ml_pred = MLRiskPredictor()
        engine = ReasoningEngine()

        base_facts = mgr.to_predicates()
        for patient in mgr.get_waiting_patients():
            ml_fact, _ = ml_pred.predict(patient)
            base_facts.add(ml_fact)

        # Simulate Worker 2's temporal DL prediction for P1 (matching Project.pdf)
        base_facts.add(Predicate(PRED_DL_RISK, ("P1", RISK_CRITICAL, 0.91)))

        queries = [
            Predicate(PRED_REQ_ICU, ("P1",)),
            Predicate(PRED_REQ_URGENT_EVAL, ("P1",)),
            Predicate(PRED_REQ_ICU, ("P3",)),
        ]
        out = engine.run(base_facts, queries=queries)

        # Derived facts check
        self.assertIn(Predicate(PRED_HIGH_RISK, ("P1",)), out.derived_facts)
        self.assertIn(Predicate(PRED_CRITICAL_RISK, ("P1",)), out.derived_facts)
        self.assertIn(Predicate(PRED_REQ_ICU, ("P1",)), out.derived_facts)
        self.assertIn(Predicate(PRED_REQ_URGENT_EVAL, ("P1",)), out.derived_facts)
        self.assertIn(
            Predicate(PRED_REQ_SPECIALIST, ("P1", SPEC_CARDIOLOGY)), out.derived_facts
        )
        self.assertIn(Predicate(PRED_MEDIUM_RISK, ("P2",)), out.derived_facts)
        self.assertIn(Predicate(PRED_REQ_EMERG_BED, ("P2",)), out.derived_facts)
        self.assertIn(Predicate(PRED_LOW_RISK, ("P3",)), out.derived_facts)
        self.assertIn(Predicate(PRED_REQ_EXAM_ROOM, ("P3",)), out.derived_facts)

        # Deduction trace non-empty
        self.assertGreater(len(out.deduction_trace), 5)

        # Resolution traces check
        p1_icu_ok, p1_icu_trace = out.resolution_traces["RequiresICU(P1)"]
        self.assertTrue(p1_icu_ok)
        self.assertTrue(any("EMPTY CLAUSE" in line for line in p1_icu_trace))

        p1_eval_ok, _ = out.resolution_traces["RequiresUrgentEvaluation(P1)"]
        self.assertTrue(p1_eval_ok)

        p3_icu_ok, _ = out.resolution_traces["RequiresICU(P3)"]
        self.assertFalse(p3_icu_ok)

        # Structured PatientRequirements handoff for Block 4 Search
        req_p1 = out.requirements["P1"]
        self.assertEqual(req_p1.risk_level, RISK_CRITICAL)
        self.assertEqual(req_p1.required_bed_type, BED_ICU)
        self.assertEqual(req_p1.required_specialty, SPEC_CARDIOLOGY)
        self.assertTrue(req_p1.requires_urgent_eval)

        req_p2 = out.requirements["P2"]
        self.assertEqual(req_p2.risk_level, RISK_MEDIUM)
        self.assertEqual(req_p2.required_bed_type, BED_EMERGENCY)
        self.assertIsNone(req_p2.required_specialty)
        self.assertFalse(req_p2.requires_urgent_eval)

        req_p3 = out.requirements["P3"]
        self.assertEqual(req_p3.risk_level, RISK_LOW)
        self.assertEqual(req_p3.required_bed_type, BED_EXAM)
        self.assertIsNone(req_p3.required_specialty)
        self.assertFalse(req_p3.requires_urgent_eval)

    def test_dynamic_shock_b_escalates_p2_requirements(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])

        ml_pred = MLRiskPredictor()
        base_facts = mgr.to_predicates()
        for patient in mgr.get_waiting_patients():
            ml_fact, _ = ml_pred.predict(patient)
            base_facts.add(ml_fact)

        engine = ReasoningEngine()
        out = engine.run(base_facts, queries=[Predicate(PRED_REQ_ICU, ("P2",))])

        p2_icu_ok, _ = out.resolution_traces["RequiresICU(P2)"]
        self.assertTrue(p2_icu_ok)
        self.assertEqual(out.requirements["P2"].risk_level, RISK_CRITICAL)
        self.assertEqual(out.requirements["P2"].required_bed_type, BED_ICU)
        self.assertTrue(out.requirements["P2"].requires_urgent_eval)


if __name__ == "__main__":
    unittest.main()
