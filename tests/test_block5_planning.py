"""Unit and integration tests for Block 5 (STRIPS Planning & Plan Validation)."""

import json
import unittest
from pathlib import Path

from block1_environment import EnvironmentManager
from block2_reasoning import ReasoningEngine
from block3_ml_dl import DLRiskPredictor, MLRiskPredictor
from block4_search import ResourceAllocator
from block5_planning import (
    ActionPlanner,
    make_assign_doctor,
    make_assign_nurse,
    make_reserve_icu_bed,
    make_start_monitoring,
    make_transfer_patient,
    validate_plan,
)
from shared.constants import ALGO_ASTAR

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


def _run_blocks_1_to_4(mgr: EnvironmentManager):
    ml = MLRiskPredictor()
    dl = DLRiskPredictor()
    base_facts = mgr.to_predicates()
    for patient in mgr.state.patients.values():
        ml_pred, _ = ml.predict(patient)
        dl_pred, _ = dl.predict(patient)
        base_facts.add(ml_pred)
        base_facts.add(dl_pred)

    reasoning = ReasoningEngine().run(base_facts)
    search_out = ResourceAllocator.solve(mgr.state, reasoning.requirements, ALGO_ASTAR)
    return reasoning, search_out


class TestBlock5Planning(unittest.TestCase):
    def test_static_scenario_end_to_end_valid_ordered_plan(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        reasoning, search_out = _run_blocks_1_to_4(mgr)

        plan_out = ActionPlanner.generate_plan(
            initial_facts=reasoning.all_facts,
            search_out=search_out,
            reqs=reasoning.requirements,
        )

        self.assertTrue(plan_out.is_valid, "\n".join(plan_out.validation_trace))
        action_strs = [str(a) for a in plan_out.actions]

        # Strict causal ordering for P1 (Critical, ICU1, D1, N1)
        idx_doc_p1 = action_strs.index("AssignDoctor(P1, D1)")
        idx_nurse_p1 = action_strs.index("AssignNurse(P1, N1)")
        idx_icu_p1 = action_strs.index("ReserveICUBed(P1, ICU1)")
        idx_eval_p1 = action_strs.index("PerformUrgentEvaluation(P1, D1)")
        idx_xfer_p1 = action_strs.index("TransferPatient(P1, ICU1)")
        idx_mon_p1 = action_strs.index("StartMonitoring(P1, ICU1, N1)")
        idx_re_p1 = action_strs.index("PerformFollowUpEvaluation(P1, D1)")

        self.assertLess(idx_doc_p1, idx_eval_p1)
        self.assertLess(idx_icu_p1, idx_xfer_p1)
        self.assertLess(idx_eval_p1, idx_xfer_p1)
        self.assertLess(idx_xfer_p1, idx_mon_p1)
        self.assertLess(idx_nurse_p1, idx_mon_p1)
        self.assertLess(idx_mon_p1, idx_re_p1)

        # Strict causal ordering for P2 (Medium, Emergency bed, D2, N2)
        p2_bed = search_out.allocations["P2"].bed_id
        idx_doc_p2 = action_strs.index("AssignDoctor(P2, D2)")
        idx_nurse_p2 = action_strs.index("AssignNurse(P2, N2)")
        idx_bed_p2 = action_strs.index(f"ReserveEmergencyBed(P2, {p2_bed})")
        idx_xfer_p2 = action_strs.index(f"TransferPatient(P2, {p2_bed})")
        idx_mon_p2 = action_strs.index(f"StartMonitoring(P2, {p2_bed}, N2)")

        self.assertLess(idx_doc_p2, idx_xfer_p2)
        self.assertLess(idx_bed_p2, idx_xfer_p2)
        self.assertLess(idx_xfer_p2, idx_mon_p2)
        self.assertLess(idx_nurse_p2, idx_mon_p2)

    def test_shock_a_invalidates_old_plan_and_replans_validly(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        # 1. Static plan
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        reasoning_before, search_before = _run_blocks_1_to_4(mgr)
        old_plan = ActionPlanner.generate_plan(
            reasoning_before.all_facts, search_before, reasoning_before.requirements
        )
        self.assertTrue(old_plan.is_valid)

        # 2. Apply Shock A (ICU1 unavailable + P4 critical arrives)
        mgr.apply_dynamic_event(dyn["events"]["shock_a_resource_loss_and_arrival"])
        reasoning_after, search_after = _run_blocks_1_to_4(mgr)

        # Old plan MUST now fail validation against the updated state (ICU1 unavailable!)
        still_valid, invalid_trace = validate_plan(
            reasoning_after.all_facts, old_plan.actions
        )
        self.assertFalse(still_valid)
        self.assertTrue(any("[INVALID]" in line for line in invalid_trace))

        # 3. Replanned actions MUST be valid and use Emergency beds instead of ICU1
        new_plan = ActionPlanner.generate_plan(
            reasoning_after.all_facts, search_after, reasoning_after.requirements
        )
        self.assertTrue(new_plan.is_valid, "\n".join(new_plan.validation_trace))
        action_names = [a.action_name for a in new_plan.actions]
        self.assertNotIn("ReserveICUBed", action_names)
        self.assertEqual(action_names.count("ReserveEmergencyBed"), 2)
        self.assertEqual(action_names.count("PerformUrgentEvaluation"), 2)

    def test_shock_b_deteriorated_p2_receives_urgent_workflow(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])
        reasoning, search_out = _run_blocks_1_to_4(mgr)

        plan_out = ActionPlanner.generate_plan(
            reasoning.all_facts, search_out, reasoning.requirements
        )
        self.assertTrue(plan_out.is_valid, "\n".join(plan_out.validation_trace))
        eval_patients = {
            a.args[0]
            for a in plan_out.actions
            if a.action_name == "PerformUrgentEvaluation"
        }
        self.assertEqual(eval_patients, {"P1", "P2"})

    def test_validator_rejects_illegal_action_sequences(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        reasoning, _ = _run_blocks_1_to_4(mgr)
        facts = reasoning.all_facts

        # 1. Transfer before reserving bed
        ok, trace = validate_plan(
            facts, [make_transfer_patient("P1", "ICU1", "D1", requires_urgent_eval=True)]
        )
        self.assertFalse(ok)
        self.assertIn("[INVALID]", trace[-1])

        # 2. Start monitoring before transferring patient
        ok, trace = validate_plan(facts, [make_start_monitoring("P1", "ICU1")])
        self.assertFalse(ok)
        self.assertIn("[INVALID]", trace[-1])

        # 3. Double-assigning busy doctor D1
        ok, trace = validate_plan(
            facts,
            [
                make_assign_doctor("P1", "D1"),
                make_assign_doctor("P2", "D1"),
            ],
        )
        self.assertFalse(ok)
        self.assertIn("[INVALID]", trace[-1])

        # 4. Reserving ICU bed for non-critical patient P2
        ok, trace = validate_plan(facts, [make_reserve_icu_bed("P2", "ICU1")])
        self.assertFalse(ok)
        self.assertIn("[INVALID]", trace[-1])

        # 5. Double-assigning busy nurse N1
        ok, trace = validate_plan(
            facts,
            [
                make_assign_nurse("P1", "N1"),
                make_assign_nurse("P2", "N1"),
            ],
        )
        self.assertFalse(ok)
        self.assertIn("[INVALID]", trace[-1])


if __name__ == "__main__":
    unittest.main()
