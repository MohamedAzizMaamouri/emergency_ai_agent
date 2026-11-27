"""End-to-end integration tests for Block 6 (IntelligentAgent & Dynamic Replanning)."""

import unittest

from block6_agent import IntelligentAgent
from shared.constants import (
    BED_EMERGENCY,
    BED_ICU,
    PRED_REQ_ICU,
    RES_BED,
    RES_NURSE,
    RISK_CRITICAL,
    RISK_MEDIUM,
    SYMPTOM_CHEST_PAIN,
    SYMPTOM_SHORTNESS_OF_BREATH,
)
from shared.schemas import PatientData, Predicate, VitalSnapshot


class TestBlock6IntelligentAgent(unittest.TestCase):
    def test_static_end_to_end_cycle(self) -> None:
        agent = IntelligentAgent.from_scenario()
        res = agent.run_cycle("Static End-to-End Scenario")

        self.assertEqual(res.cycle_id, 1)
        self.assertGreater(len(res.base_facts), 10)
        self.assertEqual(set(res.ml_predictions.keys()), {"P1", "P2", "P3"})
        self.assertEqual(set(res.dl_predictions.keys()), {"P1", "P2", "P3"})

        # Block 2: P1 critical + resolution proof for RequiresICU(P1)
        self.assertEqual(res.reasoning.requirements["P1"].risk_level, RISK_CRITICAL)
        self.assertEqual(res.reasoning.requirements["P2"].risk_level, RISK_MEDIUM)
        proven, _ = res.reasoning.resolution_traces[str(Predicate(PRED_REQ_ICU, ("P1",)))]
        self.assertTrue(proven)

        # Block 4: A* and UCS match optimal cost
        self.assertTrue(res.search_astar.success)
        self.assertIsNotNone(res.search_ucs)
        self.assertEqual(res.search_astar.total_cost, res.search_ucs.total_cost)
        self.assertEqual(res.search_astar.allocations["P1"].bed_id, "ICU1")
        self.assertEqual(res.search_astar.allocations["P1"].doctor_id, "D1")
        self.assertTrue(res.search_astar.allocations["P3"].deferred)

        # Block 5: Valid ordered STRIPS plan
        self.assertTrue(res.plan.is_valid)
        self.assertGreaterEqual(len(res.plan.actions), 10)

    def test_dynamic_shock_a_invalidates_and_replans(self) -> None:
        agent = IntelligentAgent.from_scenario()
        agent.run_cycle("Initial Static Scenario")

        res2, report = agent.inject_named_shock("shock_a_resource_loss_and_arrival")

        self.assertEqual(res2.cycle_id, 2)
        self.assertTrue(report["previous_plan_obsolete"])
        self.assertFalse(report["previous_plan_still_executable"])
        self.assertGreater(len(report["invalidation_reasons"]), 0)
        self.assertGreater(len(report["allocation_changes"]), 0)

        # New plan is valid, avoids ICU1, and serves both critical P1 and P4
        self.assertTrue(res2.plan.is_valid)
        self.assertFalse(res2.search_astar.allocations["P1"].deferred)
        self.assertFalse(res2.search_astar.allocations["P4"].deferred)
        for pid in ("P1", "P4"):
            bed_id = res2.search_astar.allocations[pid].bed_id
            self.assertEqual(agent.env_manager.state.beds[bed_id].bed_type, BED_EMERGENCY)
        self.assertNotIn("ReserveICUBed", [a.action_name for a in res2.plan.actions])

    def test_dynamic_shock_b_deterioration_triggers_replanning(self) -> None:
        agent = IntelligentAgent.from_scenario()
        agent.run_cycle("Initial Static Scenario")

        res2, report = agent.inject_named_shock("shock_b_patient_deterioration")

        self.assertEqual(res2.cycle_id, 2)
        self.assertTrue(report["previous_plan_obsolete"])
        self.assertEqual(res2.reasoning.requirements["P2"].risk_level, RISK_CRITICAL)
        self.assertTrue(res2.plan.is_valid)
        urgent_evals = {
            a.args[0]
            for a in res2.plan.actions
            if a.action_name == "PerformUrgentEvaluation"
        }
        self.assertEqual(urgent_evals, {"P1", "P2"})

    def test_interactive_helpers_and_reset(self) -> None:
        agent = IntelligentAgent.from_scenario()
        agent.run_cycle("Initial")

        # Toggle ICU1 unavailable directly
        res_toggle, rep_toggle = agent.toggle_resource_and_replan(RES_BED, "ICU1", False)
        self.assertTrue(res_toggle.plan.is_valid)
        self.assertFalse(rep_toggle["previous_plan_still_executable"])
        self.assertNotEqual(res_toggle.search_astar.allocations["P1"].bed_id, "ICU1")

        # Toggle nurse N1 unavailable directly -> replans using N2 for P1
        res_nurse, rep_nurse = agent.toggle_resource_and_replan(RES_NURSE, "N1", False)
        self.assertTrue(res_nurse.plan.is_valid)
        self.assertTrue(rep_nurse["previous_plan_obsolete"])
        self.assertEqual(res_nurse.search_astar.allocations["P1"].nurse_id, "N2")

        # Add a new custom critical patient
        snap = VitalSnapshot(138.0, 80.0, 85.0, 39.3, 30.0)
        new_p = PatientData(
            patient_id="P9",
            age=70,
            current_vitals=snap,
            vitals_history=[snap] * 5,
            symptoms=[SYMPTOM_CHEST_PAIN, SYMPTOM_SHORTNESS_OF_BREATH],
        )
        res_add, rep_add = agent.add_patient_and_replan(new_p)
        self.assertTrue(res_add.plan.is_valid)
        self.assertIn("P9", res_add.reasoning.requirements)
        self.assertTrue(rep_add["previous_plan_obsolete"])

        # Reset returns cleanly to Cycle 1 with ICU1 available again
        res_reset = agent.reset_to_scenario(run_initial_cycle=True)
        self.assertIsNotNone(res_reset)
        self.assertEqual(res_reset.cycle_id, 1)
        self.assertEqual(len(agent.history), 1)
        self.assertEqual(res_reset.search_astar.allocations["P1"].bed_id, "ICU1")
        self.assertEqual(agent.env_manager.state.beds["ICU1"].bed_type, BED_ICU)


if __name__ == "__main__":
    unittest.main()
