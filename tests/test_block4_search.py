"""Unit and integration tests for Block 4 (Search & Intelligent Resource Allocation)."""

import json
import unittest
from pathlib import Path

from block1_environment import EnvironmentManager
from block2_reasoning import ReasoningEngine
from block3_ml_dl import DLRiskPredictor, MLRiskPredictor
from block4_search import ResourceAllocationProblem, ResourceAllocator
from block4_search.benchmarks import REPORT_ASSETS_DIR, _build_benchmark_case
from shared.constants import ALGO_ASTAR, ALGO_UCS, BED_EMERGENCY, BED_ICU

ROOT = Path(__file__).resolve().parent.parent
STATIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_static.json"
DYNAMIC_SCENARIO = ROOT / "data" / "scenarios" / "scenario_dynamic.json"


def _run_pipeline_to_requirements(mgr: EnvironmentManager):
    ml = MLRiskPredictor()
    dl = DLRiskPredictor()
    facts = mgr.to_predicates()
    for patient in mgr.state.patients.values():
        ml_pred, _ = ml.predict(patient)
        dl_pred, _ = dl.predict(patient)
        facts.add(ml_pred)
        facts.add(dl_pred)
    return ReasoningEngine().run(facts).requirements


def _assert_no_double_booking(tc: unittest.TestCase, allocations) -> None:
    used_beds = set()
    used_docs = set()
    used_nurses = set()
    for alloc in allocations.values():
        if alloc.deferred:
            tc.assertIsNone(alloc.bed_id)
            tc.assertIsNone(alloc.doctor_id)
            tc.assertIsNone(alloc.nurse_id)
            continue
        tc.assertIsNotNone(alloc.bed_id)
        tc.assertIsNotNone(alloc.doctor_id)
        tc.assertNotIn(alloc.bed_id, used_beds, f"Double-booked bed {alloc.bed_id}")
        tc.assertNotIn(alloc.doctor_id, used_docs, f"Double-booked doctor {alloc.doctor_id}")
        used_beds.add(alloc.bed_id)
        used_docs.add(alloc.doctor_id)
        if alloc.nurse_id is not None:
            tc.assertNotIn(alloc.nurse_id, used_nurses, f"Double-booked nurse {alloc.nurse_id}")
            used_nurses.add(alloc.nurse_id)


class TestBlock4Search(unittest.TestCase):
    def test_static_scenario_ucs_and_astar_optimal_match(self) -> None:
        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        reqs = _run_pipeline_to_requirements(mgr)

        ucs_out = ResourceAllocator.solve(mgr.state, reqs, ALGO_UCS)
        astar_out = ResourceAllocator.solve(mgr.state, reqs, ALGO_ASTAR)

        self.assertTrue(ucs_out.success)
        self.assertTrue(astar_out.success)
        self.assertEqual(ucs_out.total_cost, astar_out.total_cost)
        self.assertLessEqual(astar_out.explored_states, ucs_out.explored_states)

        _assert_no_double_booking(self, astar_out.allocations)

        # P1 gets ICU1 + D1 (Cardiology), P2 gets Emergency bed + D2, P3 deferred (only 2 doctors)
        p1 = astar_out.allocations["P1"]
        p2 = astar_out.allocations["P2"]
        p3 = astar_out.allocations["P3"]

        self.assertFalse(p1.deferred)
        self.assertEqual(p1.bed_id, "ICU1")
        self.assertEqual(p1.doctor_id, "D1")
        self.assertEqual(p1.nurse_id, "N1")

        self.assertFalse(p2.deferred)
        self.assertEqual(mgr.state.beds[p2.bed_id].bed_type, BED_EMERGENCY)
        self.assertEqual(p2.doctor_id, "D2")
        self.assertEqual(p2.nurse_id, "N2")

        self.assertTrue(p3.deferred)

    def test_dynamic_shock_a_prioritizes_both_critical_patients(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr.apply_dynamic_event(dyn["events"]["shock_a_resource_loss_and_arrival"])
        reqs = _run_pipeline_to_requirements(mgr)

        astar_out = ResourceAllocator.solve(mgr.state, reqs, ALGO_ASTAR)
        ucs_out = ResourceAllocator.solve(mgr.state, reqs, ALGO_UCS)

        self.assertTrue(astar_out.success)
        self.assertEqual(astar_out.total_cost, ucs_out.total_cost)
        _assert_no_double_booking(self, astar_out.allocations)

        # Both critical patients P1 and P4 must be served via fallback Emergency beds
        for pid in ("P1", "P4"):
            alloc = astar_out.allocations[pid]
            self.assertFalse(alloc.deferred, f"Critical patient {pid} must not be deferred")
            self.assertEqual(mgr.state.beds[alloc.bed_id].bed_type, BED_EMERGENCY)
            self.assertNotEqual(alloc.bed_id, "ICU1")

        # Non-critical patients deferred when both doctors are serving critical patients
        self.assertTrue(astar_out.allocations["P2"].deferred)
        self.assertTrue(astar_out.allocations["P3"].deferred)

    def test_dynamic_shock_b_reprioritizes_deteriorated_p2(self) -> None:
        with DYNAMIC_SCENARIO.open("r", encoding="utf-8") as f:
            dyn = json.load(f)

        mgr = EnvironmentManager.load_from_json(STATIC_SCENARIO)
        mgr.apply_dynamic_event(dyn["events"]["shock_b_patient_deterioration"])
        reqs = _run_pipeline_to_requirements(mgr)

        astar_out = ResourceAllocator.solve(mgr.state, reqs, ALGO_ASTAR)
        self.assertTrue(astar_out.success)
        _assert_no_double_booking(self, astar_out.allocations)

        # Both P1 and deteriorated P2 must be served (one in ICU1, one in Emergency)
        self.assertFalse(astar_out.allocations["P1"].deferred)
        self.assertFalse(astar_out.allocations["P2"].deferred)
        assigned_bed_types = {
            mgr.state.beds[astar_out.allocations["P1"].bed_id].bed_type,
            mgr.state.beds[astar_out.allocations["P2"].bed_id].bed_type,
        }
        self.assertEqual(assigned_bed_types, {BED_ICU, BED_EMERGENCY})
        self.assertTrue(astar_out.allocations["P3"].deferred)

    def test_heuristic_admissibility_and_astar_pruning(self) -> None:
        for size in (3, 5, 7):
            _, env, reqs = _build_benchmark_case(size)
            problem = ResourceAllocationProblem(env, reqs)
            ucs_out = ResourceAllocator.solve(env, reqs, ALGO_UCS)
            astar_out = ResourceAllocator.solve(env, reqs, ALGO_ASTAR)

            # Admissibility at root: h(s0) <= optimal cost h*(s0)
            h0 = problem.heuristic(problem.initial_state)
            self.assertLessEqual(h0, ucs_out.total_cost)

            # Optimality preserved & A* explores fewer states on non-trivial sizes
            self.assertEqual(ucs_out.total_cost, astar_out.total_cost)
            self.assertLessEqual(astar_out.explored_states, ucs_out.explored_states)
            if size >= 5:
                self.assertLess(astar_out.explored_states, ucs_out.explored_states)

    def test_benchmark_assets_exported(self) -> None:
        self.assertTrue((REPORT_ASSETS_DIR / "search_ucs_vs_astar.png").exists())
        self.assertTrue((REPORT_ASSETS_DIR / "search_benchmarks.json").exists())

    def test_invalid_algorithm_raises(self) -> None:
        _, env, reqs = _build_benchmark_case(3)
        with self.assertRaises(ValueError):
            ResourceAllocator.solve(env, reqs, "BFS")


if __name__ == "__main__":
    unittest.main()
