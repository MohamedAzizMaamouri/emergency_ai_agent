"""
Block 6: Complete Integration, Dynamic Environment, and Intelligent Agent.

Connects all 5 upstream blocks into one unified, adaptive perceive-predict-reason-
search-plan loop with explicit obsolete-plan detection and dynamic replanning:
  Block 1 (Environment & Predicates)
    -> Block 3 (Classical ML + Temporal DL)
    -> Block 2 (KB Deduction + Resolution)
    -> Block 4 (UCS / A* Resource Allocation)
    -> Block 5 (STRIPS Forward Planner + Validator)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from block1_environment import EnvironmentManager
from block2_reasoning import ReasoningEngine
from block3_ml_dl import DLRiskPredictor, MLRiskPredictor
from block4_search import ResourceAllocator
from block5_planning import ActionPlanner, validate_plan
from shared.constants import ALGO_ASTAR, ALGO_UCS
from shared.schemas import (
    AgentCycleResult,
    PatientData,
    Predicate,
    VitalSnapshot,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STATIC_SCENARIO = ROOT_DIR / "data" / "scenarios" / "scenario_static.json"
DEFAULT_DYNAMIC_SCENARIO = ROOT_DIR / "data" / "scenarios" / "scenario_dynamic.json"


class IntelligentAgent:
    """
    Master Emergency Management AI Agent orchestrating Blocks 1 through 5
    and continuously adapting when the hospital environment changes.
    """

    def __init__(
        self,
        env_manager: Optional[EnvironmentManager] = None,
        ml_predictor: Optional[MLRiskPredictor] = None,
        dl_predictor: Optional[DLRiskPredictor] = None,
        reasoning_engine: Optional[ReasoningEngine] = None,
    ) -> None:
        self.env_manager: EnvironmentManager = (
            env_manager
            if env_manager is not None
            else EnvironmentManager.load_from_json(DEFAULT_STATIC_SCENARIO)
        )
        self.ml_predictor: MLRiskPredictor = (
            ml_predictor if ml_predictor is not None else MLRiskPredictor()
        )
        self.dl_predictor: DLRiskPredictor = (
            dl_predictor if dl_predictor is not None else DLRiskPredictor()
        )
        self.reasoning_engine: ReasoningEngine = (
            reasoning_engine if reasoning_engine is not None else ReasoningEngine()
        )
        self.history: List[AgentCycleResult] = []
        self.replanning_reports: List[Dict[str, Any]] = []

    @classmethod
    def from_scenario(
        cls, scenario_path: Union[str, Path] = DEFAULT_STATIC_SCENARIO
    ) -> IntelligentAgent:
        """Instantiate an IntelligentAgent loaded with a JSON scenario."""
        mgr = EnvironmentManager.load_from_json(scenario_path)
        return cls(env_manager=mgr)

    @property
    def latest_result(self) -> Optional[AgentCycleResult]:
        return self.history[-1] if self.history else None

    @property
    def latest_replanning_report(self) -> Optional[Dict[str, Any]]:
        return self.replanning_reports[-1] if self.replanning_reports else None

    def reset_to_scenario(
        self,
        scenario_path: Union[str, Path] = DEFAULT_STATIC_SCENARIO,
        run_initial_cycle: bool = True,
    ) -> Optional[AgentCycleResult]:
        """Reset environment, clear history, and optionally execute Cycle 1."""
        self.env_manager.load_scenario(scenario_path)
        self.history.clear()
        self.replanning_reports.clear()
        if run_initial_cycle:
            return self.run_cycle(
                event_description="Initial Static Scenario Loaded (P1, P2, P3)"
            )
        return None

    def run_cycle(
        self,
        event_description: str = "Emergency Triage Cycle",
        include_ucs_benchmark: bool = True,
        queries: Optional[List[Predicate]] = None,
    ) -> AgentCycleResult:
        """
        Execute one full cooperative decision cycle across Blocks 1 -> 3 -> 2 -> 4 -> 5.
        """
        # [1] Block 1: Convert live EnvironmentState into base symbolic facts
        base_facts: Set[Predicate] = self.env_manager.to_predicates()

        # [2] Block 3: Run Classical ML (static) and Deep Learning (temporal) on waiting patients
        ml_predictions: Dict[str, Tuple[Predicate, Dict[str, Any]]] = {}
        dl_predictions: Dict[str, Tuple[Predicate, Dict[str, Any]]] = {}
        kb_facts: Set[Predicate] = set(base_facts)

        for patient in self.env_manager.get_waiting_patients():
            ml_pred, ml_details = self.ml_predictor.predict(patient)
            dl_pred, dl_details = self.dl_predictor.predict(patient)
            ml_predictions[patient.patient_id] = (ml_pred, ml_details)
            dl_predictions[patient.patient_id] = (dl_pred, dl_details)
            kb_facts.add(ml_pred)
            kb_facts.add(dl_pred)

        # [3] Block 2: Forward-chaining deduction + formal resolution + PatientRequirements
        reasoning_out = self.reasoning_engine.run(kb_facts, queries=queries)

        # [4] Block 4: State-space search for optimal resource allocation (A* + optional UCS)
        search_astar = ResourceAllocator.solve(
            env=self.env_manager.state,
            reqs=reasoning_out.requirements,
            algo=ALGO_ASTAR,
        )
        search_ucs = (
            ResourceAllocator.solve(
                env=self.env_manager.state,
                reqs=reasoning_out.requirements,
                algo=ALGO_UCS,
            )
            if include_ucs_benchmark
            else None
        )

        # [5] Block 5: Forward STRIPS planning + independent precondition validation
        plan_out = ActionPlanner.generate_plan(
            initial_facts=reasoning_out.all_facts,
            search_out=search_astar,
            reqs=reasoning_out.requirements,
        )

        cycle_id = len(self.history) + 1
        result = AgentCycleResult(
            cycle_id=cycle_id,
            event_description=event_description,
            base_facts=base_facts,
            ml_predictions=ml_predictions,
            dl_predictions=dl_predictions,
            reasoning=reasoning_out,
            search_astar=search_astar,
            search_ucs=search_ucs,
            plan=plan_out,
        )
        self.history.append(result)
        return result

    def _build_replanning_report(
        self,
        prev_result: Optional[AgentCycleResult],
        new_result: AgentCycleResult,
        trigger_description: str,
    ) -> Dict[str, Any]:
        """
        Compare the previous cycle's plan against the newly updated symbolic state
        to prove why the previous plan became obsolete and summarize what changed.
        """
        if prev_result is None:
            return {
                "cycle_from": None,
                "cycle_to": new_result.cycle_id,
                "trigger": trigger_description,
                "previous_plan_obsolete": False,
                "previous_plan_still_executable": True,
                "invalidation_reasons": [],
                "old_plan_validation_trace": [],
                "previous_actions": [],
                "new_actions": [str(a) for a in new_result.plan.actions],
                "allocation_changes": [],
            }

        # Check 1: Is the previous plan still legally executable in the new symbolic state?
        still_executable, old_val_trace = validate_plan(
            initial_facts=new_result.reasoning.all_facts,
            actions=prev_result.plan.actions,
        )

        reasons: List[str] = []
        if not still_executable:
            invalid_lines = [line for line in old_val_trace if "[INVALID]" in line]
            reasons.append(
                f"Previous plan fails precondition validation under new state: "
                f"{invalid_lines[-1] if invalid_lines else 'precondition violated'}"
            )

        # Check 2: Did patient set or derived clinical requirements change?
        old_reqs = prev_result.reasoning.requirements
        new_reqs = new_result.reasoning.requirements
        for pid, req in new_reqs.items():
            if pid not in old_reqs:
                reasons.append(
                    f"New patient {pid} arrived with derived risk={req.risk_level} "
                    f"(requires {req.required_bed_type})."
                )
            elif (
                old_reqs[pid].risk_level != req.risk_level
                or old_reqs[pid].required_bed_type != req.required_bed_type
                or old_reqs[pid].requires_urgent_eval != req.requires_urgent_eval
            ):
                reasons.append(
                    f"Patient {pid} escalated/changed: "
                    f"{old_reqs[pid].risk_level} ({old_reqs[pid].required_bed_type}) -> "
                    f"{req.risk_level} ({req.required_bed_type})."
                )

        # Check 3: Allocation diff
        allocation_changes: List[str] = []
        all_pids = sorted(
            set(prev_result.search_astar.allocations.keys())
            | set(new_result.search_astar.allocations.keys())
        )
        for pid in all_pids:
            old_a = prev_result.search_astar.allocations.get(pid)
            new_a = new_result.search_astar.allocations.get(pid)
            old_str = (
                "None"
                if old_a is None
                else ("DEFERRED" if old_a.deferred else f"({old_a.bed_id}, {old_a.doctor_id})")
            )
            new_str = (
                "None"
                if new_a is None
                else ("DEFERRED" if new_a.deferred else f"({new_a.bed_id}, {new_a.doctor_id})")
            )
            if old_str != new_str:
                allocation_changes.append(f"{pid}: {old_str} -> {new_str}")

        old_action_strs = [str(a) for a in prev_result.plan.actions]
        new_action_strs = [str(a) for a in new_result.plan.actions]
        obsolete = (not still_executable) or bool(reasons) or (old_action_strs != new_action_strs)

        report = {
            "cycle_from": prev_result.cycle_id,
            "cycle_to": new_result.cycle_id,
            "trigger": trigger_description,
            "previous_plan_obsolete": obsolete,
            "previous_plan_still_executable": still_executable,
            "invalidation_reasons": reasons,
            "old_plan_validation_trace": old_val_trace,
            "previous_actions": old_action_strs,
            "new_actions": new_action_strs,
            "allocation_changes": allocation_changes,
        }
        self.replanning_reports.append(report)
        return report

    # ------------------------------------------------------------------
    # Dynamic Environment Triggers + Automatic Replanning
    # ------------------------------------------------------------------
    def apply_dynamic_event_and_replan(
        self,
        event_data: Dict[str, Any],
        include_ucs_benchmark: bool = True,
    ) -> Tuple[AgentCycleResult, Dict[str, Any]]:
        """Apply a structured shock dict, invalidate obsolete plan, and re-run full cycle."""
        prev = self.latest_result
        desc = self.env_manager.apply_dynamic_event(event_data)
        title = str(event_data.get("title", desc))
        new_result = self.run_cycle(
            event_description=title,
            include_ucs_benchmark=include_ucs_benchmark,
        )
        report = self._build_replanning_report(prev, new_result, title)
        return new_result, report

    def inject_named_shock(
        self,
        event_key: str,
        dynamic_scenario_path: Union[str, Path] = DEFAULT_DYNAMIC_SCENARIO,
        include_ucs_benchmark: bool = True,
    ) -> Tuple[AgentCycleResult, Dict[str, Any]]:
        """Load a named shock event from scenario_dynamic.json and replan."""
        with Path(dynamic_scenario_path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        events = data.get("events", {})
        if event_key not in events:
            raise KeyError(
                f"Unknown shock event '{event_key}'. Available: {sorted(events.keys())}"
            )
        return self.apply_dynamic_event_and_replan(
            events[event_key], include_ucs_benchmark=include_ucs_benchmark
        )

    def add_patient_and_replan(
        self,
        patient: PatientData,
        include_ucs_benchmark: bool = True,
    ) -> Tuple[AgentCycleResult, Dict[str, Any]]:
        """Register a new patient in Block 1 and trigger full replanning."""
        prev = self.latest_result
        self.env_manager.add_patient(patient)
        desc = f"New Patient Arrived: {patient.patient_id} (Age {patient.age})"
        new_result = self.run_cycle(
            event_description=desc,
            include_ucs_benchmark=include_ucs_benchmark,
        )
        report = self._build_replanning_report(prev, new_result, desc)
        return new_result, report

    def toggle_resource_and_replan(
        self,
        resource_type: str,
        resource_id: str,
        available: bool,
        include_ucs_benchmark: bool = True,
    ) -> Tuple[AgentCycleResult, Dict[str, Any]]:
        """Toggle availability of a hospital resource and trigger full replanning."""
        prev = self.latest_result
        self.env_manager.set_resource_availability(resource_type, resource_id, available)
        status_str = "Available" if available else "Unavailable"
        desc = f"Resource Status Change: {resource_type} {resource_id} -> {status_str}"
        new_result = self.run_cycle(
            event_description=desc,
            include_ucs_benchmark=include_ucs_benchmark,
        )
        report = self._build_replanning_report(prev, new_result, desc)
        return new_result, report

    def update_vitals_and_replan(
        self,
        patient_id: str,
        new_snapshot: VitalSnapshot,
        new_symptoms: Optional[List[str]] = None,
        include_ucs_benchmark: bool = True,
    ) -> Tuple[AgentCycleResult, Dict[str, Any]]:
        """Append a new vital snapshot (and optional symptoms) for a patient and replan."""
        prev = self.latest_result
        for sym in new_symptoms or []:
            self.env_manager.add_patient_symptom(patient_id, sym)
        self.env_manager.update_patient_vitals(patient_id, new_snapshot)
        desc = (
            f"Vitals Updated for {patient_id} "
            f"(HR={new_snapshot.heart_rate:.0f}, BP={new_snapshot.systolic_bp:.0f}, "
            f"SpO2={new_snapshot.spo2:.0f}%)"
        )
        new_result = self.run_cycle(
            event_description=desc,
            include_ucs_benchmark=include_ucs_benchmark,
        )
        report = self._build_replanning_report(prev, new_result, desc)
        return new_result, report
