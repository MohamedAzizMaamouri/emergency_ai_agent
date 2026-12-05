"""
Block 5: Planning & Decision Making — Forward State-Space STRIPS Planner.

Transforms the optimal resource allocation from Block 4 (`SearchOutput`) and the
symbolic facts from Blocks 1–2 into a strictly ordered, validated action plan
(`PlanOutput`), respecting all STRIPS preconditions and effects.
"""

from __future__ import annotations

import heapq
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from block5_planning.action_schemas import build_patient_actions
from block5_planning.validator import validate_plan
from shared.constants import (
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    PRED_BED_RESERVED,
    PRED_BED_TYPE,
    PRED_DOC_ASSIGNED,
    PRED_EVAL_DONE,
    PRED_MONITORING,
    PRED_NURSE_ASSIGNED,
    PRED_REEVAL_DONE,
    PRED_TRANSFERRED,
    RISK_TO_INT,
)
from shared.schemas import (
    PatientRequirement,
    PlanAction,
    PlanOutput,
    Predicate,
    SearchOutput,
)


def _infer_bed_type(bed_id: str, facts: Set[Predicate]) -> str:
    """Look up BedType(bed_id, bed_type) from symbolic facts."""
    for pred in facts:
        if (
            pred.name == PRED_BED_TYPE
            and not pred.negated
            and len(pred.args) == 2
            and str(pred.args[0]) == bed_id
        ):
            return str(pred.args[1])
    if bed_id.upper().startswith("ICU"):
        return BED_ICU
    if bed_id.upper().startswith("EB"):
        return BED_EMERGENCY
    return BED_EXAM


class ActionPlanner:
    """Forward state-space STRIPS planner for emergency response workflows."""

    @staticmethod
    def _build_goal_and_actions(
        initial_facts: Set[Predicate],
        search_out: SearchOutput,
        reqs: Dict[str, PatientRequirement],
    ) -> Tuple[Set[Predicate], List[Tuple[int, PlanAction]]]:
        """
        Build the target goal predicate set and grounded candidate actions
        from `search_out.allocations`.
        Returns (goal_predicates, [(priority_rank, PlanAction), ...]).
        """
        goal_predicates: Set[Predicate] = set()
        prioritized_actions: List[Tuple[int, PlanAction]] = []

        # Order allocated patients by descending risk severity (Critical first)
        allocated_pids = sorted(
            (
                pid
                for pid, alloc in search_out.allocations.items()
                if not alloc.deferred and alloc.doctor_id and alloc.bed_id
            ),
            key=lambda pid: (
                -RISK_TO_INT.get(reqs[pid].risk_level, 0) if pid in reqs else 0,
                pid,
            ),
        )

        for rank, pid in enumerate(allocated_pids):
            alloc = search_out.allocations[pid]
            assert alloc.doctor_id is not None and alloc.bed_id is not None
            doc_id = alloc.doctor_id
            bed_id = alloc.bed_id
            nurse_id = alloc.nurse_id
            bed_type = _infer_bed_type(bed_id, initial_facts)
            urgent = bool(reqs[pid].requires_urgent_eval) if pid in reqs else False

            goal_predicates.update(
                {
                    Predicate(PRED_DOC_ASSIGNED, (pid, doc_id)),
                    Predicate(PRED_BED_RESERVED, (pid, bed_id)),
                    Predicate(PRED_TRANSFERRED, (pid, bed_id)),
                    Predicate(PRED_MONITORING, (pid,)),
                }
            )
            if nurse_id is not None:
                goal_predicates.add(Predicate(PRED_NURSE_ASSIGNED, (pid, nurse_id)))
            if urgent:
                goal_predicates.add(Predicate(PRED_EVAL_DONE, (pid,)))
                goal_predicates.add(Predicate(PRED_REEVAL_DONE, (pid,)))

            for action in build_patient_actions(
                patient_id=pid,
                doctor_id=doc_id,
                bed_id=bed_id,
                bed_type=bed_type,
                requires_urgent_eval=urgent,
                nurse_id=nurse_id,
            ):
                prioritized_actions.append((rank, action))

        return goal_predicates, prioritized_actions

    @staticmethod
    def _forward_search(
        initial_facts: Set[Predicate],
        goal_predicates: Set[Predicate],
        prioritized_actions: List[Tuple[int, PlanAction]],
    ) -> Optional[List[PlanAction]]:
        """
        Forward state-space search over grounded STRIPS actions.
        Uses a best-first priority queue guided by (unsatisfied_goals, patient_priority_bias, plan_length),
        strictly applying only actions whose preconditions hold in the current symbolic state.
        """
        if goal_predicates.issubset(initial_facts):
            return []

        start_state: FrozenSet[Predicate] = frozenset(initial_facts)
        start_h = len(goal_predicates - start_state)

        counter = 0
        # Heap item: (h_unsatisfied, cumulative_priority_weight, depth, tie_id, state, plan)
        frontier: List[
            Tuple[int, int, int, int, FrozenSet[Predicate], Tuple[PlanAction, ...]]
        ] = [(start_h, 0, 0, counter, start_state, ())]
        visited: Set[FrozenSet[Predicate]] = {start_state}

        while frontier:
            _, prio_weight, depth, _, current_state, plan = heapq.heappop(frontier)

            if goal_predicates.issubset(current_state):
                return list(plan)

            for rank, action in prioritized_actions:
                # Strict STRIPS applicability check
                if not action.preconditions.issubset(current_state):
                    continue

                # Skip no-op actions whose add_effects are already present
                if action.add_effects.issubset(current_state) and not (
                    action.delete_effects & current_state
                ):
                    continue

                next_state = frozenset(
                    (current_state - action.delete_effects) | action.add_effects
                )
                if next_state in visited:
                    continue

                visited.add(next_state)
                h_next = len(goal_predicates - next_state)
                # Prefer finishing higher-priority (lower rank) patients earlier
                step_prio = prio_weight + rank * (len(prioritized_actions) - depth)
                counter += 1
                heapq.heappush(
                    frontier,
                    (h_next, step_prio, depth + 1, counter, next_state, plan + (action,)),
                )

        return None

    @classmethod
    def generate_plan(
        cls,
        initial_facts: Set[Predicate],
        search_out: SearchOutput,
        reqs: Dict[str, PatientRequirement],
    ) -> PlanOutput:
        """
        Integration Point 4 (Search -> Plan):
        Generate and validate an ordered STRIPS action sequence achieving the
        resource allocation selected by Block 4 Search.
        """
        if not search_out.success:
            return PlanOutput(
                actions=[],
                is_valid=False,
                validation_trace=[
                    "[INVALID] Cannot generate plan: Block 4 Search did not find a feasible allocation."
                ],
            )

        goal_predicates, prioritized_actions = cls._build_goal_and_actions(
            initial_facts=initial_facts,
            search_out=search_out,
            reqs=reqs,
        )

        if not goal_predicates:
            return PlanOutput(
                actions=[],
                is_valid=True,
                validation_trace=[
                    "[VALID] No active patient allocations to execute (all patients deferred or none waiting)."
                ],
            )

        actions = cls._forward_search(
            initial_facts=initial_facts,
            goal_predicates=goal_predicates,
            prioritized_actions=prioritized_actions,
        )

        if actions is None:
            return PlanOutput(
                actions=[],
                is_valid=False,
                validation_trace=[
                    "[INVALID] Forward STRIPS planner could not satisfy all goal predicates from initial facts."
                ],
            )

        is_valid, validation_trace = validate_plan(
            initial_facts=initial_facts,
            actions=actions,
            goal_predicates=goal_predicates,
        )
        return PlanOutput(
            actions=actions,
            is_valid=is_valid,
            validation_trace=validation_trace,
        )
