"""
Block 2: Reasoning Engine Facade.
Combines KnowledgeBase, Forward-Chaining Deduction, Formal Resolution, and
extracts structured PatientRequirement objects for Worker 2's Block 4 Search.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from block2_reasoning.deduction import forward_chain
from block2_reasoning.knowledge_base import KnowledgeBase, Rule, default_emergency_rules
from block2_reasoning.resolution import resolve_query
from shared.constants import (
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    PRED_CRITICAL_RISK,
    PRED_HIGH_RISK,
    PRED_LOW_RISK,
    PRED_MEDIUM_RISK,
    PRED_PATIENT,
    PRED_PATIENT_WAITING,
    PRED_REQ_EMERG_BED,
    PRED_REQ_EXAM_ROOM,
    PRED_REQ_ICU,
    PRED_REQ_NURSE,
    PRED_REQ_SPECIALIST,
    PRED_REQ_URGENT_EVAL,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
)
from shared.schemas import PatientRequirement, Predicate, ReasoningOutput


class ReasoningEngine:
    """
    Facade for Block 2 Logical Reasoning.
    Executes Deduction + Resolution and outputs `ReasoningOutput` (Integration Point 3).
    """

    def __init__(self, rules: Optional[List[Rule]] = None) -> None:
        self.rules: List[Rule] = (
            list(rules) if rules is not None else default_emergency_rules()
        )

    def _extract_target_patients(self, all_facts: Set[Predicate]) -> List[str]:
        """Return sorted IDs of waiting patients (fallback to all Patient facts if none waiting)."""
        waiting = sorted(
            str(f.args[0])
            for f in all_facts
            if f.name == PRED_PATIENT_WAITING and not f.negated and len(f.args) == 1
        )
        if waiting:
            return waiting
        return sorted(
            str(f.args[0])
            for f in all_facts
            if f.name == PRED_PATIENT and not f.negated and len(f.args) == 1
        )

    def _build_requirements(
        self, all_facts: Set[Predicate]
    ) -> Dict[str, PatientRequirement]:
        """Translate derived symbolic conclusions into structured PatientRequirements."""
        patient_ids = self._extract_target_patients(all_facts)
        requirements: Dict[str, PatientRequirement] = {}

        for pid in patient_ids:
            # 1. Determine highest derived risk level
            if Predicate(PRED_CRITICAL_RISK, (pid,)) in all_facts:
                risk_level = RISK_CRITICAL
            elif Predicate(PRED_HIGH_RISK, (pid,)) in all_facts:
                risk_level = RISK_HIGH
            elif Predicate(PRED_MEDIUM_RISK, (pid,)) in all_facts:
                risk_level = RISK_MEDIUM
            elif Predicate(PRED_LOW_RISK, (pid,)) in all_facts:
                risk_level = RISK_LOW
            else:
                risk_level = RISK_LOW

            # 2. Determine highest-priority required bed type
            if Predicate(PRED_REQ_ICU, (pid,)) in all_facts:
                required_bed_type = BED_ICU
            elif Predicate(PRED_REQ_EMERG_BED, (pid,)) in all_facts:
                required_bed_type = BED_EMERGENCY
            elif Predicate(PRED_REQ_EXAM_ROOM, (pid,)) in all_facts:
                required_bed_type = BED_EXAM
            else:
                fallback_map = {
                    RISK_CRITICAL: BED_ICU,
                    RISK_HIGH: BED_EMERGENCY,
                    RISK_MEDIUM: BED_EMERGENCY,
                    RISK_LOW: BED_EXAM,
                }
                required_bed_type = fallback_map[risk_level]

            # 3. Determine required medical specialty (if any)
            specialties = sorted(
                str(f.args[1])
                for f in all_facts
                if f.name == PRED_REQ_SPECIALIST
                and not f.negated
                and len(f.args) == 2
                and str(f.args[0]) == pid
            )
            required_specialty = specialties[0] if specialties else None

            # 4. Check urgent evaluation and nurse support flags
            requires_urgent_eval = (
                Predicate(PRED_REQ_URGENT_EVAL, (pid,)) in all_facts
            )
            requires_nurse = (
                Predicate(PRED_REQ_NURSE, (pid,)) in all_facts
            )

            requirements[pid] = PatientRequirement(
                patient_id=pid,
                risk_level=risk_level,
                required_bed_type=required_bed_type,
                required_specialty=required_specialty,
                requires_urgent_eval=requires_urgent_eval,
                requires_nurse=requires_nurse,
            )

        return requirements

    def run(
        self,
        base_facts: Set[Predicate],
        queries: Optional[List[Predicate]] = None,
    ) -> ReasoningOutput:
        """
        Integration Point 3 (KB -> Search):
        1. Run forward-chaining deduction from `base_facts` + rules.
        2. Run formal resolution refutation on `queries` against `base_facts` + rules
           (so proofs show full multi-step inference chains).
        3. Package derived patient requirements into `Dict[str, PatientRequirement]`.
        """
        base_kb = KnowledgeBase(facts=base_facts, rules=self.rules)

        # 1. Forward-chaining deduction
        all_facts, derived_facts, deduction_trace = forward_chain(base_kb)

        # 2. Determine resolution queries
        if queries is None:
            waiting_ids = self._extract_target_patients(all_facts)
            active_queries: List[Predicate] = []
            for pid in waiting_ids:
                active_queries.append(Predicate(PRED_REQ_ICU, (pid,)))
                active_queries.append(Predicate(PRED_REQ_URGENT_EVAL, (pid,)))
        else:
            active_queries = list(queries)

        # 3. Formal Resolution refutation on base_kb (full multi-step traces)
        resolution_traces: Dict[str, Tuple[bool, List[str]]] = {}
        for query in active_queries:
            proven, trace_lines = resolve_query(base_kb, query)
            resolution_traces[str(query)] = (proven, trace_lines)

        # 4. Extract structured PatientRequirements for Block 4 Search
        requirements = self._build_requirements(all_facts)

        return ReasoningOutput(
            all_facts=all_facts,
            derived_facts=derived_facts,
            deduction_trace=deduction_trace,
            resolution_traces=resolution_traces,
            requirements=requirements,
        )
