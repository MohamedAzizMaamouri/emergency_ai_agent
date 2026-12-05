"""
Block 4: Search & Intelligent Resource Allocation — State-Space Problem Formulation.

Defines:
  - Immutable, hashable `AllocationState`
  - Explicit `AllocationAction` (Assign or Defer)
  - Transition model (guaranteeing zero double-booking of beds or doctors)
  - Goal test
  - Clinically meaningful cost function g(n)
  - Provably admissible capacity-aware heuristic h(n) for A*
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from shared.constants import (
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    RISK_TO_INT,
)
from shared.schemas import EnvironmentState, PatientRequirement, ResourceAllocation

BASE_ASSIGNMENT_COST = 1.0

# Bed suitability penalties: (risk_level, assigned_bed_type) -> penalty
# Rewards exact clinical match (0.0), penalizes under-allocation for severe patients
# and scarce ICU waste for mild patients.
BED_PENALTY_TABLE: Dict[Tuple[str, str], float] = {
    (RISK_CRITICAL, BED_ICU): 0.0,
    (RISK_CRITICAL, BED_EMERGENCY): 50.0,
    (RISK_CRITICAL, BED_EXAM): 85.0,
    (RISK_HIGH, BED_EMERGENCY): 0.0,
    (RISK_HIGH, BED_ICU): 25.0,
    (RISK_HIGH, BED_EXAM): 45.0,
    (RISK_MEDIUM, BED_EMERGENCY): 0.0,
    (RISK_MEDIUM, BED_EXAM): 18.0,
    (RISK_MEDIUM, BED_ICU): 80.0,
    (RISK_LOW, BED_EXAM): 0.0,
    (RISK_LOW, BED_EMERGENCY): 25.0,
    (RISK_LOW, BED_ICU): 80.0,
}

# Specialty mismatch penalty when a patient requires a specialist (e.g. Cardiology)
SPECIALTY_MISMATCH_PENALTY = 15.0

# Nurse shortage penalty when a patient requires nursing care but no nurse is available
NURSE_MISSING_PENALTY = 20.0

# Deferral penalties when physical resources are exhausted (strictly ordered by severity)
DEFER_PENALTY_BY_RISK: Dict[str, float] = {
    RISK_CRITICAL: 150.0,
    RISK_HIGH: 90.0,
    RISK_MEDIUM: 45.0,
    RISK_LOW: 20.0,
}


@dataclass(frozen=True)
class AllocationAction:
    """Single resource-allocation decision for one patient."""

    patient_id: str
    bed_id: Optional[str] = None
    doctor_id: Optional[str] = None
    nurse_id: Optional[str] = None
    deferred: bool = False

    def __str__(self) -> str:
        if self.deferred:
            return f"DeferPatient({self.patient_id})"
        nurse_part = f", nurse={self.nurse_id}" if self.nurse_id else ""
        return f"Assign({self.patient_id}, bed={self.bed_id}, doctor={self.doctor_id}{nurse_part})"


@dataclass(frozen=True)
class AllocationState:
    """
    Immutable, hashable state for Block 4 state-space search.

    - `assignments`: tuple of (patient_id, bed_id, doctor_id, nurse_id, deferred)
    - `unassigned_patients`: remaining patient IDs ordered by descending clinical priority
    - `available_beds`: sorted tuple of (bed_id, bed_type) currently free
    - `available_doctors`: sorted tuple of (doctor_id, specialty) currently free
    - `available_nurses`: sorted tuple of nurse_id currently free
    """

    assignments: Tuple[Tuple[str, Optional[str], Optional[str], Optional[str], bool], ...]
    unassigned_patients: Tuple[str, ...]
    available_beds: Tuple[Tuple[str, str], ...]
    available_doctors: Tuple[Tuple[str, str], ...]
    available_nurses: Tuple[str, ...] = ()

    def to_allocations_dict(self) -> Dict[str, ResourceAllocation]:
        return {
            pid: ResourceAllocation(
                patient_id=pid,
                doctor_id=doc_id,
                bed_id=bed_id,
                deferred=deferred,
                nurse_id=nurse_id,
            )
            for pid, bed_id, doc_id, nurse_id, deferred in self.assignments
        }


def bed_mismatch_penalty(req: PatientRequirement, bed_type: str) -> float:
    """Cost penalty for assigning `bed_type` to a patient with `req`."""
    if bed_type == req.required_bed_type:
        return 0.0
    return BED_PENALTY_TABLE.get((req.risk_level, bed_type), 30.0)


def specialty_mismatch_penalty(req: PatientRequirement, doctor_specialty: str) -> float:
    """Cost penalty for assigning a doctor with `doctor_specialty` to `req`."""
    if req.required_specialty is None:
        return 0.0
    return 0.0 if doctor_specialty == req.required_specialty else SPECIALTY_MISMATCH_PENALTY


def defer_penalty(req: PatientRequirement) -> float:
    """Cost penalty for deferring a patient when hospital resources are saturated."""
    return DEFER_PENALTY_BY_RISK.get(req.risk_level, 20.0)


class ResourceAllocationProblem:
    """Formal state-space search problem for ER resource allocation."""

    def __init__(
        self,
        env: EnvironmentState,
        requirements: Dict[str, PatientRequirement],
    ) -> None:
        self.env = env
        self.requirements = dict(requirements)

        # Order patients by descending clinical priority (Critical -> High -> Medium -> Low),
        # tie-breaking deterministically by patient_id.
        ordered_patients = tuple(
            sorted(
                self.requirements.keys(),
                key=lambda pid: (
                    -RISK_TO_INT.get(self.requirements[pid].risk_level, 0),
                    pid,
                ),
            )
        )
        avail_beds = tuple(
            sorted(
                (b.bed_id, b.bed_type)
                for b in env.beds.values()
                if b.available
            )
        )
        avail_doctors = tuple(
            sorted(
                (d.doctor_id, d.specialty)
                for d in env.doctors.values()
                if d.available
            )
        )
        avail_nurses = tuple(
            sorted(n.nurse_id for n in env.nurses.values() if n.available)
        )
        self.initial_state = AllocationState(
            assignments=(),
            unassigned_patients=ordered_patients,
            available_beds=avail_beds,
            available_doctors=avail_doctors,
            available_nurses=avail_nurses,
        )

    def is_goal(self, state: AllocationState) -> bool:
        """Goal is reached when every waiting patient has an assignment or deferral decision."""
        return len(state.unassigned_patients) == 0

    def get_actions(self, state: AllocationState) -> List[AllocationAction]:
        """
        Generate valid, conflict-free actions for the next unassigned patient.
        Uses exact symmetry breaking: when multiple free beds share the same `bed_type`
        (or multiple free doctors share the same `specialty`), only the first canonical ID
        of each type is branched on, preserving 100% optimality while reducing redundant states.
        """
        if not state.unassigned_patients:
            return []

        pid = state.unassigned_patients[0]
        req = self.requirements[pid]
        actions: List[AllocationAction] = []

        # Canonical representative per available bed_type and doctor specialty
        rep_beds: Dict[str, str] = {}
        for bed_id, bed_type in state.available_beds:
            if bed_type not in rep_beds:
                rep_beds[bed_type] = bed_id

        rep_docs: Dict[str, str] = {}
        for doc_id, spec in state.available_doctors:
            if spec not in rep_docs:
                rep_docs[spec] = doc_id

        # Canonical nurse choice: assign first free nurse when required & available
        chosen_nurse: Optional[str] = (
            state.available_nurses[0]
            if (req.requires_nurse and state.available_nurses)
            else None
        )

        for bed_id in rep_beds.values():
            for doc_id in rep_docs.values():
                actions.append(
                    AllocationAction(
                        patient_id=pid,
                        bed_id=bed_id,
                        doctor_id=doc_id,
                        nurse_id=chosen_nurse,
                        deferred=False,
                    )
                )

        # Always include DeferPatient fallback so saturated hospitals still yield a valid plan
        actions.append(AllocationAction(patient_id=pid, deferred=True))
        return actions

    def step_cost(self, state: AllocationState, action: AllocationAction) -> float:
        """Compute incremental g(n) cost for executing `action` from `state`."""
        req = self.requirements[action.patient_id]
        if action.deferred:
            return BASE_ASSIGNMENT_COST + defer_penalty(req)

        bed_type = dict(state.available_beds)[action.bed_id]  # type: ignore[index]
        doc_spec = dict(state.available_doctors)[action.doctor_id]  # type: ignore[index]
        nurse_pen = (
            NURSE_MISSING_PENALTY
            if (req.requires_nurse and action.nurse_id is None)
            else 0.0
        )
        return (
            BASE_ASSIGNMENT_COST
            + bed_mismatch_penalty(req, bed_type)
            + specialty_mismatch_penalty(req, doc_spec)
            + nurse_pen
        )

    def transition(
        self, state: AllocationState, action: AllocationAction
    ) -> AllocationState:
        """Apply `action` to `state`, removing allocated resources to prevent double-booking."""
        remaining_patients = state.unassigned_patients[1:]
        new_assignments = state.assignments + (
            (
                action.patient_id,
                action.bed_id,
                action.doctor_id,
                action.nurse_id,
                action.deferred,
            ),
        )

        if action.deferred:
            return AllocationState(
                assignments=new_assignments,
                unassigned_patients=remaining_patients,
                available_beds=state.available_beds,
                available_doctors=state.available_doctors,
                available_nurses=state.available_nurses,
            )

        new_beds = tuple(b for b in state.available_beds if b[0] != action.bed_id)
        new_docs = tuple(d for d in state.available_doctors if d[0] != action.doctor_id)
        new_nurses = (
            tuple(n for n in state.available_nurses if n != action.nurse_id)
            if action.nurse_id is not None
            else state.available_nurses
        )
        return AllocationState(
            assignments=new_assignments,
            unassigned_patients=remaining_patients,
            available_beds=new_beds,
            available_doctors=new_docs,
            available_nurses=new_nurses,
        )

    def heuristic(self, state: AllocationState) -> float:
        """
        Provably admissible & capacity-aware heuristic h(n) for A*:

        1. Every remaining patient p must pay at least:
             lb(p) = min(BASE + min_bed_pen(p) + min_doc_pen(p), BASE + defer_pen(p))
           computed against the currently available bed/doctor pools.
        2. If the number of remaining patients M exceeds remaining simultaneous slots
           K = min(|available_beds|, |available_doctors|), at least (M - K) patients
           MUST be deferred. Adding the (M - K) smallest incremental deferral costs
           max(0, defer_cost(p) - min_assign_cost(p)) remains a strict lower bound
           on the true remaining cost h*(n).
        """
        unassigned = state.unassigned_patients
        if not unassigned:
            return 0.0

        bed_types = {bt for _, bt in state.available_beds}
        doc_specs = {sp for _, sp in state.available_doctors}
        can_assign = bool(bed_types) and bool(doc_specs)

        total_lb = 0.0
        extra_defer_deltas: List[float] = []

        for pid in unassigned:
            req = self.requirements[pid]
            d_cost = BASE_ASSIGNMENT_COST + defer_penalty(req)

            if can_assign:
                min_b = min(bed_mismatch_penalty(req, bt) for bt in bed_types)
                min_d = min(specialty_mismatch_penalty(req, sp) for sp in doc_specs)
                min_n = (
                    NURSE_MISSING_PENALTY
                    if (req.requires_nurse and not state.available_nurses)
                    else 0.0
                )
                a_cost = BASE_ASSIGNMENT_COST + min_b + min_d + min_n
            else:
                a_cost = float("inf")

            best_lb = min(a_cost, d_cost)
            total_lb += best_lb
            extra_defer_deltas.append(max(0.0, d_cost - best_lb))

        # Mandatory deferrals when remaining patients exceed remaining resource capacity
        remaining_slots = min(len(state.available_beds), len(state.available_doctors))
        mandatory_defers = max(0, len(unassigned) - remaining_slots)
        if mandatory_defers > 0:
            extra_defer_deltas.sort()
            total_lb += sum(extra_defer_deltas[:mandatory_defers])

        return total_lb
