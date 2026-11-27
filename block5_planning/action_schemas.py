"""
Block 5: Planning & Decision Making — STRIPS Action Schemas.

Defines grounded STRIPS `PlanAction` factories with explicit preconditions,
add_effects, and delete_effects using the canonical predicates in `shared/constants.py`.
"""

from __future__ import annotations

from typing import List, Optional, Set

from shared.constants import (
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    PRED_AVAILABLE,
    PRED_BED_RESERVED,
    PRED_BED_TYPE,
    PRED_CRITICAL_RISK,
    PRED_DOC_ASSIGNED,
    PRED_EVAL_DONE,
    PRED_MONITORING,
    PRED_NURSE_ASSIGNED,
    PRED_PATIENT_UNDER_TREATMENT,
    PRED_PATIENT_WAITING,
    PRED_REEVAL_DONE,
    PRED_REQ_URGENT_EVAL,
    PRED_TRANSFERRED,
)
from shared.schemas import PlanAction, Predicate


def make_assign_doctor(patient_id: str, doctor_id: str) -> PlanAction:
    """AssignDoctor(p, d): binds an available doctor to a waiting patient."""
    return PlanAction(
        action_name="AssignDoctor",
        args=(patient_id, doctor_id),
        preconditions={
            Predicate(PRED_PATIENT_WAITING, (patient_id,)),
            Predicate(PRED_AVAILABLE, (doctor_id,)),
        },
        add_effects={
            Predicate(PRED_DOC_ASSIGNED, (patient_id, doctor_id)),
        },
        delete_effects={
            Predicate(PRED_AVAILABLE, (doctor_id,)),
        },
    )


def make_assign_nurse(patient_id: str, nurse_id: str) -> PlanAction:
    """AssignNurse(p, n): binds an available nurse to a waiting patient."""
    return PlanAction(
        action_name="AssignNurse",
        args=(patient_id, nurse_id),
        preconditions={
            Predicate(PRED_PATIENT_WAITING, (patient_id,)),
            Predicate(PRED_AVAILABLE, (nurse_id,)),
        },
        add_effects={
            Predicate(PRED_NURSE_ASSIGNED, (patient_id, nurse_id)),
        },
        delete_effects={
            Predicate(PRED_AVAILABLE, (nurse_id,)),
        },
    )


def make_reserve_icu_bed(patient_id: str, bed_id: str) -> PlanAction:
    """ReserveICUBed(p, b): reserves an available ICU bed for a CriticalRisk patient."""
    return PlanAction(
        action_name="ReserveICUBed",
        args=(patient_id, bed_id),
        preconditions={
            Predicate(PRED_CRITICAL_RISK, (patient_id,)),
            Predicate(PRED_BED_TYPE, (bed_id, BED_ICU)),
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
        add_effects={
            Predicate(PRED_BED_RESERVED, (patient_id, bed_id)),
        },
        delete_effects={
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
    )


def make_reserve_emergency_bed(patient_id: str, bed_id: str) -> PlanAction:
    """ReserveEmergencyBed(p, b): reserves an available Emergency bed for a waiting patient."""
    return PlanAction(
        action_name="ReserveEmergencyBed",
        args=(patient_id, bed_id),
        preconditions={
            Predicate(PRED_PATIENT_WAITING, (patient_id,)),
            Predicate(PRED_BED_TYPE, (bed_id, BED_EMERGENCY)),
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
        add_effects={
            Predicate(PRED_BED_RESERVED, (patient_id, bed_id)),
        },
        delete_effects={
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
    )


def make_reserve_exam_room(patient_id: str, bed_id: str) -> PlanAction:
    """ReserveExamRoom(p, b): reserves an available ExamRoom for a waiting patient."""
    return PlanAction(
        action_name="ReserveExamRoom",
        args=(patient_id, bed_id),
        preconditions={
            Predicate(PRED_PATIENT_WAITING, (patient_id,)),
            Predicate(PRED_BED_TYPE, (bed_id, BED_EXAM)),
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
        add_effects={
            Predicate(PRED_BED_RESERVED, (patient_id, bed_id)),
        },
        delete_effects={
            Predicate(PRED_AVAILABLE, (bed_id,)),
        },
    )


def make_perform_urgent_evaluation(patient_id: str, doctor_id: str) -> PlanAction:
    """PerformUrgentEvaluation(p, d): doctor conducts urgent triage evaluation before transfer."""
    return PlanAction(
        action_name="PerformUrgentEvaluation",
        args=(patient_id, doctor_id),
        preconditions={
            Predicate(PRED_REQ_URGENT_EVAL, (patient_id,)),
            Predicate(PRED_DOC_ASSIGNED, (patient_id, doctor_id)),
        },
        add_effects={
            Predicate(PRED_EVAL_DONE, (patient_id,)),
        },
        delete_effects=set(),
    )


def make_transfer_patient(
    patient_id: str,
    bed_id: str,
    doctor_id: Optional[str] = None,
    requires_urgent_eval: bool = False,
) -> PlanAction:
    """
    TransferPatient(p, b): moves patient to their reserved bed.
    Cannot run before BedReserved(p, b) and (if urgent) UrgentEvaluationDone(p).
    """
    pre: Set[Predicate] = {
        Predicate(PRED_PATIENT_WAITING, (patient_id,)),
        Predicate(PRED_BED_RESERVED, (patient_id, bed_id)),
    }
    if requires_urgent_eval:
        pre.add(Predicate(PRED_EVAL_DONE, (patient_id,)))
    elif doctor_id is not None:
        pre.add(Predicate(PRED_DOC_ASSIGNED, (patient_id, doctor_id)))

    return PlanAction(
        action_name="TransferPatient",
        args=(patient_id, bed_id),
        preconditions=pre,
        add_effects={
            Predicate(PRED_TRANSFERRED, (patient_id, bed_id)),
            Predicate(PRED_PATIENT_UNDER_TREATMENT, (patient_id,)),
        },
        delete_effects={
            Predicate(PRED_PATIENT_WAITING, (patient_id,)),
        },
    )


def make_start_monitoring(
    patient_id: str, bed_id: str, nurse_id: Optional[str] = None
) -> PlanAction:
    """
    StartMonitoring(p, b[, n]): initiates vital-sign monitoring after patient transfer.
    When a nurse is allocated, requires NurseAssigned(p, n) as a precondition.
    """
    pre: Set[Predicate] = {Predicate(PRED_TRANSFERRED, (patient_id, bed_id))}
    args = (patient_id, bed_id)
    if nurse_id is not None:
        pre.add(Predicate(PRED_NURSE_ASSIGNED, (patient_id, nurse_id)))
        args = (patient_id, bed_id, nurse_id)

    return PlanAction(
        action_name="StartMonitoring",
        args=args,
        preconditions=pre,
        add_effects={
            Predicate(PRED_MONITORING, (patient_id,)),
        },
        delete_effects=set(),
    )


def make_follow_up_evaluation(patient_id: str, doctor_id: str) -> PlanAction:
    """PerformFollowUpEvaluation(p, d): post-monitoring reassessment for urgent/critical patients."""
    return PlanAction(
        action_name="PerformFollowUpEvaluation",
        args=(patient_id, doctor_id),
        preconditions={
            Predicate(PRED_MONITORING, (patient_id,)),
            Predicate(PRED_DOC_ASSIGNED, (patient_id, doctor_id)),
        },
        add_effects={
            Predicate(PRED_REEVAL_DONE, (patient_id,)),
        },
        delete_effects=set(),
    )


def build_patient_actions(
    patient_id: str,
    doctor_id: str,
    bed_id: str,
    bed_type: str,
    requires_urgent_eval: bool,
    nurse_id: Optional[str] = None,
) -> List[PlanAction]:
    """Instantiate the grounded STRIPS action set needed to admit and stabilize one patient."""
    if bed_type == BED_ICU:
        reserve_action = make_reserve_icu_bed(patient_id, bed_id)
    elif bed_type == BED_EMERGENCY:
        reserve_action = make_reserve_emergency_bed(patient_id, bed_id)
    else:
        reserve_action = make_reserve_exam_room(patient_id, bed_id)

    actions: List[PlanAction] = [
        make_assign_doctor(patient_id, doctor_id),
        reserve_action,
        make_transfer_patient(
            patient_id=patient_id,
            bed_id=bed_id,
            doctor_id=doctor_id,
            requires_urgent_eval=requires_urgent_eval,
        ),
        make_start_monitoring(patient_id, bed_id, nurse_id=nurse_id),
    ]
    if nurse_id is not None:
        actions.insert(1, make_assign_nurse(patient_id, nurse_id))
    if requires_urgent_eval:
        actions.append(make_perform_urgent_evaluation(patient_id, doctor_id))
        actions.append(make_follow_up_evaluation(patient_id, doctor_id))
    return actions
