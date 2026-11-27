"""Block 1: Convert an EnvironmentState into canonical symbolic Predicate facts."""

from typing import List, Set

from shared.constants import (
    LOW_BP_THRESHOLD,
    LOW_SPO2_THRESHOLD,
    PRED_AGE,
    PRED_AVAILABLE,
    PRED_BED,
    PRED_BED_RESERVED,
    PRED_BED_TYPE,
    PRED_DOC_ASSIGNED,
    PRED_DOCTOR,
    PRED_EQUIP_TYPE,
    PRED_EQUIPMENT,
    PRED_HAS_SYMPTOM,
    PRED_HEART_RATE,
    PRED_LOW_BP,
    PRED_LOW_SPO2,
    PRED_NURSE,
    PRED_NURSE_ASSIGNED,
    PRED_PATIENT,
    PRED_PATIENT_UNDER_TREATMENT,
    PRED_PATIENT_WAITING,
    PRED_RESP_RATE,
    PRED_SPECIALTY,
    PRED_SPO2,
    PRED_SYSTOLIC_BP,
    PRED_TEMP,
    STATUS_UNDER_TREATMENT,
    STATUS_WAITING,
)
from shared.schemas import EnvironmentState, Predicate


def environment_to_predicates(state: EnvironmentState) -> Set[Predicate]:
    """
    Convert the complete ER EnvironmentState into a set of symbolic Predicate facts
    ready for the Block 2 Knowledge Base and Block 5 Planner.
    """
    facts: Set[Predicate] = set()

    # 1. Patients, vitals, clinical thresholds, symptoms, and status
    for patient in state.patients.values():
        pid = patient.patient_id
        vitals = patient.current_vitals

        facts.add(Predicate(PRED_PATIENT, (pid,)))
        facts.add(Predicate(PRED_AGE, (pid, patient.age)))
        facts.add(Predicate(PRED_HEART_RATE, (pid, vitals.heart_rate)))
        facts.add(Predicate(PRED_SYSTOLIC_BP, (pid, vitals.systolic_bp)))
        facts.add(Predicate(PRED_SPO2, (pid, vitals.spo2)))
        facts.add(Predicate(PRED_TEMP, (pid, vitals.temperature)))
        facts.add(Predicate(PRED_RESP_RATE, (pid, vitals.respiratory_rate)))

        # Derived clinical threshold flags used by logical rules
        if vitals.systolic_bp < LOW_BP_THRESHOLD:
            facts.add(Predicate(PRED_LOW_BP, (pid,)))
        if vitals.spo2 < LOW_SPO2_THRESHOLD:
            facts.add(Predicate(PRED_LOW_SPO2, (pid,)))

        # Symptoms
        for symptom in patient.symptoms:
            facts.add(Predicate(PRED_HAS_SYMPTOM, (pid, symptom)))

        # Status
        if patient.status == STATUS_WAITING:
            facts.add(Predicate(PRED_PATIENT_WAITING, (pid,)))
        elif patient.status == STATUS_UNDER_TREATMENT:
            facts.add(Predicate(PRED_PATIENT_UNDER_TREATMENT, (pid,)))

    # 2. Doctors
    for doctor in state.doctors.values():
        did = doctor.doctor_id
        facts.add(Predicate(PRED_DOCTOR, (did,)))
        facts.add(Predicate(PRED_SPECIALTY, (did, doctor.specialty)))
        if doctor.available:
            facts.add(Predicate(PRED_AVAILABLE, (did,)))

    # 3. Nurses
    for nurse in state.nurses.values():
        nid = nurse.nurse_id
        facts.add(Predicate(PRED_NURSE, (nid,)))
        if nurse.available:
            facts.add(Predicate(PRED_AVAILABLE, (nid,)))

    # 4. Beds
    for bed in state.beds.values():
        bid = bed.bed_id
        facts.add(Predicate(PRED_BED, (bid,)))
        facts.add(Predicate(PRED_BED_TYPE, (bid, bed.bed_type)))
        if bed.available:
            facts.add(Predicate(PRED_AVAILABLE, (bid,)))

    # 5. Medical Equipment
    for equip in state.equipment.values():
        eid = equip.equipment_id
        facts.add(Predicate(PRED_EQUIPMENT, (eid,)))
        facts.add(Predicate(PRED_EQUIP_TYPE, (eid, equip.equipment_type)))
        if equip.available:
            facts.add(Predicate(PRED_AVAILABLE, (eid,)))

    # 6. Existing Patient-Resource Assignments
    for alloc in state.assignments.values():
        if alloc.deferred:
            continue
        if alloc.doctor_id:
            facts.add(Predicate(PRED_DOC_ASSIGNED, (alloc.patient_id, alloc.doctor_id)))
        if alloc.nurse_id:
            facts.add(Predicate(PRED_NURSE_ASSIGNED, (alloc.patient_id, alloc.nurse_id)))
        if alloc.bed_id:
            facts.add(Predicate(PRED_BED_RESERVED, (alloc.patient_id, alloc.bed_id)))

    return facts


def format_predicates(predicates: Set[Predicate]) -> List[str]:
    """Return a cleanly sorted list of human-readable predicate strings."""
    return sorted(str(p) for p in predicates)
