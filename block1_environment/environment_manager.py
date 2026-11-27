"""Block 1: Emergency Department Environment State Manager."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from block1_environment.predicate_converter import environment_to_predicates
from shared.constants import (
    ALL_SYMPTOMS,
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    RES_BED,
    RES_DOCTOR,
    RES_EQUIPMENT,
    RES_NURSE,
    STATUS_DISCHARGED,
    STATUS_UNDER_TREATMENT,
    STATUS_WAITING,
    VITALS_SEQUENCE_LENGTH,
)
from shared.schemas import (
    BedData,
    DoctorData,
    EnvironmentState,
    EquipmentData,
    NurseData,
    PatientData,
    Predicate,
    ResourceAllocation,
    VitalSnapshot,
)

VALID_BED_TYPES = {BED_ICU, BED_EMERGENCY, BED_EXAM}
VALID_STATUSES = {STATUS_WAITING, STATUS_UNDER_TREATMENT, STATUS_DISCHARGED}
VALID_RESOURCE_TYPES = {RES_DOCTOR, RES_NURSE, RES_BED, RES_EQUIPMENT}


def _vital_from_dict(data: Dict[str, Any]) -> VitalSnapshot:
    return VitalSnapshot(
        heart_rate=float(data["heart_rate"]),
        systolic_bp=float(data["systolic_bp"]),
        spo2=float(data["spo2"]),
        temperature=float(data["temperature"]),
        respiratory_rate=float(data["respiratory_rate"]),
    )


def _vital_to_dict(v: VitalSnapshot) -> Dict[str, float]:
    return {
        "heart_rate": v.heart_rate,
        "systolic_bp": v.systolic_bp,
        "spo2": v.spo2,
        "temperature": v.temperature,
        "respiratory_rate": v.respiratory_rate,
    }


def _normalize_vitals_history(
    current: VitalSnapshot, history: Optional[List[VitalSnapshot]]
) -> List[VitalSnapshot]:
    """Ensure vitals_history always has exactly VITALS_SEQUENCE_LENGTH (5) snapshots."""
    steps = [copy.deepcopy(v) for v in (history or [])]
    if not steps:
        return [copy.deepcopy(current) for _ in range(VITALS_SEQUENCE_LENGTH)]
    if len(steps) < VITALS_SEQUENCE_LENGTH:
        pad_count = VITALS_SEQUENCE_LENGTH - len(steps)
        steps = [copy.deepcopy(steps[0]) for _ in range(pad_count)] + steps
    elif len(steps) > VITALS_SEQUENCE_LENGTH:
        steps = steps[-VITALS_SEQUENCE_LENGTH:]
    return steps


def patient_from_dict(data: Dict[str, Any]) -> PatientData:
    """Parse a PatientData instance from a JSON-compatible dictionary."""
    current = _vital_from_dict(data["current_vitals"])
    raw_history = [_vital_from_dict(v) for v in data.get("vitals_history", [])]
    history = _normalize_vitals_history(current, raw_history)
    symptoms = list(data.get("symptoms", []))
    status = data.get("status", STATUS_WAITING)

    for sym in symptoms:
        if sym not in ALL_SYMPTOMS:
            raise ValueError(
                f"Unknown symptom '{sym}' for patient {data['patient_id']}. "
                f"Expected one of {ALL_SYMPTOMS}."
            )
    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status '{status}'. Expected one of {sorted(VALID_STATUSES)}."
        )

    return PatientData(
        patient_id=str(data["patient_id"]),
        age=int(data["age"]),
        current_vitals=current,
        vitals_history=history,
        symptoms=symptoms,
        status=status,
    )


def patient_to_dict(patient: PatientData) -> Dict[str, Any]:
    """Serialize a PatientData instance to a JSON-compatible dictionary."""
    return {
        "patient_id": patient.patient_id,
        "age": patient.age,
        "symptoms": list(patient.symptoms),
        "status": patient.status,
        "current_vitals": _vital_to_dict(patient.current_vitals),
        "vitals_history": [_vital_to_dict(v) for v in patient.vitals_history],
    }


class EnvironmentManager:
    """
    Manages the live Emergency Department EnvironmentState (Block 1),
    handles JSON scenario loading/saving, dynamic updates, and predicate conversion.
    """

    def __init__(self, state: Optional[EnvironmentState] = None) -> None:
        self.state: EnvironmentState = state if state is not None else EnvironmentState()

    # ------------------------------------------------------------------
    # Serialization & Scenario Loading
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EnvironmentManager:
        state = EnvironmentState()

        for p_raw in data.get("patients", []):
            patient = patient_from_dict(p_raw)
            state.patients[patient.patient_id] = patient

        for d_raw in data.get("doctors", []):
            doc = DoctorData(
                doctor_id=str(d_raw["doctor_id"]),
                specialty=str(d_raw["specialty"]),
                available=bool(d_raw.get("available", True)),
            )
            state.doctors[doc.doctor_id] = doc

        for n_raw in data.get("nurses", []):
            nurse = NurseData(
                nurse_id=str(n_raw["nurse_id"]),
                available=bool(n_raw.get("available", True)),
            )
            state.nurses[nurse.nurse_id] = nurse

        for b_raw in data.get("beds", []):
            bed_type = str(b_raw["bed_type"])
            if bed_type not in VALID_BED_TYPES:
                raise ValueError(
                    f"Unknown bed_type '{bed_type}'. Expected one of {sorted(VALID_BED_TYPES)}."
                )
            bed = BedData(
                bed_id=str(b_raw["bed_id"]),
                bed_type=bed_type,
                available=bool(b_raw.get("available", True)),
            )
            state.beds[bed.bed_id] = bed

        for e_raw in data.get("equipment", []):
            equip = EquipmentData(
                equipment_id=str(e_raw["equipment_id"]),
                equipment_type=str(e_raw["equipment_type"]),
                available=bool(e_raw.get("available", True)),
            )
            state.equipment[equip.equipment_id] = equip

        for a_raw in data.get("assignments", []):
            alloc = ResourceAllocation(
                patient_id=str(a_raw["patient_id"]),
                doctor_id=a_raw.get("doctor_id"),
                bed_id=a_raw.get("bed_id"),
                deferred=bool(a_raw.get("deferred", False)),
                nurse_id=a_raw.get("nurse_id"),
            )
            state.assignments[alloc.patient_id] = alloc

        return cls(state)

    @classmethod
    def load_from_json(cls, filepath: Union[str, Path]) -> EnvironmentManager:
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def load_scenario(self, filepath: Union[str, Path]) -> EnvironmentState:
        """Replace the current state by loading a scenario JSON file."""
        loaded = self.load_from_json(filepath)
        self.state = loaded.state
        return self.state

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patients": [patient_to_dict(p) for p in self.state.patients.values()],
            "doctors": [
                {
                    "doctor_id": d.doctor_id,
                    "specialty": d.specialty,
                    "available": d.available,
                }
                for d in self.state.doctors.values()
            ],
            "nurses": [
                {"nurse_id": n.nurse_id, "available": n.available}
                for n in self.state.nurses.values()
            ],
            "beds": [
                {
                    "bed_id": b.bed_id,
                    "bed_type": b.bed_type,
                    "available": b.available,
                }
                for b in self.state.beds.values()
            ],
            "equipment": [
                {
                    "equipment_id": e.equipment_id,
                    "equipment_type": e.equipment_type,
                    "available": e.available,
                }
                for e in self.state.equipment.values()
            ],
            "assignments": [
                {
                    "patient_id": a.patient_id,
                    "doctor_id": a.doctor_id,
                    "bed_id": a.bed_id,
                    "nurse_id": a.nurse_id,
                    "deferred": a.deferred,
                }
                for a in self.state.assignments.values()
            ],
        }

    def save_to_json(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ------------------------------------------------------------------
    # Dynamic State Update Methods (Used in Block 1 UI & Block 6 Shocks)
    # ------------------------------------------------------------------
    def add_patient(self, patient: PatientData) -> None:
        """Add or register a patient, normalizing vitals_history to 5 steps."""
        for sym in patient.symptoms:
            if sym not in ALL_SYMPTOMS:
                raise ValueError(
                    f"Unknown symptom '{sym}'. Expected one of {ALL_SYMPTOMS}."
                )
        if patient.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{patient.status}'. Expected one of {sorted(VALID_STATUSES)}."
            )
        patient.vitals_history = _normalize_vitals_history(
            patient.current_vitals, patient.vitals_history
        )
        self.state.patients[patient.patient_id] = patient

    def remove_patient(self, patient_id: str) -> None:
        """Remove a patient and any associated resource assignment."""
        if patient_id not in self.state.patients:
            raise KeyError(f"Patient '{patient_id}' not found.")
        self.clear_assignment(patient_id, release_resources=True)
        del self.state.patients[patient_id]

    def update_patient_vitals(
        self, patient_id: str, new_snapshot: VitalSnapshot
    ) -> None:
        """
        Update a patient's current_vitals and append to vitals_history,
        keeping the rolling window at exactly VITALS_SEQUENCE_LENGTH (5) steps.
        """
        if patient_id not in self.state.patients:
            raise KeyError(f"Patient '{patient_id}' not found.")
        patient = self.state.patients[patient_id]
        patient.current_vitals = copy.deepcopy(new_snapshot)
        history = list(patient.vitals_history)
        history.append(copy.deepcopy(new_snapshot))
        patient.vitals_history = _normalize_vitals_history(new_snapshot, history)

    def add_patient_symptom(self, patient_id: str, symptom: str) -> None:
        """Add a validated symptom to an existing patient if not already present."""
        if patient_id not in self.state.patients:
            raise KeyError(f"Patient '{patient_id}' not found.")
        if symptom not in ALL_SYMPTOMS:
            raise ValueError(
                f"Unknown symptom '{symptom}'. Expected one of {ALL_SYMPTOMS}."
            )
        patient = self.state.patients[patient_id]
        if symptom not in patient.symptoms:
            patient.symptoms.append(symptom)

    def update_patient_status(self, patient_id: str, status: str) -> None:
        """Update a patient's status (Waiting, UnderTreatment, Discharged)."""
        if patient_id not in self.state.patients:
            raise KeyError(f"Patient '{patient_id}' not found.")
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Expected one of {sorted(VALID_STATUSES)}."
            )
        self.state.patients[patient_id].status = status

    def set_resource_availability(
        self, resource_type: str, resource_id: str, available: bool
    ) -> None:
        """Toggle availability of a doctor, nurse, bed, or equipment resource."""
        if resource_type not in VALID_RESOURCE_TYPES:
            raise ValueError(
                f"Invalid resource_type '{resource_type}'. "
                f"Expected one of {sorted(VALID_RESOURCE_TYPES)}."
            )

        pool_map = {
            RES_DOCTOR: self.state.doctors,
            RES_NURSE: self.state.nurses,
            RES_BED: self.state.beds,
            RES_EQUIPMENT: self.state.equipment,
        }
        pool = pool_map[resource_type]
        if resource_id not in pool:
            raise KeyError(f"{resource_type} '{resource_id}' not found.")
        pool[resource_id].available = bool(available)

    def record_assignment(
        self, allocation: ResourceAllocation, mark_under_treatment: bool = False
    ) -> None:
        """Record a patient-resource assignment and mark allocated resources unavailable."""
        if allocation.patient_id not in self.state.patients:
            raise KeyError(f"Patient '{allocation.patient_id}' not found.")

        self.state.assignments[allocation.patient_id] = allocation
        if not allocation.deferred:
            if allocation.doctor_id:
                self.set_resource_availability(RES_DOCTOR, allocation.doctor_id, False)
            if allocation.nurse_id:
                self.set_resource_availability(RES_NURSE, allocation.nurse_id, False)
            if allocation.bed_id:
                self.set_resource_availability(RES_BED, allocation.bed_id, False)
            if mark_under_treatment:
                self.update_patient_status(allocation.patient_id, STATUS_UNDER_TREATMENT)

    def clear_assignment(
        self, patient_id: str, release_resources: bool = True
    ) -> None:
        """Remove an existing assignment and optionally mark its resources available again."""
        alloc = self.state.assignments.pop(patient_id, None)
        if alloc and release_resources and not alloc.deferred:
            if alloc.doctor_id and alloc.doctor_id in self.state.doctors:
                self.state.doctors[alloc.doctor_id].available = True
            if alloc.nurse_id and alloc.nurse_id in self.state.nurses:
                self.state.nurses[alloc.nurse_id].available = True
            if alloc.bed_id and alloc.bed_id in self.state.beds:
                self.state.beds[alloc.bed_id].available = True

    def apply_dynamic_event(self, event_data: Dict[str, Any]) -> str:
        """
        Apply a structured dynamic shock event (from scenario_dynamic.json) to the live state.
        Returns the human-readable description of the applied event.
        """
        for upd in event_data.get("resource_updates", []):
            self.set_resource_availability(
                upd["resource_type"], upd["resource_id"], bool(upd["available"])
            )

        for p_raw in event_data.get("new_patients", []):
            self.add_patient(patient_from_dict(p_raw))

        for v_upd in event_data.get("vital_updates", []):
            pid = str(v_upd["patient_id"])
            for sym in v_upd.get("new_symptoms", []):
                self.add_patient_symptom(pid, sym)
            for snap_raw in v_upd.get("snapshots", []):
                self.update_patient_vitals(pid, _vital_from_dict(snap_raw))

        return str(event_data.get("description", event_data.get("title", "Dynamic event applied")))

    # ------------------------------------------------------------------
    # Query & Symbolic Conversion Helpers
    # ------------------------------------------------------------------
    def get_waiting_patients(self) -> List[PatientData]:
        """Return all patients currently waiting for triage/allocation."""
        return [
            p for p in self.state.patients.values() if p.status == STATUS_WAITING
        ]

    def get_summary(self) -> Dict[str, Any]:
        """Return compact ER metrics useful for CLI logs and Streamlit summary cards."""
        return {
            "total_patients": len(self.state.patients),
            "waiting_patients": sum(
                1 for p in self.state.patients.values() if p.status == STATUS_WAITING
            ),
            "under_treatment": sum(
                1
                for p in self.state.patients.values()
                if p.status == STATUS_UNDER_TREATMENT
            ),
            "available_doctors": sum(
                1 for d in self.state.doctors.values() if d.available
            ),
            "available_nurses": sum(
                1 for n in self.state.nurses.values() if n.available
            ),
            "available_icu_beds": sum(
                1
                for b in self.state.beds.values()
                if b.bed_type == BED_ICU and b.available
            ),
            "available_emergency_beds": sum(
                1
                for b in self.state.beds.values()
                if b.bed_type == BED_EMERGENCY and b.available
            ),
            "available_exam_rooms": sum(
                1
                for b in self.state.beds.values()
                if b.bed_type == BED_EXAM and b.available
            ),
            "available_equipment": sum(
                1 for e in self.state.equipment.values() if e.available
            ),
        }

    def snapshot_copy(self) -> EnvironmentState:
        """Return an independent deep copy of the current EnvironmentState."""
        return copy.deepcopy(self.state)

    def to_predicates(self) -> Set[Predicate]:
        """
        Integration Point 1 (Env -> Facts):
        Convert the current EnvironmentState into symbolic Predicate facts.
        """
        return environment_to_predicates(self.state)
