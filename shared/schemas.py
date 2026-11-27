# shared/schemas.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set, Optional, Any


@dataclass(frozen=True)
class Predicate:
    """Symbolic fact or literal, e.g., Predicate('HasSymptom', ('P1', 'ChestPain'))"""
    name: str
    args: Tuple[Any, ...]
    negated: bool = False

    def negate(self) -> Predicate:
        """Return the logical negation of this literal."""
        return Predicate(self.name, self.args, not self.negated)

    def __str__(self) -> str:
        prefix = "NOT " if self.negated else ""
        args_str = ", ".join(str(a) for a in self.args)
        return f"{prefix}{self.name}({args_str})"


@dataclass
class VitalSnapshot:
    """One time step of physiological readings (used in ML current state & DL t1..t5 sequence)"""
    heart_rate: float           # bpm (e.g., 125)
    systolic_bp: float          # mmHg (e.g., 84; Low BP threshold < 95)
    spo2: float                 # % (e.g., 88; Low SpO2 threshold < 92)
    temperature: float          # Celsius (e.g., 39.0)
    respiratory_rate: float     # breaths/min (e.g., 26)

    def to_feature_list(self) -> List[float]:
        """Return vital values in the exact VITAL_FEATURE_NAMES order."""
        return [
            self.heart_rate,
            self.systolic_bp,
            self.spo2,
            self.temperature,
            self.respiratory_rate,
        ]


@dataclass
class PatientData:
    patient_id: str                                # e.g., "P1"
    age: int                                       # e.g., 72
    current_vitals: VitalSnapshot                  # Snapshot used by Block 1 & Block 3 (ML)
    vitals_history: List[VitalSnapshot]            # Exactly 5 steps [t1..t5] used by Block 3 (DL)
    symptoms: List[str] = field(default_factory=list)
    status: str = "Waiting"


@dataclass
class DoctorData:
    doctor_id: str              # e.g., "D1"
    specialty: str              # e.g., "Cardiology" or "General"
    available: bool = True


@dataclass
class NurseData:
    nurse_id: str               # e.g., "N1"
    available: bool = True


@dataclass
class BedData:
    bed_id: str                 # e.g., "ICU1", "EB1", "EX1"
    bed_type: str               # "ICU", "Emergency", "ExamRoom"
    available: bool = True


@dataclass
class EquipmentData:
    equipment_id: str           # e.g., "EQ1"
    equipment_type: str         # "Ventilator", "CardiacMonitor"
    available: bool = True


@dataclass
class ResourceAllocation:
    """Assigned resources for one patient (used in EnvironmentState & Block 4 Search)"""
    patient_id: str
    doctor_id: Optional[str] = None
    bed_id: Optional[str] = None
    deferred: bool = False
    nurse_id: Optional[str] = None


@dataclass
class EnvironmentState:
    """Complete snapshot of the ER managed by Block 1"""
    patients: Dict[str, PatientData] = field(default_factory=dict)
    doctors: Dict[str, DoctorData] = field(default_factory=dict)
    nurses: Dict[str, NurseData] = field(default_factory=dict)
    beds: Dict[str, BedData] = field(default_factory=dict)
    equipment: Dict[str, EquipmentData] = field(default_factory=dict)
    assignments: Dict[str, ResourceAllocation] = field(default_factory=dict)


@dataclass
class PatientRequirement:
    """Structured handoff from Block 2 (Worker 1) -> Block 4 Search (Worker 2)"""
    patient_id: str
    risk_level: str                                # "Critical", "High", "Medium", "Low"
    required_bed_type: str                         # "ICU", "Emergency", "ExamRoom"
    required_specialty: Optional[str] = None       # e.g., "Cardiology" or None (any doctor)
    requires_urgent_eval: bool = False
    requires_nurse: bool = False


@dataclass
class ReasoningOutput:
    """Returned by Block 2 Reasoning Engine"""
    all_facts: Set[Predicate]
    derived_facts: Set[Predicate]
    deduction_trace: List[str]                     # Human-readable step-by-step forward chaining logs
    resolution_traces: Dict[str, Tuple[bool, List[str]]]  # query_str -> (proven, trace_lines)
    requirements: Dict[str, PatientRequirement]    # Keyed by patient_id -> passed directly to Block 4!


@dataclass
class SearchOutput:
    """Returned by Block 4 Search (Worker 2) -> passed to Block 5 Planning"""
    algorithm_name: str                            # "UCS" or "A*"
    allocations: Dict[str, ResourceAllocation]     # patient_id -> ResourceAllocation
    total_cost: float
    explored_states: int
    execution_time_ms: float
    success: bool
    message: str = ""


@dataclass
class PlanAction:
    """Single step in Block 5 Action Plan"""
    action_name: str                               # e.g., "ReserveICUBed"
    args: Tuple[str, ...]                          # e.g., ("P1", "ICU1")
    preconditions: Set[Predicate]
    add_effects: Set[Predicate]
    delete_effects: Set[Predicate]

    def __str__(self) -> str:
        return f"{self.action_name}({', '.join(self.args)})"


@dataclass
class PlanOutput:
    """Returned by Block 5 Planner (Worker 2)"""
    actions: List[PlanAction]
    is_valid: bool
    validation_trace: List[str]                    # Step-by-step confirmation of satisfied preconditions


@dataclass
class AgentCycleResult:
    """Complete output of one Block 6 IntelligentAgent.run_cycle() execution"""
    cycle_id: int
    event_description: str
    base_facts: Set[Predicate]
    ml_predictions: Dict[str, Tuple[Predicate, Dict[str, Any]]]  # patient_id -> (Predicate, details)
    dl_predictions: Dict[str, Tuple[Predicate, Dict[str, Any]]]  # patient_id -> (Predicate, details)
    reasoning: ReasoningOutput
    search_astar: SearchOutput
    search_ucs: Optional[SearchOutput]
    plan: PlanOutput
