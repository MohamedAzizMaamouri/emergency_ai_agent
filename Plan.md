# GL4 Artificial Intelligence — Integrated Emergency Management AI Agent
## Complete 2-Worker Execution Plan & Shared Technical Contract

**Deadline:** December 1, 2026  
**Project Type:** Educational Simulation & Decision-Support Prototype (Strictly non-diagnostic, no LLM)  
**Working Team:** 2 Active Developers (**Worker 1** & **Worker 2**)  
**Report Structure:** 6 Modular Chapters (mapped cleanly to 6 on-paper team members)

---

## 1. Work Split: Real Execution vs. 6-Member Report Mapping

To keep development fast and prevent integration friction, work is split cleanly by coupling: **Worker 1** owns the *Knowledge, Symbolic Logic, and Tabular ML* half, while **Worker 2** owns the *Sequential Deep Learning, Search, and Planning* half. Both come together for **Block 6**.

| Block | Module Name | Actual Developer | On-Paper Report Owner | Core Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **Block 1** | Environment & Knowledge Representation | **Worker 1** | Member 1 | Entities, state manager, predicate converter, base UI/input forms |
| **Block 2** | Logical Reasoning (Deduction, Unification, Resolution) | **Worker 1** | Member 2 | Knowledge Base, rules, unification, forward chaining, resolution traces |
| **Block 3 (ML)** | Classical Machine Learning | **Worker 1** | Member 3 *(shared)* | Tabular dataset, ML risk model (`ML_Risk`), metrics & evaluation |
| **Block 3 (DL)** | Deep Learning (Temporal) | **Worker 2** | Member 3 *(shared)* | Time-series dataset ($t_1 \dots t_5$), LSTM/GRU (`DL_Risk`), metrics & evaluation |
| **Block 4** | Search & Resource Allocation | **Worker 2** | Member 4 | State-space formulation, UCS & $A^*$ with heuristic, benchmark charts |
| **Block 5** | Planning & Decision Making | **Worker 2** | Member 5 | STRIPS action schemas, precondition/effect planner, plan validator |
| **Block 6** | Integration, Dynamic Agent & Demo | **Worker 1 + Worker 2** | Member 6 | Unified agent loop, static + dynamic replanning demos, final UI & report |

---

## 2. Tech Stack & Exact Repository Structure

Use **pure Python (3.10+)** across all six blocks to eliminate cross-language integration issues.

### Required Libraries (`requirements.txt`)
```text
numpy
pandas
scikit-learn
torch
matplotlib
seaborn
streamlit
```

### Exact Folder Layout
Create this exact folder tree on **Day 1, Hour 1** and push it to Git so both workers import from the exact same paths:

```text
emergency_ai_agent/
├── requirements.txt
├── main_app.py                     # Streamlit Demo UI (Block 1 Input + Block 6 Live Pipeline)
├── shared/                         # LOCKED CONTRACT (Do NOT rename anything without telling both workers!)
│   ├── __init__.py
│   ├── constants.py                # Exact string constants (risk levels, symptoms, specialties, predicates)
│   └── schemas.py                  # Exact Python dataclasses passed between modules
├── data/
│   ├── tabular_patients.csv        # Generated/cleaned dataset for Worker 1 (ML)
│   ├── temporal_patients.npz       # Generated/cleaned sequential dataset (t1..t5) for Worker 2 (DL)
│   └── scenarios/
│       ├── scenario_static.json    # Complete End-to-End Example (P1, P2, P3)
│       └── scenario_dynamic.json   # Dynamic Shock (ICU1 unavailable / P4 arrives / P1 deteriorates)
├── block1_environment/
│   ├── __init__.py
│   ├── environment_manager.py      # State management + updates (Worker 1)
│   └── predicate_converter.py      # Converts EnvironmentState -> Set[Predicate] (Worker 1)
├── block2_reasoning/
│   ├── __init__.py
│   ├── knowledge_base.py           # Fact & Rule storage (Worker 1)
│   ├── unification.py              # Formal unification algorithm (Worker 1)
│   ├── deduction.py                # Forward chaining + readable trace (Worker 1)
│   ├── resolution.py               # Formal resolution prover + readable trace (Worker 1)
│   └── reasoning_engine.py         # Facade combining KB, deduction, resolution (Worker 1)
├── block3_ml_dl/
│   ├── __init__.py
│   ├── ml_train.py                 # Trains & evaluates Classical ML models (Worker 1)
│   ├── ml_predictor.py             # Loads saved ML model -> outputs ML_Risk Predicate (Worker 1)
│   ├── dl_train.py                 # Trains & evaluates LSTM/GRU model (Worker 2)
│   ├── dl_predictor.py             # Loads saved DL model -> outputs DL_Risk Predicate (Worker 2)
│   └── saved_models/               # .joblib (ML) and .pt (DL) weights
├── block4_search/
│   ├── __init__.py
│   ├── problem_formulation.py      # State, Actions, Transition, Goal Test, Cost Function (Worker 2)
│   ├── search_algorithms.py        # UCS and A* + heuristic h(n) (Worker 2)
│   └── benchmarks.py               # Runs UCS vs A* comparisons & saves report plots (Worker 2)
├── block5_planning/
│   ├── __init__.py
│   ├── action_schemas.py           # STRIPS actions with preconditions, add_effects, del_effects (Worker 2)
│   ├── planner.py                  # Forward planner generating ordered action list (Worker 2)
│   └── validator.py                # Verifies plan legality against current state (Worker 2)
├── block6_agent/
│   ├── __init__.py
│   └── intelligent_agent.py        # Master loop connecting Blocks 1 -> 3 -> 2 -> 4 -> 5 + Replanning (Both)
└── report_assets/                  # Exported confusion matrices, UCS vs A* charts, trace logs
```

---

## 3. THE SHARED CONTRACT (Preventing Misnaming)

> **GOLDEN RULE:** Neither worker may invent custom string names for symptoms, risk levels, predicates, or dictionary keys. **Always import constants from `shared/constants.py` and dataclasses from `shared/schemas.py`.**

### 3.1 Exact Constants (`shared/constants.py`)

Copy this file verbatim into `shared/constants.py` before writing any block code:

```python
# shared/constants.py

# 1. Risk Levels (MUST match across ML, DL, KB, Search, and Planning)
RISK_LOW = "Low"
RISK_MEDIUM = "Medium"
RISK_HIGH = "High"
RISK_CRITICAL = "Critical"
RISK_LEVELS = [RISK_LOW, RISK_MEDIUM, RISK_HIGH, RISK_CRITICAL]
RISK_TO_INT = {RISK_LOW: 0, RISK_MEDIUM: 1, RISK_HIGH: 2, RISK_CRITICAL: 3}
INT_TO_RISK = {0: RISK_LOW, 1: RISK_MEDIUM, 2: RISK_HIGH, 3: RISK_CRITICAL}

# 2. Symptoms (Exact PascalCase strings)
SYMPTOM_CHEST_PAIN = "ChestPain"
SYMPTOM_SHORTNESS_OF_BREATH = "ShortnessOfBreath"
SYMPTOM_ABDOMINAL_PAIN = "AbdominalPain"
SYMPTOM_MODERATE_FEVER = "ModerateFever"
SYMPTOM_HIGH_FEVER = "HighFever"
SYMPTOM_DIZZINESS = "Dizziness"
ALL_SYMPTOMS = [
    SYMPTOM_CHEST_PAIN,
    SYMPTOM_SHORTNESS_OF_BREATH,
    SYMPTOM_ABDOMINAL_PAIN,
    SYMPTOM_MODERATE_FEVER,
    SYMPTOM_HIGH_FEVER,
    SYMPTOM_DIZZINESS,
]

# 3. Resource Types, Bed Types, Specialties & Equipment
RES_DOCTOR = "doctor"
RES_NURSE = "nurse"
RES_BED = "bed"
RES_EQUIPMENT = "equipment"

BED_ICU = "ICU"
BED_EMERGENCY = "Emergency"
BED_EXAM = "ExamRoom"

SPEC_CARDIOLOGY = "Cardiology"
SPEC_GENERAL = "General"
SPEC_EMERGENCY = "EmergencyMedicine"

EQUIP_VENTILATOR = "Ventilator"
EQUIP_MONITOR = "CardiacMonitor"

# 4. Patient Statuses
STATUS_WAITING = "Waiting"
STATUS_UNDER_TREATMENT = "UnderTreatment"
STATUS_DISCHARGED = "Discharged"

# 5. Search Algorithms
ALGO_UCS = "UCS"
ALGO_ASTAR = "A*"

# 6. Clinical Thresholds, Sequence Config & ML/DL Shared Keys
LOW_BP_THRESHOLD = 95.0          # systolic_bp < 95 -> LowBloodPressure
LOW_SPO2_THRESHOLD = 92.0        # spo2 < 92 -> LowOxygenSaturation
ML_CONFIDENCE_THRESHOLD = 0.70   # Minimum ML probability for High/Critical rules
DL_CONFIDENCE_THRESHOLD = 0.75   # Minimum DL probability for High/Critical rules

VITALS_SEQUENCE_LENGTH = 5       # Exactly 5 steps [t1..t5] for Block 3 (DL)
VITAL_FEATURE_NAMES = [
    "heart_rate",
    "systolic_bp",
    "spo2",
    "temperature",
    "respiratory_rate",
]

# Standard keys for the `details` dict returned by MLRiskPredictor & DLRiskPredictor
KEY_RISK_LEVEL = "risk_level"
KEY_CONFIDENCE = "confidence"
KEY_PROBABILITIES = "probabilities"  # Dict[str, float] keyed by RISK_LEVELS

# 7. Canonical Predicate Names (Single Source of Truth)
PRED_PATIENT = "Patient"                                # Patient(p_id)
PRED_AGE = "Age"                                        # Age(p_id, age)
PRED_HEART_RATE = "HeartRate"                           # HeartRate(p_id, hr)
PRED_SYSTOLIC_BP = "SystolicBP"                         # SystolicBP(p_id, bp)
PRED_LOW_BP = "LowBloodPressure"                        # LowBloodPressure(p_id)
PRED_SPO2 = "OxygenSaturation"                          # OxygenSaturation(p_id, spo2)
PRED_LOW_SPO2 = "LowOxygenSaturation"                   # LowOxygenSaturation(p_id)
PRED_TEMP = "Temperature"                               # Temperature(p_id, temp)
PRED_RESP_RATE = "RespiratoryRate"                      # RespiratoryRate(p_id, rr)
PRED_HAS_SYMPTOM = "HasSymptom"                         # HasSymptom(p_id, symptom)
PRED_PATIENT_WAITING = "PatientWaiting"                 # PatientWaiting(p_id)
PRED_PATIENT_UNDER_TREATMENT = "PatientUnderTreatment"  # PatientUnderTreatment(p_id)

PRED_DOCTOR = "Doctor"                                  # Doctor(d_id)
PRED_NURSE = "Nurse"                                    # Nurse(n_id)
PRED_SPECIALTY = "Specialty"                            # Specialty(d_id, spec)
PRED_BED = "Bed"                                        # Bed(b_id)
PRED_BED_TYPE = "BedType"                               # BedType(b_id, bed_type)
PRED_EQUIPMENT = "Equipment"                            # Equipment(e_id)
PRED_EQUIP_TYPE = "EquipmentType"                       # EquipmentType(e_id, eq_type)
PRED_AVAILABLE = "Available"                            # Available(resource_id)

# Block 3 -> Block 2 Predicates
PRED_ML_RISK = "ML_Risk"                                # ML_Risk(p_id, risk_level, prob)
PRED_DL_RISK = "DL_Risk"                                # DL_Risk(p_id, risk_level, prob)

# Block 2 Derived Conclusions
PRED_CRITICAL_RISK = "CriticalRisk"                     # CriticalRisk(p_id)
PRED_HIGH_RISK = "HighRisk"                             # HighRisk(p_id)
PRED_MEDIUM_RISK = "MediumRisk"                         # MediumRisk(p_id)
PRED_LOW_RISK = "LowRisk"                               # LowRisk(p_id)
PRED_REQ_URGENT_EVAL = "RequiresUrgentEvaluation"       # RequiresUrgentEvaluation(p_id)
PRED_REQ_ICU = "RequiresICU"                            # RequiresICU(p_id)
PRED_REQ_EMERG_BED = "RequiresEmergencyBed"             # RequiresEmergencyBed(p_id)
PRED_REQ_EXAM_ROOM = "RequiresExamRoom"                 # RequiresExamRoom(p_id)
PRED_REQ_SPECIALIST = "RequiresSpecialist"              # RequiresSpecialist(p_id, spec)

# Block 5 Planning State Predicates
PRED_DOC_ASSIGNED = "DoctorAssigned"                    # DoctorAssigned(p_id, d_id)
PRED_BED_RESERVED = "BedReserved"                       # BedReserved(p_id, b_id)
PRED_EVAL_DONE = "UrgentEvaluationDone"                 # UrgentEvaluationDone(p_id)
PRED_TRANSFERRED = "PatientTransferred"                 # PatientTransferred(p_id, b_id)
PRED_MONITORING = "MonitoringStarted"                   # MonitoringStarted(p_id)
PRED_REEVAL_DONE = "FollowUpEvaluationDone"             # FollowUpEvaluationDone(p_id)
```

### 3.2 Exact Shared Data Structures (`shared/schemas.py`)

Copy this verbatim into `shared/schemas.py`. Every cross-worker handoff uses these exact objects:

```python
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
```

### 3.3 Exact Cross-Worker Function Signatures (The 4 Integration Points)

Both workers can build and unit-test their modules completely independently using mock instances of the dataclasses above, as long as they obey these four exact function signatures:

| Integration Boundary | Owner | Exact Function Signature | Return Type |
| :--- | :--- | :--- | :--- |
| **1. Env -> Facts** | Worker 1 | `EnvironmentManager.to_predicates() -> Set[Predicate]` | `Set[Predicate]` |
| **2. ML & DL -> KB** | Worker 1 (ML) / Worker 2 (DL) | `MLRiskPredictor.predict(patient: PatientData) -> Tuple[Predicate, dict]` <br> `DLRiskPredictor.predict(patient: PatientData) -> Tuple[Predicate, dict]` | `(Predicate("ML_Risk", (p_id, level, prob)), details)` <br> `(Predicate("DL_Risk", (p_id, level, prob)), details)` |
| **3. KB -> Search** | Worker 1 | `ReasoningEngine.run(base_facts: Set[Predicate], queries: List[Predicate]) -> ReasoningOutput` | `ReasoningOutput` (contains `.requirements` for Search!) |
| **4. Search -> Plan** | Worker 2 | `ResourceAllocator.solve(env: EnvironmentState, reqs: Dict[str, PatientRequirement], algo: str) -> SearchOutput` <br> `ActionPlanner.generate_plan(initial_facts: Set[Predicate], search_out: SearchOutput, reqs: Dict[str, PatientRequirement]) -> PlanOutput` | `SearchOutput` <br> `PlanOutput` |

---

## 4. Detailed Work Plan — WORKER 1 (Blocks 1, 2, & Classical ML)

### Module A: Block 1 — Environment & Knowledge Representation (`block1_environment/`)
1. **`environment_manager.py`**:
   * Load initial emergency scenarios from JSON (`data/scenarios/scenario_static.json`).
   * Implement dynamic update methods needed for Block 6:
     * `add_patient(patient: PatientData)`
     * `update_patient_vitals(patient_id: str, new_snapshot: VitalSnapshot)` (appends to `vitals_history`, keeps last 5 steps, updates `current_vitals`)
     * `set_resource_availability(resource_type: str, resource_id: str, available: bool)` (e.g., mark `ICU1` unavailable!)
2. **`predicate_converter.py`**:
   * Convert every entity in `EnvironmentState` into `Predicate` objects using `shared/constants.py`.
   * Apply clean clinical thresholds to produce boolean predicates needed by logical rules:
     * If `systolic_bp < 95` -> add `Predicate(PRED_LOW_BP, (p_id,))`
     * If `spo2 < 92` -> add `Predicate(PRED_LOW_SPO2, (p_id,))`
     * If `status == STATUS_WAITING` -> add `Predicate(PRED_PATIENT_WAITING, (p_id,))`
     * For every symptom in `patient.symptoms` -> add `Predicate(PRED_HAS_SYMPTOM, (p_id, symptom))`
     * For every available doctor/nurse/bed/equipment -> add `Predicate(PRED_AVAILABLE, (res_id,))`

### Module B: Block 2 — Logical Reasoning Engine (`block2_reasoning/`)
1. **`unification.py`**:
   * Implement `is_variable(term)`: treat lowercase single-letter or `"?x"` strings (e.g., `"x"`, `"y"`, `"d"`, `"p"`) as variables, and uppercase/alphanumeric IDs (`"P1"`, `"Cardiology"`, `"ICU1"`) as constants.
   * Implement `unify(pred1: Predicate, pred2: Predicate, subst: dict = None) -> Optional[dict]` and `substitute(pred: Predicate, subst: dict) -> Predicate`.
2. **`knowledge_base.py`**:
   * Define `Rule(name: str, premises: List[Predicate], conclusion: Predicate, condition: Optional[Callable] = None)` (the optional `condition` handles probability thresholds like `prob >= 0.75` on `ML_Risk` / `DL_Risk`).
   * **Mandatory Rule Set (Minimum 12 Rules covering all paths):**
     * `R1`: `HasSymptom(x, ChestPain) AND LowBloodPressure(x) -> HighRisk(x)`
     * `R2`: `HasSymptom(x, ShortnessOfBreath) AND LowOxygenSaturation(x) -> HighRisk(x)`
     * `R3`: `ML_Risk(x, High, prob) [prob >= 0.70] -> HighRisk(x)`
     * `R4`: `ML_Risk(x, Critical, prob) [prob >= 0.70] -> CriticalRisk(x)`
     * `R5`: `DL_Risk(x, Critical, prob) [prob >= 0.75] -> CriticalRisk(x)` *(Key Block 3 -> Block 2 bridge!)*
     * `R6`: `DL_Risk(x, High, prob) [prob >= 0.75] -> HighRisk(x)`
     * `R7`: `HighRisk(x) AND LowOxygenSaturation(x) -> CriticalRisk(x)`
     * `R8`: `CriticalRisk(x) -> RequiresICU(x)`
     * `R9`: `CriticalRisk(x) -> RequiresUrgentEvaluation(x)`
     * `R10`: `HighRisk(x) -> RequiresUrgentEvaluation(x)`
     * `R11`: `HighRisk(x) -> RequiresEmergencyBed(x)`
     * `R12`: `HasSymptom(x, ChestPain) -> RequiresSpecialist(x, Cardiology)`
     * `R13`: `ML_Risk(x, Medium, prob) -> MediumRisk(x)` & `MediumRisk(x) -> RequiresEmergencyBed(x)`
     * `R14`: `ML_Risk(x, Low, prob) -> LowRisk(x)` & `LowRisk(x) -> RequiresExamRoom(x)`
3. **`deduction.py`**:
   * Forward chaining loop: repeatedly match rules via `unify()` against current facts until no new facts are derived.
   * Record every step in `deduction_trace`: e.g., `"[Rule R5] Matched DL_Risk(P1, Critical, 0.91) with {x: P1} => Derived CriticalRisk(P1)"`.
4. **`resolution.py`**:
   * Convert facts and Horn-clause rules ($A \land B \rightarrow C \equiv \neg A \lor \neg B \lor C$) into CNF clauses (sets of `Predicate` literals).
   * To prove a query like `RequiresICU(P1)?`:
     1. Negate the query: `NOT RequiresICU(P1)`.
     2. Repeatedly select two clauses containing complementary literals (`P` and `NOT P`) that unify via `unify()`.
     3. Produce the resolvent clause and log the exact step: `"Resolve {NOT RequiresICU(P1)} with {NOT CriticalRisk(x), RequiresICU(x)} using {x: P1} => {NOT CriticalRisk(P1)}"`.
     4. Stop and return `(True, trace)` when the empty clause `{}` is derived!
5. **`reasoning_engine.py`**:
   * Runs deduction, runs resolution on key queries (e.g., `RequiresICU(p)` and `RequiresUrgentEvaluation(p)` for waiting patients), and packages the highest derived risk/bed/specialty for each patient into `Dict[str, PatientRequirement]` so Worker 2's Search module receives clean structured input.

### Module C: Block 3 (Classical ML Half) (`block3_ml_dl/ml_*.py`)
1. **Dataset (`data/tabular_patients.csv`)**:
   * Generate a realistic synthetic triage dataset of ~2,000 patients (or adapt an open emergency triage dataset) with exact columns matching `PatientData`:
     * `age`, `heart_rate`, `systolic_bp`, `spo2`, `temperature`, `respiratory_rate`, plus binary columns for all 6 symptoms in `ALL_SYMPTOMS`, and target `risk_level` (`Low`, `Medium`, `High`, `Critical`).
   * Introduce realistic noise and slight class imbalance (fewer `Critical` cases than `Low`/`Medium`) so you have authentic findings to discuss in the report's limitations section.
2. **Training & Evaluation (`ml_train.py`)**:
   * Stratified 80/20 train-test split, `StandardScaler` preprocessing.
   * Train and compare **at least 2 classifiers** (e.g., **Random Forest** vs. **Logistic Regression** or **SVM**) and justify selecting Random Forest (handles non-linear vital interactions and tabular features cleanly).
   * Export to `report_assets/`: accuracy, precision, recall, F1-score (macro & weighted), and a saved `ml_confusion_matrix.png`.
   * Save the trained pipeline with `joblib` to `block3_ml_dl/saved_models/ml_model.joblib`.
3. **Inference Wrapper (`ml_predictor.py`)**:
   * `predict(patient: PatientData)` extracts the feature vector from `patient.age`, `patient.current_vitals`, and `patient.symptoms`, calls `model.predict_proba()`, and returns `Predicate(PRED_ML_RISK, (patient.patient_id, predicted_label, round(prob, 2)))`.

---

## 5. Detailed Work Plan — WORKER 2 (Deep Learning, Block 4, & Block 5)

### Module A: Block 3 (Deep Learning Half) (`block3_ml_dl/dl_*.py`)
1. **Sequential Dataset (`data/temporal_patients.npz`)**:
   * Shape: $X \in \mathbb{R}^{N \times 5 \times 5}$ ($N \approx 2500$ patients, $T = 5$ time steps $t_1 \dots t_5$, $F = 5$ features matching `VitalSnapshot`: `[heart_rate, systolic_bp, spo2, temperature, respiratory_rate]`), $y \in \{0, 1, 2, 3\}$.
   * **Crucial Role Distinction from ML:** Ensure the dataset explicitly contains *trajectory patterns* that a static snapshot misses:
     * **Deteriorating Critical Pattern:** Starts borderline ($t_1$: HR 105, BP 110, $\text{SpO}_2$ $95\%$) and worsens steadily ($t_5$: HR 132, BP 84, $\text{SpO}_2$ $87\%$) -> `Critical`.
     * **Rapidly Worsening High Pattern:** Moderate deterioration -> `High`.
     * **Stable / Recovering Pattern:** Slightly elevated at $t_1$ but improves by $t_5$ -> `Low` or `Medium`.
2. **Model Architecture & Training (`dl_train.py`)**:
   * Build a clean PyTorch **LSTM** (or **GRU**): `nn.LSTM(input_size=5, hidden_size=32, num_layers=1, batch_first=True)` -> `Dropout(0.2)` -> `Linear(32, 4)`.
   * Normalize features across the training split (save the mean/std scaler params alongside the weights!).
   * Track training vs. validation loss across epochs (save `dl_training_curves.png` for the overfitting analysis in the report).
   * Evaluate on the test split: accuracy, precision, recall, F1-score, and save `dl_confusion_matrix.png` to `report_assets/`.
   * Save model weights + scaler to `block3_ml_dl/saved_models/dl_model.pt`.
3. **Inference Wrapper (`dl_predictor.py`)**:
   * `predict(patient: PatientData)` converts `patient.vitals_history` (5 `VitalSnapshot` objects) into a $(1, 5, 5)$ tensor, applies the saved normalization, runs `softmax`, and returns `Predicate(PRED_DL_RISK, (patient.patient_id, predicted_label, round(prob, 2)))`.

### Module B: Block 4 — Search & Intelligent Resource Allocation (`block4_search/`)
1. **Problem Formulation (`problem_formulation.py`)**:
   * **Search State (`AllocationState`)**: Immutable/hashable state containing:
     * `assignments`: tuple of `(patient_id, bed_id, doctor_id)` already assigned.
     * `unassigned_patients`: tuple of patient IDs still needing allocation.
     * `available_beds`: tuple of `(bed_id, bed_type)` currently free.
     * `available_doctors`: tuple of `(doctor_id, specialty)` currently free.
   * **Initial State**: All waiting patients from `requirements` are in `unassigned_patients`; all currently `available=True` beds and doctors from `EnvironmentState` are in `available_beds` / `available_doctors`.
   * **Actions & Transition Model**: For the next unassigned patient $p$, generate valid transitions:
     * Assign an available `(bed, doctor)` pair matching (or falling back from) $p$'s requirements -> removes that bed and doctor from available pools so **no double-booking can ever occur**.
     * Also include a high-penalty `DeferPatient(p)` action (only used when physical hospital resources run completely out, e.g., during the dynamic shock when ICU1 becomes unavailable and a 2nd critical patient arrives, preventing the search from crashing with no solution!).
   * **Goal Test**: `len(state.unassigned_patients) == 0` AND all feasible critical requirements are satisfied without conflicts.
   * **Meaningful Cost Function $g(n)$**:
     * Base assignment cost: $1.0$
     * Exact bed match (e.g., Critical -> ICU): $+0$
     * Bed mismatch penalty: $+50$ (Critical placed in Emergency bed when no ICU exists), $+100$ (Critical deferred)
     * Specialty match (e.g., Cardiology -> Cardiologist): $+0$; General doctor fallback for specialist need: $+15$
     * Waiting/ordering penalty: assigning a lower-risk patient before a higher-risk patient incurs a priority violation cost (e.g., $+20 \times \text{num\_waiting\_higher\_priority}$).
     * Resource waste penalty: assigning a scarce ICU bed to a `Low` or `Medium` risk patient incurs $+80$.
2. **Search Algorithms (`search_algorithms.py`)**:
   * Implement **Uniform Cost Search (UCS)** using `heapq` ordered by $g(n)$.
   * Implement **$A^*$ Search** using `heapq` ordered by $f(n) = g(n) + h(n)$.
   * **Admissible & Justified Heuristic $h(n)$**:
     * Estimate the minimum remaining cost to satisfy all remaining unassigned patients:
       $$h(n) = \sum_{p \in \text{unassigned}} \Big( 1.0 + \text{min\_bed\_penalty}(p, \text{avail\_beds}) + \text{min\_spec\_penalty}(p, \text{avail\_docs}) \Big)$$
     * Why it is admissible: every remaining patient must pay at least the base assignment cost ($1.0$), plus if no matching bed/specialist exists in the remaining pool, they *must* incur at least the fallback penalty. Thus $h(n)$ never overestimates the true remaining cost!
3. **Benchmarks (`benchmarks.py`)**:
   * Test UCS vs. $A^*$ across 3 problem sizes (3 patients, 5 patients, 7 patients).
   * Record `execution_time_ms`, `explored_states`, `total_cost`, and allocation quality.
   * Generate comparison bar charts (`report_assets/search_ucs_vs_astar.png`) for the report.

### Module C: Block 5 — Planning & Decision Making (`block5_planning/`)
*Make sure the report clearly emphasizes the conceptual boundary:* **Search (Block 4)** decides *which* resource configuration `(P1 -> ICU1, D1)` is optimal; **Planning (Block 5)** computes the *strictly ordered sequence of actions* that transitions the hospital from its current symbolic state to that target configuration while respecting preconditions and effects.

1. **STRIPS Action Schemas (`action_schemas.py`)**:
   Define parameterized action templates with exact `preconditions`, `add_effects`, and `delete_effects`:
   * **`AssignDoctor(p, d)`**
     * Pre: `{PatientWaiting(p), Available(d)}`
     * Add: `{DoctorAssigned(p, d)}`
     * Del: `{Available(d)}`
   * **`ReserveICUBed(p, b)`**
     * Pre: `{CriticalRisk(p), BedType(b, ICU), Available(b)}`
     * Add: `{BedReserved(p, b)}`
     * Del: `{Available(b)}`
   * **`ReserveEmergencyBed(p, b)`**
     * Pre: `{PatientWaiting(p), BedType(b, Emergency), Available(b)}`
     * Add: `{BedReserved(p, b)}`
     * Del: `{Available(b)}`
   * **`ReserveExamRoom(p, b)`**
     * Pre: `{PatientWaiting(p), BedType(b, ExamRoom), Available(b)}`
     * Add: `{BedReserved(p, b)}`
     * Del: `{Available(b)}`
   * **`PerformUrgentEvaluation(p, d)`**
     * Pre: `{RequiresUrgentEvaluation(p), DoctorAssigned(p, d)}`
     * Add: `{UrgentEvaluationDone(p)}`
     * Del: `{}`
   * **`TransferPatient(p, b)`** *(Notice: CANNOT run before `BedReserved(p, b)`!)*
     * Pre: `{BedReserved(p, b), UrgentEvaluationDone(p)}` *(for urgent patients)* OR `{BedReserved(p, b), DoctorAssigned(p, d)}` *(for non-urgent)*
     * Add: `{PatientTransferred(p, b)}`
     * Del: `{PatientWaiting(p)}`
   * **`StartMonitoring(p, b)`** *(Notice: CANNOT run before `PatientTransferred(p, b)`!)*
     * Pre: `{PatientTransferred(p, b)}`
     * Add: `{MonitoringStarted(p)}`
     * Del: `{}`
2. **Forward State-Space Planner (`planner.py`)**:
   * Convert `SearchOutput.allocations` into a set of **Goal Predicates** (e.g., for every allocated patient $p$ with doctor $d$ and bed $b$, require `DoctorAssigned(p, d)`, `BedReserved(p, b)`, `PatientTransferred(p, b)`, `MonitoringStarted(p)`, plus `UrgentEvaluationDone(p)` if `requires_urgent_eval`).
   * Run a forward BFS/Greedy planner over grounded applicable actions (filtering strictly to actions whose `preconditions.issubset(current_state)`), applying `next_state = (current_state - action.delete_effects) | action.add_effects` until `goal_predicates.issubset(current_state)`.
3. **Plan Validator (`validator.py`)**:
   * Independently simulate the generated action list from `initial_facts` step by step.
   * Confirm every single precondition is satisfied before executing each action; return `is_valid=True` plus a clean human-readable `validation_trace` proving no illegal steps occurred.

---

## 6. Block 6 — Joint Integration, Dynamic Scenarios & Demo UI (Both Workers)

Once both halves pass unit tests, meet up to wire `block6_agent/intelligent_agent.py` and `main_app.py`.

### The Unified Agent Loop (`IntelligentAgent.run_cycle()`)
```text
[1] EnvironmentManager.to_predicates()         --> Base symbolic facts (Block 1)
         |
         v
[2] For each waiting patient:
      MLRiskPredictor.predict(patient)         --> ML_Risk(p, level, prob) (Block 3 - ML)
      DLRiskPredictor.predict(patient)         --> DL_Risk(p, level, prob) (Block 3 - DL)
      Add both predicates to Base Facts
         |
         v
[3] ReasoningEngine.run(facts, queries)        --> Derived facts + Traces + Requirements (Block 2)
         |
         v
[4] ResourceAllocator.solve(env, reqs, "A*")   --> Optimal allocation + UCS comparison (Block 4)
         |
         v
[5] ActionPlanner.generate_plan(facts, alloc)  --> Validated ordered action sequence (Block 5)
         |
         v
[6] Detect Environment Change?
      YES -> Update EnvironmentState -> Invalidate obsolete plan -> Loop back to [1]!
```

### Mandatory Demo Scenarios (Built into `data/scenarios/` & Streamlit Buttons)
1. **Scenario 1 — Complete End-to-End Scenario (Matches Project PDF):**
   * **Patients:**
     * `P1` (Age 72): Chest pain, shortness of breath, low BP ($84$), $\text{SpO}_2 = 88\%$, Temp $39^{\circ}\text{C}$, deteriorating $t_1 \dots t_5$ history. -> ML predicts `High`, DL predicts `Critical` -> KB deduces `CriticalRisk(P1)`, `RequiresICU(P1)`, `RequiresSpecialist(P1, Cardiology)`, `RequiresUrgentEvaluation(P1)` (with Resolution trace!).
     * `P2` (Age 45): Moderate fever, stable vitals -> `Medium` -> `RequiresEmergencyBed(P2)`.
     * `P3` (Age 30): Abdominal pain, stable vitals -> `Low` -> `RequiresExamRoom(P3)`.
   * **Resources:** 2 Doctors (`D1` Cardiology, `D2` General), 2 Emergency Beds (`EB1`, `EB2`), 1 Exam Room (`EX1`), 1 ICU Bed (`ICU1`).
   * **Outcome:** $A^*$ allocates `P1 -> (ICU1, D1)`, `P2 -> (EB1, D2)`, and Planning produces the ordered validated action plan.
2. **Scenario 2 — Dynamic Replanning Shock (Two One-Click Triggers in UI):**
   * **Shock A (Resource Loss + New Arrival):** Before `P1`'s transfer completes, `ICU1` suddenly becomes unavailable (equipment failure/occupied) AND a new critical patient `P4` arrives. The agent detects the state change, invalidates the old plan, updates the KB, re-runs Search (allocating fallback Emergency beds + prioritizing urgent stabilization), and outputs a brand-new valid plan.
   * **Shock B (Patient Deterioration):** `P2`'s vitals worsen over time ($t_1 \dots t_5$ spikes). Re-running DL changes `DL_Risk(P2)` from `Medium` to `Critical`, injecting a new fact into the KB and triggering automatic replanning.

### Streamlit Dashboard (`main_app.py`) — Minimal Effort, Maximum Clarity
Use 6 clean tabs or expandable panels in a single `main_app.py` file so the professor can watch every AI technique cooperate live:
1. **Sidebar:** Load Scenario 1, Add Custom Patient Form, and red **"Inject Dynamic Event"** buttons (`Disable ICU1`, `Add Critical P4`, `Deteriorate P2 Vitals`).
2. **Panel 1 (Block 1):** Current ER State table + raw symbolic predicates generated.
3. **Panel 2 (Block 3):** ML vs. DL predictions side-by-side (with probability bars & `P1` vital trend line chart).
4. **Panel 3 (Block 2):** Newly derived KB facts, Deduction Trace log, and Resolution Proof box for `RequiresICU(P1)?`.
5. **Panel 4 (Block 4):** Resource allocation table + UCS vs. $A^*$ benchmark comparison (cost, explored states, ms).
6. **Panel 5 (Block 5):** Numbered Action Plan with green `[VALID]` checkmarks and precondition verification trace.
7. **Panel 6 (Block 6):** Dynamic Replanning Diff view ("Previous Plan [OBSOLETE]" vs. "Adapted New Plan [ACTIVE]").

---

## 7. 4-Day Sprint Schedule (Nov 27 – Dec 1, 2026)

| Day | Worker 1 Tasks | Worker 2 Tasks | Joint Sync Checkpoint |
| :--- | :--- | :--- | :--- |
| **Day 1**<br>*Fri, Nov 27* | 1. Initialize Git repo + copy `shared/constants.py` & `shared/schemas.py`.<br>2. Build Block 1 (`environment_manager.py`, `predicate_converter.py`) & `scenario_static.json`.<br>3. Generate `tabular_patients.csv` and train/evaluate ML model (`ml_train.py`, `ml_predictor.py`). | 1. Pull repo + verify imports from `shared/`.<br>2. Generate `temporal_patients.npz` ($t_1 \dots t_5$) and train/evaluate PyTorch LSTM/GRU (`dl_train.py`, `dl_predictor.py`).<br>3. Export DL metrics + confusion matrix + loss curves to `report_assets/`. | **Evening Sync (15 min):** Verify both `MLRiskPredictor.predict(P1)` and `DLRiskPredictor.predict(P1)` return valid `Predicate` objects on the exact same `PatientData` instance! |
| **Day 2**<br>*Sat, Nov 28* | 1. Build Block 2: `unification.py`, `knowledge_base.py`, `deduction.py`.<br>2. Build `resolution.py` with full trace printing for `RequiresICU(P1)?`.<br>3. Build `reasoning_engine.py` outputting `ReasoningOutput` (including `requirements`).<br>4. Export ML confusion matrix & metrics to `report_assets/`. | 1. Build Block 4: `problem_formulation.py` & `search_algorithms.py` (UCS + $A^*$ + heuristic $h(n)$).<br>2. Build `benchmarks.py` and export UCS vs. $A^*$ charts to `report_assets/`.<br>3. Start Block 5: `action_schemas.py` with STRIPS preconditions & effects. | **Evening Sync (20 min):** Test handoff: pass Worker 1's `ReasoningOutput.requirements` directly into Worker 2's `ResourceAllocator.solve()`. Fix any edge-case mismatches immediately. |
| **Day 3**<br>*Sun, Nov 29* | 1. Finish any edge cases in Block 2 resolution traces.<br>2. Build the base Streamlit UI (`main_app.py`) input forms & display panels. | 1. Finish Block 5: `planner.py` + `validator.py` + unit tests verifying illegal plans are rejected.<br>2. Verify Block 4 -> Block 5 handoff end-to-end. | **Afternoon/Evening Joint Coding (Block 6):** Wire `block6_agent/intelligent_agent.py`, connect all 5 blocks inside `main_app.py`, and verify Scenario 1 (Static) + Scenario 2 (Dynamic Replanning) live! |
| **Day 4**<br>*Mon, Nov 30* | **Report Writing (Chapters 1, 2, 3-ML, 6-half):** Write environment representation, logical reasoning traces, ML evaluation/limitations, and screenshots of live UI. | **Report Writing (Chapters 3-DL, 4, 5, 6-half):** Write DL temporal justification/curves, Search UCS vs. $A^*$ analysis, Planning vs. Search distinction, and dynamic replanning trace. | **Evening Final Polish:** Merge report into one cohesive PDF, check disclaimer ("educational prototype only"), run full clean-machine test of `streamlit run main_app.py`, and prep the 6-member briefing sheet. |
| **Day 5**<br>*Tue, Dec 1* | **Final Review & Project Submission!** | **Final Review & Project Submission!** | Submit code + report before deadline. |

---

## 8. Final Report & 6-Member Presentation Checklist

To ensure the final report reads naturally as a well-coordinated 6-student team effort:

1. **Mirror the 6 Blocks in Report Chapters:**
   * **Introduction:** Project objective, educational simulation disclaimer, global architecture diagram showing how all 6 blocks cooperate.
   * **Chapter 1 (Member 1):** Environment modeling, entity-relationship design, predicate dictionary, state updates, structured input interface.
   * **Chapter 2 (Member 2):** Knowledge Base rules, unification algorithm, deduction trace example, formal resolution proof for `RequiresICU(P1)?`, ML/DL integration rules.
   * **Chapter 3 (Member 3):** ML vs. DL role comparison (snapshot vs. temporal evolution), dataset design, model justification, metrics tables, confusion matrices, and limitations (overfitting, class imbalance, data quality, uncertainty).
   * **Chapter 4 (Member 4):** State-space search formulation, cost function rationale, $A^*$ heuristic justification, UCS vs. $A^*$ experimental table & bar charts.
   * **Chapter 5 (Member 5):** Explicit distinction between Search and Planning, STRIPS action table (preconditions/effects), generated plan example, validation proof.
   * **Chapter 6 (Member 6):** Full agent loop architecture, Scenario 1 walkthrough (end-to-end trace screenshots), Scenario 2 walkthrough (dynamic shock & adaptive replanning), conclusion.
2. **Prevent Oral-Defense Surprises:** On the evening of Nov 30, send each of the other 4 teammates a 1-page cheat sheet summarizing "their" chapter's inputs, core algorithm, one concrete example using `P1`, and its output so everyone understands the system if questioned.