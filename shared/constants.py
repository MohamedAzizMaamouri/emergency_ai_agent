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
PRED_REQ_NURSE = "RequiresNurse"                        # RequiresNurse(p_id)

# Block 5 Planning State Predicates
PRED_DOC_ASSIGNED = "DoctorAssigned"                    # DoctorAssigned(p_id, d_id)
PRED_NURSE_ASSIGNED = "NurseAssigned"                   # NurseAssigned(p_id, n_id)
PRED_BED_RESERVED = "BedReserved"                       # BedReserved(p_id, b_id)
PRED_EVAL_DONE = "UrgentEvaluationDone"                 # UrgentEvaluationDone(p_id)
PRED_TRANSFERRED = "PatientTransferred"                 # PatientTransferred(p_id, b_id)
PRED_MONITORING = "MonitoringStarted"                   # MonitoringStarted(p_id)
PRED_REEVAL_DONE = "FollowUpEvaluationDone"             # FollowUpEvaluationDone(p_id)
