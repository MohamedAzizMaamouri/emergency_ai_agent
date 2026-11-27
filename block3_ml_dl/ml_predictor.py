"""
Block 3 (Classical ML Half): Inference wrapper converting a PatientData snapshot
into an ML_Risk(patient_id, risk_level, probability) symbolic Predicate + details dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import pandas as pd

from shared.constants import (
    ALL_SYMPTOMS,
    KEY_CONFIDENCE,
    KEY_PROBABILITIES,
    KEY_RISK_LEVEL,
    PRED_ML_RISK,
    RISK_LEVELS,
    VITAL_FEATURE_NAMES,
)
from shared.schemas import PatientData, Predicate

DEFAULT_ML_MODEL_PATH = (
    Path(__file__).resolve().parent / "saved_models" / "ml_model.joblib"
)


class MLRiskPredictor:
    """
    Loads the trained classical ML pipeline and predicts patient risk from
    static structured characteristics (age, current_vitals, symptoms).
    """

    def __init__(
        self, model_path: Optional[Union[str, Path]] = None
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_ML_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained ML model not found at '{self.model_path}'. "
                "Run `python -m block3_ml_dl.ml_train` first."
            )

        bundle: Dict[str, Any] = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.feature_columns: List[str] = list(
            bundle.get(
                "feature_columns",
                ["age"] + list(VITAL_FEATURE_NAMES) + list(ALL_SYMPTOMS),
            )
        )
        self.model_name: str = str(bundle.get("model_name", "Random Forest"))

    def extract_features(self, patient: PatientData) -> pd.DataFrame:
        """Build a 1-row DataFrame matching the exact training feature schema."""
        vitals = patient.current_vitals
        symptom_set = set(patient.symptoms)

        row: Dict[str, Any] = {
            "age": int(patient.age),
            "heart_rate": float(vitals.heart_rate),
            "systolic_bp": float(vitals.systolic_bp),
            "spo2": float(vitals.spo2),
            "temperature": float(vitals.temperature),
            "respiratory_rate": float(vitals.respiratory_rate),
        }
        for sym in ALL_SYMPTOMS:
            row[sym] = 1 if sym in symptom_set else 0

        return pd.DataFrame([[row[col] for col in self.feature_columns]], columns=self.feature_columns)

    def predict(self, patient: PatientData) -> Tuple[Predicate, Dict[str, Any]]:
        """
        Integration Point 2 (ML -> KB):
        Predict risk level for a patient from their static structured profile.

        Returns:
            (
                Predicate("ML_Risk", (patient_id, risk_level, prob_rounded_2dp)),
                {
                    KEY_RISK_LEVEL: str,
                    KEY_CONFIDENCE: float,
                    KEY_PROBABILITIES: {Low: float, Medium: float, High: float, Critical: float},
                    "model_name": str,
                }
            )
        """
        X_row = self.extract_features(patient)
        probs = self.pipeline.predict_proba(X_row)[0]
        classes = list(self.pipeline.classes_)

        prob_map: Dict[str, float] = {
            lvl: round(float(probs[classes.index(lvl)]), 4) if lvl in classes else 0.0
            for lvl in RISK_LEVELS
        }

        best_label = max(RISK_LEVELS, key=lambda lvl: prob_map[lvl])
        best_prob = prob_map[best_label]

        predicate = Predicate(
            PRED_ML_RISK,
            (patient.patient_id, best_label, round(best_prob, 2)),
        )
        details: Dict[str, Any] = {
            KEY_RISK_LEVEL: best_label,
            KEY_CONFIDENCE: best_prob,
            KEY_PROBABILITIES: prob_map,
            "model_name": self.model_name,
        }
        return predicate, details
