"""
Block 3 (Deep Learning Half): PyTorch LSTM architecture and inference wrapper
converting a patient's temporal vitals_history (t1..t5) into a symbolic
DL_Risk(patient_id, risk_level, probability) Predicate + details dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from shared.constants import (
    INT_TO_RISK,
    KEY_CONFIDENCE,
    KEY_PROBABILITIES,
    KEY_RISK_LEVEL,
    PRED_DL_RISK,
    RISK_LEVELS,
    VITAL_FEATURE_NAMES,
    VITALS_SEQUENCE_LENGTH,
)
from shared.schemas import PatientData, Predicate, VitalSnapshot

DEFAULT_DL_MODEL_PATH = (
    Path(__file__).resolve().parent / "saved_models" / "dl_model.pt"
)


class TemporalRiskLSTM(nn.Module):
    """
    Sequence-to-one LSTM classifier for 5-step physiological trajectories (t1..t5).
    Input shape: (batch_size, seq_len=5, input_size=5)
    Output shape: (batch_size, num_classes=4) logits over [Low, Medium, High, Critical].
    """

    def __init__(
        self,
        input_size: int = len(VITAL_FEATURE_NAMES),
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
        num_classes: int = len(RISK_LEVELS),
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.fc(self.dropout(last_hidden))


class DLRiskPredictor:
    """
    Loads the trained PyTorch TemporalRiskLSTM checkpoint and predicts patient risk
    from sequential vital sign trajectories (t1..t5).
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None) -> None:
        self.model_path = (
            Path(model_path) if model_path is not None else DEFAULT_DL_MODEL_PATH
        )
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained DL model not found at '{self.model_path}'. "
                "Run `python -m block3_ml_dl.dl_train` first."
            )

        checkpoint: Dict[str, Any] = torch.load(
            self.model_path, map_location="cpu", weights_only=False
        )
        self.input_size: int = int(checkpoint.get("input_size", len(VITAL_FEATURE_NAMES)))
        self.hidden_size: int = int(checkpoint.get("hidden_size", 32))
        self.num_layers: int = int(checkpoint.get("num_layers", 1))
        self.dropout: float = float(checkpoint.get("dropout", 0.2))
        self.num_classes: int = int(checkpoint.get("num_classes", len(RISK_LEVELS)))
        self.sequence_length: int = int(
            checkpoint.get("sequence_length", VITALS_SEQUENCE_LENGTH)
        )
        self.model_name: str = str(checkpoint.get("model_name", "LSTM"))

        self.scaler_mean: np.ndarray = np.asarray(
            checkpoint["scaler_mean"], dtype=np.float32
        )
        self.scaler_std: np.ndarray = np.asarray(
            checkpoint["scaler_std"], dtype=np.float32
        )
        # Guard against zero division in normalization
        self.scaler_std = np.where(self.scaler_std < 1e-6, 1.0, self.scaler_std)

        self.model = TemporalRiskLSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            num_classes=self.num_classes,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def extract_sequence(self, patient: PatientData) -> np.ndarray:
        """
        Build a (1, sequence_length, 5) float32 array from patient.vitals_history.
        Defensively pads short histories using the earliest available snapshot (or
        current_vitals) and keeps the most recent `sequence_length` steps.
        """
        history: List[VitalSnapshot] = list(patient.vitals_history)
        if not history:
            history = [patient.current_vitals]

        if len(history) < self.sequence_length:
            pad_count = self.sequence_length - len(history)
            history = [history[0]] * pad_count + history
        elif len(history) > self.sequence_length:
            history = history[-self.sequence_length :]

        seq = np.asarray(
            [snap.to_feature_list() for snap in history], dtype=np.float32
        )
        return seq[np.newaxis, :, :]

    def predict(self, patient: PatientData) -> Tuple[Predicate, Dict[str, Any]]:
        """
        Integration Point 2 (DL -> KB):
        Predict risk level for a patient from their sequential vital trajectory.

        Returns:
            (
                Predicate("DL_Risk", (patient_id, risk_level, prob_rounded_2dp)),
                {
                    KEY_RISK_LEVEL: str,
                    KEY_CONFIDENCE: float,
                    KEY_PROBABILITIES: {Low: float, Medium: float, High: float, Critical: float},
                    "model_name": str,
                }
            )
        """
        seq = self.extract_sequence(patient)
        seq_norm = (seq - self.scaler_mean) / self.scaler_std

        with torch.no_grad():
            logits = self.model(torch.from_numpy(seq_norm))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        prob_map: Dict[str, float] = {
            INT_TO_RISK[idx]: round(float(probs[idx]), 4)
            for idx in range(len(RISK_LEVELS))
        }

        best_label = max(RISK_LEVELS, key=lambda lvl: prob_map[lvl])
        best_prob = prob_map[best_label]

        predicate = Predicate(
            PRED_DL_RISK,
            (patient.patient_id, best_label, round(best_prob, 2)),
        )
        details: Dict[str, Any] = {
            KEY_RISK_LEVEL: best_label,
            KEY_CONFIDENCE: best_prob,
            KEY_PROBABILITIES: prob_map,
            "model_name": self.model_name,
        }
        return predicate, details
