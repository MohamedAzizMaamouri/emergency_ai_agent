"""
Block 3 (Deep Learning Half):
Generates a realistic synthetic temporal vital-sign dataset (data/temporal_patients.npz)
with shape X=(N, 5, 5), y=(N,) explicitly capturing temporal evolution patterns
(deteriorating critical, rapidly worsening high, recovering/stabilizing, and stable),
trains a PyTorch LSTM classifier, exports training curves, confusion matrix, and
metrics to report_assets/, and saves the trained checkpoint to
block3_ml_dl/saved_models/dl_model.pt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from block3_ml_dl.dl_predictor import TemporalRiskLSTM
from shared.constants import (
    INT_TO_RISK,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LEVELS,
    RISK_LOW,
    RISK_MEDIUM,
    RISK_TO_INT,
    VITAL_FEATURE_NAMES,
    VITALS_SEQUENCE_LENGTH,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "temporal_patients.npz"
MODEL_PATH = ROOT_DIR / "block3_ml_dl" / "saved_models" / "dl_model.pt"
REPORT_ASSETS_DIR = ROOT_DIR / "report_assets"

# Physiological bounds for [heart_rate, systolic_bp, spo2, temperature, respiratory_rate]
FEATURE_BOUNDS = np.array(
    [
        [40.0, 185.0],   # heart_rate (bpm)
        [55.0, 165.0],   # systolic_bp (mmHg)
        [72.0, 100.0],   # spo2 (%)
        [35.0, 41.5],    # temperature (C)
        [10.0, 44.0],    # respiratory_rate (breaths/min)
    ],
    dtype=np.float32,
)

STEP_NOISE_STD = np.array([1.8, 2.0, 0.45, 0.08, 0.7], dtype=np.float32)


def _sample_trajectory(
    rng: np.random.Generator,
    start_mean: np.ndarray,
    start_std: np.ndarray,
    end_mean: np.ndarray,
    end_std: np.ndarray,
    seq_len: int = VITALS_SEQUENCE_LENGTH,
) -> np.ndarray:
    """Interpolate smoothly between sampled start and end vitals with step jitter."""
    start = rng.normal(start_mean, start_std)
    end = rng.normal(end_mean, end_std)
    alphas = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)[:, np.newaxis]
    # Slight non-linear acceleration/deceleration curve
    curve_power = float(rng.uniform(0.8, 1.25))
    weights = np.power(alphas, curve_power)
    traj = start * (1.0 - weights) + end * weights
    traj += rng.normal(0.0, STEP_NOISE_STD, size=traj.shape)
    for f_idx in range(traj.shape[1]):
        traj[:, f_idx] = np.clip(
            traj[:, f_idx], FEATURE_BOUNDS[f_idx, 0], FEATURE_BOUNDS[f_idx, 1]
        )
    return traj.astype(np.float32)


def generate_temporal_dataset(
    n_samples: int = 2600, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate sequential vital-sign trajectories X of shape (N, 5, 5) and integer
    labels y in {0: Low, 1: Medium, 2: High, 3: Critical}.

    Explicitly includes temporal patterns that distinguish DL from static ML:
      - Critical (3): Deteriorating from borderline to critical (like P1/P4/P2-ShockB)
        AND sustained severe instability.
      - High (2): Rapidly worsening moderate->high trajectories AND sustained high risk.
      - Medium (1): Stable moderate fever/elevated vitals (like P2) AND
        recovering trajectories that started elevated at t1 but stabilized by t5.
      - Low (0): Stable healthy/mild vitals (like P3) AND mild-to-normal recovery.
    """
    rng = np.random.default_rng(seed)

    # Mild realistic class imbalance mirroring ER triage
    counts = {
        RISK_LOW: int(n_samples * 0.32),
        RISK_MEDIUM: int(n_samples * 0.28),
        RISK_HIGH: int(n_samples * 0.22),
        RISK_CRITICAL: n_samples
        - int(n_samples * 0.32)
        - int(n_samples * 0.28)
        - int(n_samples * 0.22),
    }

    sequences: List[np.ndarray] = []
    labels: List[int] = []

    # Feature order: [heart_rate, systolic_bp, spo2, temperature, respiratory_rate]
    # 1. LOW RISK
    for _ in range(counts[RISK_LOW]):
        if rng.random() < 0.78:
            # Stable normal/mild vitals (e.g., P3)
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([78.0, 121.0, 98.6, 36.9, 15.0]),
                start_std=np.array([7.0, 7.0, 0.8, 0.3, 1.5]),
                end_mean=np.array([79.0, 121.0, 98.6, 36.9, 15.2]),
                end_std=np.array([7.0, 7.0, 0.8, 0.3, 1.5]),
            )
        else:
            # Mildly elevated at t1, recovering to completely normal by t5
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([96.0, 113.0, 96.2, 37.9, 19.0]),
                start_std=np.array([6.0, 6.0, 0.9, 0.3, 1.5]),
                end_mean=np.array([78.0, 122.0, 98.7, 36.9, 15.0]),
                end_std=np.array([6.0, 6.0, 0.7, 0.3, 1.4]),
            )
        sequences.append(traj)
        labels.append(RISK_TO_INT[RISK_LOW])

    # 2. MEDIUM RISK
    for _ in range(counts[RISK_MEDIUM]):
        if rng.random() < 0.65:
            # Stable moderate fever / mild tachycardia (e.g., P2)
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([94.0, 117.0, 96.2, 38.2, 18.8]),
                start_std=np.array([7.0, 7.0, 1.0, 0.35, 1.6]),
                end_mean=np.array([95.0, 116.0, 95.8, 38.3, 19.2]),
                end_std=np.array([7.0, 7.0, 1.0, 0.35, 1.6]),
            )
        else:
            # Recovering from high-borderline at t1 down to stable medium by t5
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([116.0, 98.0, 92.2, 38.9, 24.0]),
                start_std=np.array([7.0, 6.0, 1.1, 0.4, 1.8]),
                end_mean=np.array([94.0, 116.0, 96.0, 38.0, 18.5]),
                end_std=np.array([6.0, 6.0, 1.0, 0.35, 1.5]),
            )
        sequences.append(traj)
        labels.append(RISK_TO_INT[RISK_MEDIUM])

    # 3. HIGH RISK
    for _ in range(counts[RISK_HIGH]):
        if rng.random() < 0.55:
            # Rapidly worsening from medium-borderline to high (not yet crashing to Critical)
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([96.0, 114.0, 95.5, 38.1, 19.5]),
                start_std=np.array([6.0, 6.0, 1.0, 0.35, 1.5]),
                end_mean=np.array([118.0, 96.0, 91.5, 38.8, 24.5]),
                end_std=np.array([6.5, 5.5, 1.0, 0.4, 1.8]),
            )
        else:
            # Sustained high risk without steep terminal crash
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([116.0, 97.0, 91.8, 38.7, 23.5]),
                start_std=np.array([7.0, 6.0, 1.1, 0.4, 1.8]),
                end_mean=np.array([120.0, 95.0, 91.2, 38.9, 24.5]),
                end_std=np.array([7.0, 5.5, 1.1, 0.4, 1.8]),
            )
        sequences.append(traj)
        labels.append(RISK_TO_INT[RISK_HIGH])

    # 4. CRITICAL RISK
    for _ in range(counts[RISK_CRITICAL]):
        r = rng.random()
        if r < 0.70:
            # Classic deteriorating critical pattern (P1, P4, P2 after Shock B):
            # Starts borderline/moderate at t1 and worsens sharply by t5
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([103.0, 111.0, 95.0, 38.3, 20.5]),
                start_std=np.array([7.5, 6.5, 1.2, 0.35, 1.8]),
                end_mean=np.array([136.0, 82.0, 86.5, 39.2, 29.0]),
                end_std=np.array([8.0, 5.5, 1.8, 0.45, 2.3]),
            )
        else:
            # Sustained critical hemodynamic/respiratory failure
            traj = _sample_trajectory(
                rng,
                start_mean=np.array([130.0, 86.0, 88.0, 39.1, 27.5]),
                start_std=np.array([8.0, 6.0, 1.8, 0.45, 2.2]),
                end_mean=np.array([144.0, 78.0, 84.0, 39.5, 31.5]),
                end_std=np.array([8.5, 6.0, 2.0, 0.5, 2.5]),
            )
        sequences.append(traj)
        labels.append(RISK_TO_INT[RISK_CRITICAL])

    X = np.stack(sequences, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    # Inject mild realistic adjacent-class triage noise (~3%) to reflect clinical ambiguity
    n_noise = int(len(y) * 0.03)
    noise_indices = rng.choice(len(y), size=n_noise, replace=False)
    for idx in noise_indices:
        cur = int(y[idx])
        neighbors = [j for j in (cur - 1, cur + 1) if 0 <= j < len(RISK_LEVELS)]
        y[idx] = int(rng.choice(neighbors))

    # Deterministic shuffle
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _plot_training_curves(
    history: Dict[str, List[float]], save_path: Path
) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2, color="#2b6cb0")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2, color="#dd6b20")
    axes[0].set_title("LSTM Training vs. Validation Loss", fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2, color="#2b6cb0")
    axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy", linewidth=2, color="#2f855a")
    axes[1].set_title("LSTM Training vs. Validation Accuracy", fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def _plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=RISK_LEVELS,
        yticklabels=RISK_LEVELS,
        cbar=True,
    )
    plt.title("Deep Learning (LSTM) Confusion Matrix — Temporal Risk", fontsize=13, pad=12)
    plt.xlabel("Predicted Risk Level", fontsize=11)
    plt.ylabel("True Risk Level", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def train_and_evaluate(
    n_samples: int = 2600,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_size: int = 32,
    dropout: float = 0.2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Full Deep Learning pipeline: generate temporal data, train LSTM, evaluate, save checkpoint & plots."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate and save sequential dataset
    X, y = generate_temporal_dataset(n_samples=n_samples, seed=seed)
    np.savez_compressed(
        DATA_PATH,
        X=X,
        y=y,
        feature_names=np.array(VITAL_FEATURE_NAMES),
        risk_levels=np.array(RISK_LEVELS),
    )

    # 2. Stratified 70% train / 15% validation / 15% test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.15 / 0.85,
        random_state=seed,
        stratify=y_train_val,
    )

    # 3. Fit normalization strictly on training split
    scaler_mean = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    scaler_std = X_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)

    X_train_n = (X_train - scaler_mean) / scaler_std
    X_val_n = (X_val - scaler_mean) / scaler_std
    X_test_n = (X_test - scaler_mean) / scaler_std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_X_t = torch.from_numpy(X_val_n)
    val_y_t = torch.from_numpy(y_val)
    test_X_t = torch.from_numpy(X_test_n)

    # 4. Balanced class weights for CrossEntropyLoss
    class_counts = np.bincount(y_train, minlength=len(RISK_LEVELS)).astype(np.float32)
    class_weights = len(y_train) / (len(RISK_LEVELS) * np.maximum(class_counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))

    model = TemporalRiskLSTM(
        input_size=len(VITAL_FEATURE_NAMES),
        hidden_size=hidden_size,
        num_layers=1,
        dropout=dropout,
        num_classes=len(RISK_LEVELS),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_state_dict: Dict[str, torch.Tensor] = {}
    best_epoch = 1

    # 5. Training loop with best-validation-loss checkpointing
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(by)
            preds = logits.argmax(dim=-1)
            correct += int((preds == by).sum().item())
            total += len(by)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_X_t)
            val_loss = float(criterion(val_logits, val_y_t).item())
            val_preds = val_logits.argmax(dim=-1)
            val_acc = float((val_preds == val_y_t).float().mean().item())

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    # 6. Evaluate best checkpoint on untouched test split
    model.load_state_dict(best_state_dict)
    model.eval()
    with torch.no_grad():
        test_logits = model(test_X_t)
        y_pred = test_logits.argmax(dim=-1).cpu().numpy()

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(RISK_LEVELS))))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(RISK_LEVELS))),
        target_names=RISK_LEVELS,
        output_dict=True,
        zero_division=0,
    )

    test_metrics: Dict[str, Any] = {
        "model_name": "TemporalRiskLSTM",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "critical_recall": round(float(report[RISK_CRITICAL]["recall"]), 4),
        "per_class": {
            lvl: {
                "precision": round(float(report[lvl]["precision"]), 4),
                "recall": round(float(report[lvl]["recall"]), 4),
                "f1_score": round(float(report[lvl]["f1-score"]), 4),
                "support": int(report[lvl]["support"]),
            }
            for lvl in RISK_LEVELS
        },
        "confusion_matrix": cm.tolist(),
    }

    # 7. Save model checkpoint + scaler parameters
    checkpoint = {
        "model_name": "TemporalRiskLSTM",
        "model_state_dict": best_state_dict,
        "input_size": len(VITAL_FEATURE_NAMES),
        "hidden_size": hidden_size,
        "num_layers": 1,
        "dropout": dropout,
        "num_classes": len(RISK_LEVELS),
        "sequence_length": VITALS_SEQUENCE_LENGTH,
        "feature_names": list(VITAL_FEATURE_NAMES),
        "risk_levels": list(RISK_LEVELS),
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "best_epoch": best_epoch,
        "test_metrics": test_metrics,
    }
    torch.save(checkpoint, MODEL_PATH)

    # 8. Export report plots & JSON metrics
    _plot_training_curves(history, REPORT_ASSETS_DIR / "dl_training_curves.png")
    _plot_confusion_matrix(cm, REPORT_ASSETS_DIR / "dl_confusion_matrix.png")

    summary: Dict[str, Any] = {
        "dataset_path": str(DATA_PATH.relative_to(ROOT_DIR)),
        "dataset_shape": list(X.shape),
        "total_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "class_distribution": {
            INT_TO_RISK[idx]: int((y == idx).sum()) for idx in range(len(RISK_LEVELS))
        },
        "feature_names": list(VITAL_FEATURE_NAMES),
        "sequence_length": VITALS_SEQUENCE_LENGTH,
        "architecture": {
            "type": "LSTM",
            "input_size": len(VITAL_FEATURE_NAMES),
            "hidden_size": hidden_size,
            "num_layers": 1,
            "dropout": dropout,
            "num_classes": len(RISK_LEVELS),
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "batch_size": batch_size,
            "learning_rate": lr,
        },
        "role_justification": (
            "Whereas classical ML evaluates a single static patient snapshot, "
            "the LSTM captures temporal trends across t1..t5 (such as progressive "
            "tachycardia, falling systolic BP, and declining SpO2) to detect rapid "
            "deterioration versus stabilizing/recovering trajectories."
        ),
        "test_metrics": test_metrics,
        "training_history": history,
    }

    metrics_path = REPORT_ASSETS_DIR / "dl_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    tm = results["test_metrics"]
    print("=== Block 3 Deep Learning (LSTM) Training Summary ===")
    print(f"Dataset saved to: {DATA_PATH} | shape={tuple(results['dataset_shape'])}")
    print(f"Class distribution: {results['class_distribution']}")
    print(
        f"Best Epoch: {results['architecture']['best_epoch']}/{results['architecture']['epochs']} "
        f"(Val Loss={results['architecture']['best_val_loss']:.4f})"
    )
    print(
        f"Test Metrics | Acc={tm['accuracy']:.4f} | Macro-F1={tm['f1_macro']:.4f} | "
        f"Weighted-F1={tm['f1_weighted']:.4f} | Critical-Recall={tm['critical_recall']:.4f}"
    )
    print(f"Checkpoint saved to: {MODEL_PATH}")
    print(f"Report assets exported to: {REPORT_ASSETS_DIR}")
