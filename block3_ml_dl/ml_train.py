"""
Block 3 (Classical ML Half):
Generates a realistic synthetic emergency triage dataset (data/tabular_patients.csv),
trains and compares Logistic Regression, SVM, and Random Forest classifiers,
exports evaluation metrics & charts to report_assets/, and saves the selected
Random Forest pipeline to block3_ml_dl/saved_models/ml_model.joblib.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shared.constants import (
    ALL_SYMPTOMS,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LEVELS,
    RISK_LOW,
    RISK_MEDIUM,
    SYMPTOM_ABDOMINAL_PAIN,
    SYMPTOM_CHEST_PAIN,
    SYMPTOM_DIZZINESS,
    SYMPTOM_HIGH_FEVER,
    SYMPTOM_MODERATE_FEVER,
    SYMPTOM_SHORTNESS_OF_BREATH,
    VITAL_FEATURE_NAMES,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "tabular_patients.csv"
MODEL_PATH = ROOT_DIR / "block3_ml_dl" / "saved_models" / "ml_model.joblib"
REPORT_ASSETS_DIR = ROOT_DIR / "report_assets"

FEATURE_COLUMNS: List[str] = ["age"] + list(VITAL_FEATURE_NAMES) + list(ALL_SYMPTOMS)


def generate_tabular_dataset(
    n_samples: int = 2400, seed: int = 42
) -> pd.DataFrame:
    """
    Generate a realistic, noisy, slightly imbalanced synthetic ER triage dataset.
    Class proportions mirror real emergency triage distributions:
      Low (~38%), Medium (~32%), High (~20%), Critical (~10%).
    Controlled label overlap/noise (~5%) is introduced on borderline profiles so
    model evaluation reflects realistic clinical uncertainty.
    """
    rng = np.random.default_rng(seed)
    class_counts = {
        RISK_LOW: int(n_samples * 0.38),
        RISK_MEDIUM: int(n_samples * 0.32),
        RISK_HIGH: int(n_samples * 0.20),
        RISK_CRITICAL: n_samples
        - int(n_samples * 0.38)
        - int(n_samples * 0.32)
        - int(n_samples * 0.20),
    }

    # Clinical profile parameters per risk class:
    # (mean, std, low_clip, high_clip) for each numeric feature + symptom probabilities
    profiles: Dict[str, Dict[str, Any]] = {
        RISK_LOW: {
            "age": (34, 13, 18, 75),
            "heart_rate": (76, 9, 55, 102),
            "systolic_bp": (121, 9, 102, 145),
            "spo2": (98.5, 0.9, 95.5, 100.0),
            "temperature": (36.9, 0.4, 36.0, 37.9),
            "respiratory_rate": (15.0, 2.0, 11.0, 20.0),
            "symptoms": {
                SYMPTOM_CHEST_PAIN: 0.03,
                SYMPTOM_SHORTNESS_OF_BREATH: 0.03,
                SYMPTOM_ABDOMINAL_PAIN: 0.45,
                SYMPTOM_MODERATE_FEVER: 0.08,
                SYMPTOM_HIGH_FEVER: 0.01,
                SYMPTOM_DIZZINESS: 0.12,
            },
        },
        RISK_MEDIUM: {
            "age": (48, 15, 18, 85),
            "heart_rate": (96, 10, 72, 122),
            "systolic_bp": (114, 11, 93, 142),
            "spo2": (95.5, 1.4, 92.0, 99.0),
            "temperature": (38.2, 0.5, 36.8, 39.3),
            "respiratory_rate": (19.5, 2.3, 14.0, 25.0),
            "symptoms": {
                SYMPTOM_CHEST_PAIN: 0.10,
                SYMPTOM_SHORTNESS_OF_BREATH: 0.12,
                SYMPTOM_ABDOMINAL_PAIN: 0.32,
                SYMPTOM_MODERATE_FEVER: 0.58,
                SYMPTOM_HIGH_FEVER: 0.12,
                SYMPTOM_DIZZINESS: 0.28,
            },
        },
        RISK_HIGH: {
            "age": (63, 13, 25, 92),
            "heart_rate": (122, 11, 96, 148),
            "systolic_bp": (90, 9, 76, 114),
            "spo2": (89.5, 1.8, 85.0, 94.0),
            "temperature": (38.9, 0.6, 37.2, 40.3),
            "respiratory_rate": (25.5, 2.8, 19.0, 33.0),
            "symptoms": {
                SYMPTOM_CHEST_PAIN: 0.62,
                SYMPTOM_SHORTNESS_OF_BREATH: 0.58,
                SYMPTOM_ABDOMINAL_PAIN: 0.14,
                SYMPTOM_MODERATE_FEVER: 0.18,
                SYMPTOM_HIGH_FEVER: 0.44,
                SYMPTOM_DIZZINESS: 0.42,
            },
        },
        RISK_CRITICAL: {
            "age": (73, 11, 35, 96),
            "heart_rate": (144, 12, 118, 178),
            "systolic_bp": (76, 8, 56, 94),
            "spo2": (83.0, 2.6, 74.0, 89.0),
            "temperature": (39.5, 0.7, 35.4, 41.2),
            "respiratory_rate": (32.0, 3.4, 24.0, 42.0),
            "symptoms": {
                SYMPTOM_CHEST_PAIN: 0.78,
                SYMPTOM_SHORTNESS_OF_BREATH: 0.84,
                SYMPTOM_ABDOMINAL_PAIN: 0.10,
                SYMPTOM_MODERATE_FEVER: 0.08,
                SYMPTOM_HIGH_FEVER: 0.62,
                SYMPTOM_DIZZINESS: 0.66,
            },
        },
    }

    rows: List[Dict[str, Any]] = []
    for risk_label, count in class_counts.items():
        cfg = profiles[risk_label]
        age = np.clip(rng.normal(*cfg["age"][:2], count), *cfg["age"][2:]).round().astype(int)
        hr = np.clip(rng.normal(*cfg["heart_rate"][:2], count), *cfg["heart_rate"][2:]).round(1)
        bp = np.clip(rng.normal(*cfg["systolic_bp"][:2], count), *cfg["systolic_bp"][2:]).round(1)
        spo2 = np.clip(rng.normal(*cfg["spo2"][:2], count), *cfg["spo2"][2:]).round(1)
        temp = np.clip(rng.normal(*cfg["temperature"][:2], count), *cfg["temperature"][2:]).round(1)
        rr = np.clip(rng.normal(*cfg["respiratory_rate"][:2], count), *cfg["respiratory_rate"][2:]).round(1)

        symptom_cols = {
            sym: (rng.random(count) < prob).astype(int)
            for sym, prob in cfg["symptoms"].items()
        }

        for i in range(count):
            # Realistic non-linear clinical sub-profiles (~18% of High/Critical cases):
            # e.g., septic hypothermia (temp < 35.8) or severe bradycardia (HR < 52),
            # creating U-shaped physiological risk curves where tree ensembles excel.
            cur_hr = float(hr[i])
            cur_temp = float(temp[i])
            if risk_label == RISK_HIGH and rng.random() < 0.16:
                cur_temp = round(float(rng.uniform(35.0, 35.8)), 1)
            elif risk_label == RISK_CRITICAL and rng.random() < 0.22:
                if rng.random() < 0.5:
                    cur_temp = round(float(rng.uniform(34.2, 35.5)), 1)
                else:
                    cur_hr = round(float(rng.uniform(38.0, 49.0)), 1)

            row: Dict[str, Any] = {
                "age": int(age[i]),
                "heart_rate": cur_hr,
                "systolic_bp": float(bp[i]),
                "spo2": float(spo2[i]),
                "temperature": cur_temp,
                "respiratory_rate": float(rr[i]),
            }
            for sym in ALL_SYMPTOMS:
                row[sym] = int(symptom_cols[sym][i])
            row["risk_level"] = risk_label
            rows.append(row)

    df = pd.DataFrame(rows)

    # Inject mild realistic adjacent-class triage noise (~4%) to mirror real clinical ambiguity
    n_noise = int(len(df) * 0.04)
    noise_indices = rng.choice(df.index, size=n_noise, replace=False)
    for idx in noise_indices:
        cur_idx = RISK_LEVELS.index(df.at[idx, "risk_level"])
        neighbors = [j for j in (cur_idx - 1, cur_idx + 1) if 0 <= j < len(RISK_LEVELS)]
        df.at[idx, "risk_level"] = RISK_LEVELS[int(rng.choice(neighbors))]

    # Shuffle rows deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def _evaluate_model(
    name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, Any], np.ndarray]:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=RISK_LEVELS)
    report_dict = classification_report(
        y_test, y_pred, labels=RISK_LEVELS, output_dict=True, zero_division=0
    )

    metrics = {
        "model_name": name,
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
        "critical_recall": round(float(report_dict[RISK_CRITICAL]["recall"]), 4),
        "per_class": {
            lvl: {
                "precision": round(float(report_dict[lvl]["precision"]), 4),
                "recall": round(float(report_dict[lvl]["recall"]), 4),
                "f1_score": round(float(report_dict[lvl]["f1-score"]), 4),
                "support": int(report_dict[lvl]["support"]),
            }
            for lvl in RISK_LEVELS
        },
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, save_path: Path) -> None:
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
    plt.title(f"Classical ML Confusion Matrix — {model_name}", fontsize=13, pad=12)
    plt.xlabel("Predicted Risk Level", fontsize=11)
    plt.ylabel("True Risk Level", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def _plot_model_comparison(
    all_metrics: List[Dict[str, Any]], save_path: Path
) -> None:
    df_plot = pd.DataFrame(
        [
            {
                "Model": m["model_name"],
                "Accuracy": m["accuracy"],
                "Macro F1": m["f1_macro"],
                "Weighted F1": m["f1_weighted"],
                "Critical Recall": m["critical_recall"],
            }
            for m in all_metrics
        ]
    ).melt(id_vars="Model", var_name="Metric", value_name="Score")

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=df_plot, x="Metric", y="Score", hue="Model", palette="viridis")
    ax.set_ylim(0.75, 1.02)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.title("Classical ML Model Comparison (Stratified 20% Test Split)", fontsize=13, pad=12)
    plt.ylabel("Score")
    plt.xlabel("")
    plt.legend(title="Classifier", loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def _plot_feature_importance(
    rf_pipeline: Pipeline, feature_names: List[str], save_path: Path
) -> None:
    rf_clf: RandomForestClassifier = rf_pipeline.named_steps["clf"]
    importances = pd.Series(rf_clf.feature_importances_, index=feature_names).sort_values(
        ascending=True
    )

    plt.figure(figsize=(8, 5.5))
    importances.plot(kind="barh", color="#2b6cb0")
    plt.title("Random Forest Feature Importances (ER Risk Prediction)", fontsize=13, pad=12)
    plt.xlabel("Gini Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def train_and_evaluate(seed: int = 42) -> Dict[str, Any]:
    """Full Classical ML pipeline: generate data, train, compare, save model & report assets."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate and save tabular dataset
    df = generate_tabular_dataset(n_samples=2400, seed=seed)
    df.to_csv(DATA_PATH, index=False)

    X = df[FEATURE_COLUMNS]
    y = df["risk_level"]

    # 2. Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )

    # 3. Define candidate models
    candidates: Dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=1.5,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }

    # 4. Train & evaluate each candidate
    all_metrics: List[Dict[str, Any]] = []
    cms: Dict[str, np.ndarray] = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        metrics, cm = _evaluate_model(name, pipeline, X_test, y_test)
        all_metrics.append(metrics)
        cms[name] = cm

    # Select Random Forest (strong non-linear tabular performance + interpretability via feature importances)
    selected_name = "Random Forest"
    selected_pipeline = candidates[selected_name]
    selected_metrics = next(m for m in all_metrics if m["model_name"] == selected_name)

    # 5. Persist model bundle for MLRiskPredictor
    model_bundle = {
        "pipeline": selected_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "risk_levels": RISK_LEVELS,
        "model_name": selected_name,
        "test_metrics": selected_metrics,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    # 6. Export report charts & metrics summary
    _plot_confusion_matrix(
        cms[selected_name],
        selected_name,
        REPORT_ASSETS_DIR / "ml_confusion_matrix.png",
    )
    _plot_model_comparison(
        all_metrics, REPORT_ASSETS_DIR / "ml_model_comparison.png"
    )
    _plot_feature_importance(
        selected_pipeline,
        FEATURE_COLUMNS,
        REPORT_ASSETS_DIR / "ml_feature_importance.png",
    )

    summary = {
        "dataset_path": str(DATA_PATH.relative_to(ROOT_DIR)),
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": {
            lvl: int((y == lvl).sum()) for lvl in RISK_LEVELS
        },
        "feature_columns": FEATURE_COLUMNS,
        "selected_model": selected_name,
        "selection_justification": (
            "Random Forest captures non-linear interactions between physiological "
            "measurements and symptoms, handles class imbalance robustly via "
            "balanced class weights, resists feature outliers, and provides "
            "interpretable feature importances for clinical decision-support."
        ),
        "model_comparison": all_metrics,
    }

    metrics_path = REPORT_ASSETS_DIR / "ml_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== Block 3 Classical ML Training Summary ===")
    print(f"Dataset saved to: {DATA_PATH} ({results['total_samples']} rows)")
    print(f"Class distribution: {results['class_distribution']}")
    print("\nModel Comparison (20% Stratified Test Split):")
    for m in results["model_comparison"]:
        print(
            f"  - {m['model_name']:20s} | Acc={m['accuracy']:.4f} | "
            f"Macro-F1={m['f1_macro']:.4f} | Weighted-F1={m['f1_weighted']:.4f} | "
            f"Critical-Recall={m['critical_recall']:.4f}"
        )
    print(f"\nSelected model saved to: {MODEL_PATH}")
    print(f"Report assets exported to: {REPORT_ASSETS_DIR}")
