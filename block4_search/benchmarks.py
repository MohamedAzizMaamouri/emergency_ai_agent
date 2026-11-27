"""
Block 4: UCS vs. A* Benchmark Suite.

Compares Uniform Cost Search (UCS) and A* across 3 problem sizes (3, 5, and 7 patients)
on explored states, execution time (ms), optimal total cost, and allocation quality.
Exports:
  - report_assets/search_ucs_vs_astar.png
  - report_assets/search_benchmarks.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from block4_search.search_algorithms import ResourceAllocator
from shared.constants import (
    ALGO_ASTAR,
    ALGO_UCS,
    BED_EMERGENCY,
    BED_EXAM,
    BED_ICU,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    SPEC_CARDIOLOGY,
    SPEC_EMERGENCY,
    SPEC_GENERAL,
)
from shared.schemas import (
    BedData,
    DoctorData,
    EnvironmentState,
    NurseData,
    PatientRequirement,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORT_ASSETS_DIR = ROOT_DIR / "report_assets"


def _build_benchmark_case(
    size: int,
) -> Tuple[str, EnvironmentState, Dict[str, PatientRequirement]]:
    """Construct realistic ER resource-allocation scenarios of 3, 5, and 7 patients."""
    if size == 3:
        env = EnvironmentState(
            doctors={
                "D1": DoctorData("D1", SPEC_CARDIOLOGY, True),
                "D2": DoctorData("D2", SPEC_GENERAL, True),
            },
            nurses={
                "N1": NurseData("N1", True),
                "N2": NurseData("N2", True),
            },
            beds={
                "ICU1": BedData("ICU1", BED_ICU, True),
                "EB1": BedData("EB1", BED_EMERGENCY, True),
                "EB2": BedData("EB2", BED_EMERGENCY, True),
                "EX1": BedData("EX1", BED_EXAM, True),
            },
        )
        reqs = {
            "P1": PatientRequirement("P1", RISK_CRITICAL, BED_ICU, SPEC_CARDIOLOGY, True, True),
            "P2": PatientRequirement("P2", RISK_MEDIUM, BED_EMERGENCY, None, False, True),
            "P3": PatientRequirement("P3", RISK_LOW, BED_EXAM, None, False, False),
        }
        return "Small (3 Patients)", env, reqs

    if size == 5:
        env = EnvironmentState(
            doctors={
                "D1": DoctorData("D1", SPEC_CARDIOLOGY, True),
                "D2": DoctorData("D2", SPEC_EMERGENCY, True),
                "D3": DoctorData("D3", SPEC_GENERAL, True),
                "D4": DoctorData("D4", SPEC_GENERAL, True),
            },
            nurses={
                "N1": NurseData("N1", True),
                "N2": NurseData("N2", True),
                "N3": NurseData("N3", True),
            },
            beds={
                "ICU1": BedData("ICU1", BED_ICU, True),
                "EB1": BedData("EB1", BED_EMERGENCY, True),
                "EB2": BedData("EB2", BED_EMERGENCY, True),
                "EX1": BedData("EX1", BED_EXAM, True),
                "EX2": BedData("EX2", BED_EXAM, True),
            },
        )
        reqs = {
            "P1": PatientRequirement("P1", RISK_CRITICAL, BED_ICU, SPEC_CARDIOLOGY, True, True),
            "P2": PatientRequirement("P2", RISK_CRITICAL, BED_ICU, SPEC_CARDIOLOGY, True, True),
            "P3": PatientRequirement("P3", RISK_HIGH, BED_EMERGENCY, SPEC_EMERGENCY, True, True),
            "P4": PatientRequirement("P4", RISK_MEDIUM, BED_EMERGENCY, None, False, True),
            "P5": PatientRequirement("P5", RISK_LOW, BED_EXAM, None, False, False),
        }
        return "Medium (5 Patients)", env, reqs

    # size == 7
    env = EnvironmentState(
        doctors={
            "D1": DoctorData("D1", SPEC_CARDIOLOGY, True),
            "D2": DoctorData("D2", SPEC_EMERGENCY, True),
            "D3": DoctorData("D3", SPEC_GENERAL, True),
            "D4": DoctorData("D4", SPEC_GENERAL, True),
            "D5": DoctorData("D5", SPEC_GENERAL, True),
        },
        nurses={
            "N1": NurseData("N1", True),
            "N2": NurseData("N2", True),
            "N3": NurseData("N3", True),
            "N4": NurseData("N4", True),
        },
        beds={
            "ICU1": BedData("ICU1", BED_ICU, True),
            "ICU2": BedData("ICU2", BED_ICU, True),
            "EB1": BedData("EB1", BED_EMERGENCY, True),
            "EB2": BedData("EB2", BED_EMERGENCY, True),
            "EB3": BedData("EB3", BED_EMERGENCY, True),
            "EX1": BedData("EX1", BED_EXAM, True),
            "EX2": BedData("EX2", BED_EXAM, True),
        },
    )
    reqs = {
        "P1": PatientRequirement("P1", RISK_CRITICAL, BED_ICU, SPEC_CARDIOLOGY, True, True),
        "P2": PatientRequirement("P2", RISK_CRITICAL, BED_ICU, SPEC_CARDIOLOGY, True, True),
        "P3": PatientRequirement("P3", RISK_HIGH, BED_EMERGENCY, SPEC_EMERGENCY, True, True),
        "P4": PatientRequirement("P4", RISK_HIGH, BED_EMERGENCY, None, True, True),
        "P5": PatientRequirement("P5", RISK_MEDIUM, BED_EMERGENCY, None, False, True),
        "P6": PatientRequirement("P6", RISK_LOW, BED_EXAM, None, False, False),
        "P7": PatientRequirement("P7", RISK_LOW, BED_EXAM, None, False, False),
    }
    return "Large (7 Patients)", env, reqs


def _plot_benchmarks(records: List[Dict[str, Any]], save_path: Path) -> None:
    labels = [r["scenario"] for r in records]
    x = np.arange(len(labels))
    width = 0.34

    ucs_states = [r["ucs"]["explored_states"] for r in records]
    astar_states = [r["astar"]["explored_states"] for r in records]
    ucs_ms = [r["ucs"]["execution_time_ms"] for r in records]
    astar_ms = [r["astar"]["execution_time_ms"] for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Subplot 1: Explored States
    b1 = axes[0].bar(x - width / 2, ucs_states, width, label="UCS", color="#c53030")
    b2 = axes[0].bar(x + width / 2, astar_states, width, label="A* (Admissible h)", color="#2b6cb0")
    axes[0].set_title("Explored States: UCS vs. A*", fontsize=12.5, pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Explored States")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].bar_label(b1, padding=2, fontsize=9)
    axes[0].bar_label(b2, padding=2, fontsize=9)

    # Subplot 2: Execution Time (ms)
    b3 = axes[1].bar(x - width / 2, ucs_ms, width, label="UCS", color="#c53030")
    b4 = axes[1].bar(x + width / 2, astar_ms, width, label="A* (Admissible h)", color="#2b6cb0")
    axes[1].set_title("Execution Time (ms): UCS vs. A*", fontsize=12.5, pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Execution Time (ms)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].bar_label(b3, fmt="%.2f", padding=2, fontsize=9)
    axes[1].bar_label(b4, fmt="%.2f", padding=2, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_benchmarks() -> List[Dict[str, Any]]:
    """Run UCS vs. A* across 3, 5, and 7 patients and export plots + JSON summary."""
    REPORT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for size in (3, 5, 7):
        label, env, reqs = _build_benchmark_case(size)
        ucs_out = ResourceAllocator.solve(env, reqs, ALGO_UCS)
        astar_out = ResourceAllocator.solve(env, reqs, ALGO_ASTAR)

        state_reduction_pct = (
            round(
                (1.0 - astar_out.explored_states / max(ucs_out.explored_states, 1)) * 100.0,
                2,
            )
            if ucs_out.explored_states > 0
            else 0.0
        )

        records.append(
            {
                "scenario": label,
                "num_patients": size,
                "num_doctors": len(env.doctors),
                "num_beds": len(env.beds),
                "same_optimal_cost": ucs_out.total_cost == astar_out.total_cost,
                "state_reduction_pct": state_reduction_pct,
                "ucs": {
                    "total_cost": ucs_out.total_cost,
                    "explored_states": ucs_out.explored_states,
                    "execution_time_ms": ucs_out.execution_time_ms,
                    "success": ucs_out.success,
                },
                "astar": {
                    "total_cost": astar_out.total_cost,
                    "explored_states": astar_out.explored_states,
                    "execution_time_ms": astar_out.execution_time_ms,
                    "success": astar_out.success,
                },
            }
        )

    _plot_benchmarks(records, REPORT_ASSETS_DIR / "search_ucs_vs_astar.png")
    with (REPORT_ASSETS_DIR / "search_benchmarks.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return records


if __name__ == "__main__":
    results = run_benchmarks()
    print("=== Block 4 Search Benchmarks (UCS vs. A*) ===")
    for r in results:
        print(
            f"  {r['scenario']:20s} | Optimal Cost={r['astar']['total_cost']:6.1f} "
            f"(Match={r['same_optimal_cost']}) | "
            f"States: UCS={r['ucs']['explored_states']:5d} vs A*={r['astar']['explored_states']:4d} "
            f"(-{r['state_reduction_pct']:.1f}%) | "
            f"Time: UCS={r['ucs']['execution_time_ms']:.2f}ms vs A*={r['astar']['execution_time_ms']:.2f}ms"
        )
    print(f"Benchmark assets exported to: {REPORT_ASSETS_DIR}")
