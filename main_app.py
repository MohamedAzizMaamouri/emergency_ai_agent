"""
GL4 Artificial Intelligence — Integrated Emergency Management AI Agent
Streamlit Interactive Dashboard (Blocks 1 -> 3 -> 2 -> 4 -> 5 -> 6).

Run with:
    streamlit run main_app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from block1_environment import format_predicates
from block6_agent import IntelligentAgent
from shared.constants import (
    ALL_SYMPTOMS,
    KEY_CONFIDENCE,
    KEY_PROBABILITIES,
    KEY_RISK_LEVEL,
    RES_BED,
    RES_DOCTOR,
    RES_NURSE,
    RISK_LEVELS,
    STATUS_WAITING,
)
from shared.schemas import AgentCycleResult, PatientData, VitalSnapshot

ROOT_DIR = Path(__file__).resolve().parent
REPORT_ASSETS_DIR = ROOT_DIR / "report_assets"

st.set_page_config(
    page_title="Emergency Management AI Agent",
    page_icon="🏥",
    layout="wide",
)


def _get_agent() -> IntelligentAgent:
    if "agent" not in st.session_state:
        agent = IntelligentAgent.from_scenario()
        agent.run_cycle("Initial Static Scenario Loaded (P1, P2, P3)")
        st.session_state.agent = agent
    return st.session_state.agent


def _build_synthetic_trend(
    current: VitalSnapshot, trend_mode: str
) -> List[VitalSnapshot]:
    """Build a 5-step vital history (t1..t5) for a custom patient entered via the UI."""
    if trend_mode == "Deteriorating":
        factors = [0.0, 0.25, 0.5, 0.75, 1.0]
        start = VitalSnapshot(
            heart_rate=max(70.0, current.heart_rate - 26.0),
            systolic_bp=min(130.0, current.systolic_bp + 24.0),
            spo2=min(99.0, current.spo2 + 7.0),
            temperature=max(36.8, current.temperature - 0.8),
            respiratory_rate=max(14.0, current.respiratory_rate - 8.0),
        )
        return [
            VitalSnapshot(
                heart_rate=round(start.heart_rate + f * (current.heart_rate - start.heart_rate), 1),
                systolic_bp=round(start.systolic_bp + f * (current.systolic_bp - start.systolic_bp), 1),
                spo2=round(start.spo2 + f * (current.spo2 - start.spo2), 1),
                temperature=round(start.temperature + f * (current.temperature - start.temperature), 1),
                respiratory_rate=round(
                    start.respiratory_rate + f * (current.respiratory_rate - start.respiratory_rate), 1
                ),
            )
            for f in factors
        ]
    return [current for _ in range(5)]


def _render_sidebar(agent: IntelligentAgent) -> None:
    st.sidebar.title("Control Panel")
    st.sidebar.caption("Educational Decision-Support Prototype (No LLM)")

    if st.sidebar.button("Reset to Static Scenario (P1, P2, P3)", use_container_width=True):
        agent.reset_to_scenario(run_initial_cycle=True)
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Inject Dynamic Events (Block 6)")

    if st.sidebar.button(
        "Shock A: Disable ICU1 + Add Critical P4",
        type="primary",
        use_container_width=True,
    ):
        agent.inject_named_shock("shock_a_resource_loss_and_arrival")
        st.rerun()

    if st.sidebar.button(
        "Shock B: Deteriorate P2 Vitals",
        type="primary",
        use_container_width=True,
    ):
        agent.inject_named_shock("shock_b_patient_deterioration")
        st.rerun()

    # Quick resource availability toggle
    st.sidebar.divider()
    st.sidebar.subheader("Toggle Resource Availability")
    bed_ids = sorted(agent.env_manager.state.beds.keys())
    doc_ids = sorted(agent.env_manager.state.doctors.keys())
    nurse_ids = sorted(agent.env_manager.state.nurses.keys())
    res_choice = st.sidebar.selectbox(
        "Select Resource",
        options=(
            [f"bed:{b}" for b in bed_ids]
            + [f"doctor:{d}" for d in doc_ids]
            + [f"nurse:{n}" for n in nurse_ids]
        ),
    )
    res_type, res_id = res_choice.split(":")
    if res_type == RES_BED:
        currently_avail = agent.env_manager.state.beds[res_id].available
    elif res_type == RES_DOCTOR:
        currently_avail = agent.env_manager.state.doctors[res_id].available
    else:
        currently_avail = agent.env_manager.state.nurses[res_id].available
    toggle_label = f"Mark {res_id} {'Unavailable' if currently_avail else 'Available'}"
    if st.sidebar.button(toggle_label, use_container_width=True):
        agent.toggle_resource_and_replan(res_type, res_id, not currently_avail)
        st.rerun()

    # Add Custom Patient Form (Block 1 Structured Input)
    st.sidebar.divider()
    st.sidebar.subheader("Add Custom Patient (Block 1)")
    with st.sidebar.form("add_patient_form"):
        next_num = len(agent.env_manager.state.patients) + 1
        pid = st.text_input("Patient ID", value=f"P{next_num}")
        age = st.number_input("Age", min_value=1, max_value=110, value=60)
        hr = st.number_input("Heart Rate (bpm)", min_value=35.0, max_value=200.0, value=120.0)
        bp = st.number_input("Systolic BP (mmHg)", min_value=50.0, max_value=200.0, value=88.0)
        spo2 = st.number_input("SpO2 (%)", min_value=60.0, max_value=100.0, value=89.0)
        temp = st.number_input("Temperature (°C)", min_value=34.0, max_value=42.0, value=38.9)
        rr = st.number_input("Respiratory Rate", min_value=8.0, max_value=50.0, value=25.0)
        symptoms = st.multiselect("Symptoms", options=ALL_SYMPTOMS, default=["ChestPain"])
        trend_mode = st.radio("5-Step Vital Trend", options=["Stable", "Deteriorating"], horizontal=True)
        submitted = st.form_submit_button("Add Patient & Run Agent", use_container_width=True)

        if submitted and pid.strip():
            snap = VitalSnapshot(
                heart_rate=float(hr),
                systolic_bp=float(bp),
                spo2=float(spo2),
                temperature=float(temp),
                respiratory_rate=float(rr),
            )
            patient = PatientData(
                patient_id=pid.strip(),
                age=int(age),
                current_vitals=snap,
                vitals_history=_build_synthetic_trend(snap, trend_mode),
                symptoms=list(symptoms),
                status=STATUS_WAITING,
            )
            agent.add_patient_and_replan(patient)
            st.rerun()


def _render_panel1_environment(agent: IntelligentAgent, res: AgentCycleResult) -> None:
    st.subheader("Block 1 — Environment State & Symbolic Knowledge Representation")
    state = agent.env_manager.state

    p_rows = []
    for p in state.patients.values():
        v = p.current_vitals
        p_rows.append(
            {
                "ID": p.patient_id,
                "Age": p.age,
                "Status": p.status,
                "HR": v.heart_rate,
                "BP": v.systolic_bp,
                "SpO2": v.spo2,
                "Temp": v.temperature,
                "RR": v.respiratory_rate,
                "Symptoms": ", ".join(p.symptoms) if p.symptoms else "None",
            }
        )
    st.markdown("**Patients**")
    st.dataframe(pd.DataFrame(p_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Doctors & Nurses**")
        staff_rows = [
            {"ID": d.doctor_id, "Role": "Doctor", "Detail": d.specialty, "Available": d.available}
            for d in state.doctors.values()
        ] + [
            {"ID": n.nurse_id, "Role": "Nurse", "Detail": "ER Nursing", "Available": n.available}
            for n in state.nurses.values()
        ]
        st.dataframe(pd.DataFrame(staff_rows), use_container_width=True, hide_index=True)

    with c2:
        st.markdown("**Beds & Equipment**")
        res_rows = [
            {"ID": b.bed_id, "Category": "Bed", "Type": b.bed_type, "Available": b.available}
            for b in state.beds.values()
        ] + [
            {"ID": e.equipment_id, "Category": "Equipment", "Type": e.equipment_type, "Available": e.available}
            for e in state.equipment.values()
        ]
        st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)

    with st.expander(f"Base Symbolic Predicates ({len(res.base_facts)} facts)", expanded=False):
        st.code("\n".join(format_predicates(res.base_facts)), language="text")


def _render_panel2_mldl(agent: IntelligentAgent, res: AgentCycleResult) -> None:
    st.subheader("Block 3 — Classical ML (Static Snapshot) vs. Deep Learning (Temporal LSTM)")

    rows = []
    for pid in sorted(res.ml_predictions.keys()):
        ml_pred, ml_det = res.ml_predictions[pid]
        dl_pred, dl_det = res.dl_predictions[pid]
        rows.append(
            {
                "Patient": pid,
                "ML Risk (RF)": ml_det[KEY_RISK_LEVEL],
                "ML Prob": ml_det[KEY_CONFIDENCE],
                "ML Predicate": str(ml_pred),
                "DL Risk (LSTM)": dl_det[KEY_RISK_LEVEL],
                "DL Prob": dl_det[KEY_CONFIDENCE],
                "DL Predicate": str(dl_pred),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    patient_ids = sorted(res.ml_predictions.keys())
    if patient_ids:
        selected_pid = st.selectbox("Inspect Patient Probabilities & t1..t5 Vital Trajectory", patient_ids)
        _, ml_det = res.ml_predictions[selected_pid]
        _, dl_det = res.dl_predictions[selected_pid]

        col_prob, col_traj = st.columns(2)
        with col_prob:
            st.markdown(f"**Class Probabilities for {selected_pid}**")
            prob_df = pd.DataFrame(
                {
                    "ML (Random Forest)": [ml_det[KEY_PROBABILITIES][lvl] for lvl in RISK_LEVELS],
                    "DL (LSTM t1..t5)": [dl_det[KEY_PROBABILITIES][lvl] for lvl in RISK_LEVELS],
                },
                index=RISK_LEVELS,
            )
            st.bar_chart(prob_df)

        with col_traj:
            st.markdown(f"**Temporal Vital Trajectory (t1..t5) for {selected_pid}**")
            history = agent.env_manager.state.patients[selected_pid].vitals_history
            traj_df = pd.DataFrame(
                [
                    {
                        "Heart Rate": v.heart_rate,
                        "Systolic BP": v.systolic_bp,
                        "SpO2 (%)": v.spo2,
                        "Resp Rate": v.respiratory_rate,
                    }
                    for v in history
                ],
                index=[f"t{i}" for i in range(1, len(history) + 1)],
            )
            st.line_chart(traj_df)

    with st.expander("Offline Model Evaluation Assets (Report Charts)", expanded=False):
        c1, c2, c3 = st.columns(3)
        ml_cm = REPORT_ASSETS_DIR / "ml_confusion_matrix.png"
        dl_cm = REPORT_ASSETS_DIR / "dl_confusion_matrix.png"
        dl_curves = REPORT_ASSETS_DIR / "dl_training_curves.png"
        if ml_cm.exists():
            c1.image(str(ml_cm), caption="Classical ML Confusion Matrix")
        if dl_cm.exists():
            c2.image(str(dl_cm), caption="Deep Learning (LSTM) Confusion Matrix")
        if dl_curves.exists():
            c3.image(str(dl_curves), caption="LSTM Training vs. Validation Curves")


def _render_panel3_reasoning(res: AgentCycleResult) -> None:
    st.subheader("Block 2 — Logical Reasoning (Deduction, Unification & Resolution)")
    reasoning = res.reasoning

    req_rows = [
        {
            "Patient": r.patient_id,
            "Derived Risk": r.risk_level,
            "Required Bed": r.required_bed_type,
            "Required Specialty": r.required_specialty or "Any",
            "Urgent Eval": r.requires_urgent_eval,
            "Requires Nurse": r.requires_nurse,
        }
        for r in reasoning.requirements.values()
    ]
    st.markdown("**Structured Requirements Derived for Block 4 Search**")
    st.dataframe(pd.DataFrame(req_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Newly Derived Facts ({len(reasoning.derived_facts)})**")
        st.code("\n".join(sorted(str(f) for f in reasoning.derived_facts)), language="text")
    with c2:
        st.markdown("**Forward-Chaining Deduction Trace**")
        st.code("\n".join(reasoning.deduction_trace) or "No rules fired.", language="text")

    st.markdown("**Formal Resolution Proofs**")
    query_keys = list(reasoning.resolution_traces.keys())
    if query_keys:
        selected_q = st.selectbox("Select Resolution Query", query_keys)
        proven, trace = reasoning.resolution_traces[selected_q]
        if proven:
            st.success(f"PROVEN: {selected_q} logically follows from the Knowledge Base.")
        else:
            st.info(f"NOT PROVEN: {selected_q} does not follow from the current Knowledge Base.")
        st.code("\n".join(trace), language="text")


def _render_panel4_search(agent: IntelligentAgent, res: AgentCycleResult) -> None:
    st.subheader("Block 4 — State-Space Search & Intelligent Resource Allocation")
    astar = res.search_astar
    ucs = res.search_ucs

    alloc_rows = []
    for pid, alloc in sorted(astar.allocations.items()):
        bed_type = (
            agent.env_manager.state.beds[alloc.bed_id].bed_type
            if alloc.bed_id and alloc.bed_id in agent.env_manager.state.beds
            else "—"
        )
        doc_spec = (
            agent.env_manager.state.doctors[alloc.doctor_id].specialty
            if alloc.doctor_id and alloc.doctor_id in agent.env_manager.state.doctors
            else "—"
        )
        alloc_rows.append(
            {
                "Patient": pid,
                "Risk": res.reasoning.requirements[pid].risk_level
                if pid in res.reasoning.requirements
                else "—",
                "Bed": alloc.bed_id or "DEFERRED",
                "Bed Type": bed_type,
                "Doctor": alloc.doctor_id or "DEFERRED",
                "Specialty": doc_spec,
                "Nurse": alloc.nurse_id or ("DEFERRED" if alloc.deferred else "None"),
                "Status": "Deferred (Capacity)" if alloc.deferred else "Allocated",
            }
        )
    st.dataframe(pd.DataFrame(alloc_rows), use_container_width=True, hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("A* Optimal Cost", f"{astar.total_cost:.1f}")
    c2.metric("A* Explored States", astar.explored_states)
    if ucs is not None:
        reduction = (
            (1.0 - astar.explored_states / max(ucs.explored_states, 1)) * 100.0
        )
        c3.metric("UCS Explored States", ucs.explored_states, delta=f"-{reduction:.1f}% by A*")
        c4.metric("A* vs UCS Time (ms)", f"{astar.execution_time_ms:.2f} / {ucs.execution_time_ms:.2f}")

    bench_img = REPORT_ASSETS_DIR / "search_ucs_vs_astar.png"
    if bench_img.exists():
        with st.expander("Offline Benchmark Chart (3, 5, 7 Patients)", expanded=False):
            st.image(str(bench_img), caption="UCS vs. A* Benchmark Comparison")


def _render_panel5_planning(res: AgentCycleResult) -> None:
    st.subheader("Block 5 — STRIPS Action Planning & Precondition Validation")
    plan = res.plan

    if plan.is_valid:
        st.success(f"[VALID] Generated {len(plan.actions)} ordered actions — all preconditions & goals verified.")
    else:
        st.error("[INVALID] Plan validation failed.")

    plan_rows = []
    for idx, act in enumerate(plan.actions, start=1):
        plan_rows.append(
            {
                "Step": idx,
                "Status": "[VALID]" if plan.is_valid else "[CHECK]",
                "Action": str(act),
                "Preconditions": ", ".join(sorted(str(p) for p in act.preconditions)),
                "Add Effects": ", ".join(sorted(str(p) for p in act.add_effects)),
                "Delete Effects": ", ".join(sorted(str(p) for p in act.delete_effects)) or "—",
            }
        )
    st.dataframe(pd.DataFrame(plan_rows), use_container_width=True, hide_index=True)

    with st.expander("Independent Step-by-Step Validation Trace", expanded=True):
        st.code("\n".join(plan.validation_trace), language="text")


def _render_panel6_replanning(agent: IntelligentAgent) -> None:
    st.subheader("Block 6 — Dynamic Replanning & Adaptation History")

    hist_rows = [
        {
            "Cycle": c.cycle_id,
            "Event": c.event_description,
            "Waiting": len(c.reasoning.requirements),
            "A* Cost": c.search_astar.total_cost,
            "Plan Steps": len(c.plan.actions),
            "Valid": c.plan.is_valid,
        }
        for c in agent.history
    ]
    st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

    report: Dict[str, Any] | None = agent.latest_replanning_report
    if report is None:
        st.info(
            "Trigger a dynamic event from the left sidebar (e.g., **Shock A** or **Shock B**) "
            "to observe obsolete-plan detection and live replanning."
        )
        return

    st.markdown(f"### Latest Adaptation: Cycle {report['cycle_from']} -> Cycle {report['cycle_to']}")
    st.warning(f"**Trigger:** {report['trigger']}")

    if report["invalidation_reasons"]:
        st.markdown("**Why the Previous Plan Became Obsolete:**")
        for reason in report["invalidation_reasons"]:
            st.markdown(f"- {reason}")

    if report["allocation_changes"]:
        st.markdown("**Allocation Diff:**")
        for change in report["allocation_changes"]:
            st.markdown(f"- `{change}`")

    col_old, col_new = st.columns(2)
    with col_old:
        st.error("Previous Plan [OBSOLETE]")
        st.code(
            "\n".join(f"{i}. {a}" for i, a in enumerate(report["previous_actions"], start=1))
            or "(empty)",
            language="text",
        )
    with col_new:
        st.success("Adapted New Plan [ACTIVE & VALID]")
        st.code(
            "\n".join(f"{i}. {a}" for i, a in enumerate(report["new_actions"], start=1))
            or "(empty)",
            language="text",
        )


def main() -> None:
    agent = _get_agent()
    _render_sidebar(agent)

    st.title("Integrated Emergency Management AI Agent")
    st.warning(
        "**Educational Simulation & Decision-Support Prototype Only:** "
        "This system demonstrates cooperative AI (Knowledge Representation, Logic, ML, DL, Search, and STRIPS Planning) "
        "without an LLM. It does **not** provide real medical diagnosis or treatment recommendations."
    )

    res = agent.latest_result
    assert res is not None
    summary = agent.env_manager.get_summary()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Agent Cycle", f"#{res.cycle_id}")
    k2.metric("Waiting Patients", summary["waiting_patients"])
    k3.metric("Free Staff (Docs / Nurses)", f"{summary['available_doctors']} / {summary['available_nurses']}")
    k4.metric(
        "Free Beds (ICU / ER / Exam)",
        f"{summary['available_icu_beds']} / {summary['available_emergency_beds']} / {summary['available_exam_rooms']}",
    )
    k5.metric("Plan Status", "VALID" if res.plan.is_valid else "INVALID")

    st.caption(f"**Latest Event:** {res.event_description}")

    tabs = st.tabs(
        [
            "1. Environment (Block 1)",
            "2. ML vs DL (Block 3)",
            "3. Reasoning (Block 2)",
            "4. Search (Block 4)",
            "5. Planning (Block 5)",
            "6. Dynamic Replanning (Block 6)",
        ]
    )
    with tabs[0]:
        _render_panel1_environment(agent, res)
    with tabs[1]:
        _render_panel2_mldl(agent, res)
    with tabs[2]:
        _render_panel3_reasoning(res)
    with tabs[3]:
        _render_panel4_search(agent, res)
    with tabs[4]:
        _render_panel5_planning(res)
    with tabs[5]:
        _render_panel6_replanning(agent)


if __name__ == "__main__":
    main()
