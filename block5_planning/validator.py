"""
Block 5: Planning & Decision Making — Independent STRIPS Plan Validator.

Simulates a proposed action sequence step-by-step from `initial_facts` to prove
that every precondition is satisfied before execution and (optionally) that all
goal predicates hold at the end.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

from shared.schemas import PlanAction, Predicate


def _fmt_pred_set(preds: Set[Predicate]) -> str:
    if not preds:
        return "none"
    return ", ".join(sorted(str(p) for p in preds))


def validate_plan(
    initial_facts: Set[Predicate],
    actions: List[PlanAction],
    goal_predicates: Optional[Set[Predicate]] = None,
) -> Tuple[bool, List[str]]:
    """
    Independently verify plan legality against `initial_facts`.

    Returns:
        (is_valid, validation_trace)
    """
    state: Set[Predicate] = set(initial_facts)
    trace: List[str] = []

    for step_idx, action in enumerate(actions, start=1):
        missing = action.preconditions - state
        if missing:
            trace.append(
                f"[INVALID] Step {step_idx}: {action} — "
                f"Unsatisfied preconditions: {_fmt_pred_set(missing)}"
            )
            return False, trace

        state = (state - action.delete_effects) | action.add_effects
        trace.append(
            f"[VALID] Step {step_idx}: {action} | "
            f"Preconditions OK ({_fmt_pred_set(action.preconditions)}) | "
            f"Add: ({_fmt_pred_set(action.add_effects)}) | "
            f"Del: ({_fmt_pred_set(action.delete_effects)})"
        )

    if goal_predicates is not None:
        unsatisfied_goals = goal_predicates - state
        if unsatisfied_goals:
            trace.append(
                f"[INVALID] Goal not achieved — Missing: {_fmt_pred_set(unsatisfied_goals)}"
            )
            return False, trace
        trace.append(
            f"[GOAL VERIFIED] All {len(goal_predicates)} target predicates satisfied."
        )

    return True, trace
