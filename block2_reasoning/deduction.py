"""Block 2: Forward-Chaining Deduction Engine with Human-Readable Inference Trace."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Set, Tuple

from block2_reasoning.knowledge_base import KnowledgeBase, Rule
from block2_reasoning.unification import (
    format_substitution,
    is_ground,
    substitute,
    unify,
)
from shared.schemas import Predicate


def _match_premises(
    premises: List[Predicate],
    sorted_facts: List[Predicate],
    subst: Dict[str, Any],
    matched: List[Predicate],
) -> Iterator[Tuple[Dict[str, Any], List[Predicate]]]:
    """Recursively unify all rule premises against known facts."""
    if not premises:
        yield subst, matched
        return

    first = substitute(premises[0], subst)
    rest = premises[1:]

    for fact in sorted_facts:
        if fact.name != first.name or fact.negated != first.negated:
            continue
        new_subst = unify(first, fact, subst)
        if new_subst is not None:
            yield from _match_premises(
                rest, sorted_facts, new_subst, matched + [fact]
            )


def _rule_condition_satisfied(rule: Rule, subst: Dict[str, Any]) -> bool:
    if rule.condition is None:
        return True
    return bool(rule.condition(subst))


def forward_chain(
    kb: KnowledgeBase, max_iterations: int = 50
) -> Tuple[Set[Predicate], Set[Predicate], List[str]]:
    """
    Execute forward-chaining deduction until a fixed point is reached.

    Returns:
        (all_facts, newly_derived_facts, deduction_trace)
    """
    known_facts: Set[Predicate] = set(kb.get_facts())
    derived_facts: Set[Predicate] = set()
    trace: List[str] = []
    step_num = 0

    for _ in range(max_iterations):
        newly_added_in_pass: List[Predicate] = []
        sorted_facts = sorted(known_facts, key=str)

        for rule in kb.get_rules():
            for subst, matched_facts in _match_premises(
                rule.premises, sorted_facts, {}, []
            ):
                if not _rule_condition_satisfied(rule, subst):
                    continue

                conclusion = substitute(rule.conclusion, subst)
                if not is_ground(conclusion):
                    continue

                if conclusion not in known_facts:
                    known_facts.add(conclusion)
                    derived_facts.add(conclusion)
                    newly_added_in_pass.append(conclusion)
                    step_num += 1

                    matched_str = " AND ".join(str(f) for f in matched_facts)
                    cond_note = (
                        f" (checked {rule.condition_label})"
                        if rule.condition_label
                        else ""
                    )
                    trace.append(
                        f"[Step {step_num} | Rule {rule.name}] "
                        f"Matched {matched_str} with {format_substitution(subst)}"
                        f"{cond_note} => Derived {conclusion}"
                    )

        if not newly_added_in_pass:
            break

    return known_facts, derived_facts, trace
