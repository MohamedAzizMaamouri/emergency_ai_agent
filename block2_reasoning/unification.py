"""Block 2: Formal First-Order Unification Algorithm."""

from __future__ import annotations

from typing import Any, Dict, Optional

from shared.schemas import Predicate


def is_variable(term: Any) -> bool:
    """
    Determine whether a predicate argument is a logical variable.

    Variables are lowercase alphabetic identifiers (e.g., 'x', 'y', 'prob')
    or strings prefixed with '?' (e.g., '?x').
    Constants are uppercase/PascalCase/alphanumeric tokens (e.g., 'P1', 'ICU1',
    'ChestPain', 'Cardiology') or numeric values.
    """
    if not isinstance(term, str) or not term:
        return False
    if term.startswith("?"):
        return len(term) > 1
    return term[0].islower() and term.replace("_", "").isalnum() and term[0].isalpha()


def resolve_term(term: Any, subst: Dict[str, Any]) -> Any:
    """Follow variable bindings transitively in a substitution mapping."""
    seen = set()
    current = term
    while is_variable(current) and current in subst and current not in seen:
        seen.add(current)
        current = subst[current]
    return current


def unify_terms(
    t1: Any, t2: Any, subst: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Unify two individual terms under an existing substitution."""
    v1 = resolve_term(t1, subst)
    v2 = resolve_term(t2, subst)

    if v1 == v2:
        return subst

    if is_variable(v1):
        new_subst = dict(subst)
        new_subst[v1] = v2
        return new_subst

    if is_variable(v2):
        new_subst = dict(subst)
        new_subst[v2] = v1
        return new_subst

    # Numeric equality tolerance (e.g., 88 == 88.0)
    if isinstance(v1, (int, float)) and isinstance(v2, (int, float)) and v1 == v2:
        return subst

    return None


def unify(
    pred1: Predicate,
    pred2: Predicate,
    subst: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Unify two Predicate objects (matching name, polarity, and arity).
    Returns a new substitution dictionary if unification succeeds, else None.
    """
    if pred1.name != pred2.name:
        return None
    if pred1.negated != pred2.negated:
        return None
    if len(pred1.args) != len(pred2.args):
        return None

    current_subst: Dict[str, Any] = dict(subst) if subst is not None else {}
    for arg1, arg2 in zip(pred1.args, pred2.args):
        result = unify_terms(arg1, arg2, current_subst)
        if result is None:
            return None
        current_subst = result

    return current_subst


def substitute(pred: Predicate, subst: Dict[str, Any]) -> Predicate:
    """Apply a substitution dictionary to every argument of a Predicate."""
    if not subst:
        return pred
    new_args = tuple(resolve_term(arg, subst) for arg in pred.args)
    return Predicate(pred.name, new_args, pred.negated)


def is_ground(pred: Predicate) -> bool:
    """Return True if the predicate contains no unbound variables."""
    return not any(is_variable(arg) for arg in pred.args)


def format_substitution(subst: Dict[str, Any]) -> str:
    """Format a substitution dict cleanly for reasoning traces, e.g. '{x: P1}'."""
    if not subst:
        return "{}"
    resolved = {k: resolve_term(v, subst) for k, v in sorted(subst.items())}
    pairs = ", ".join(f"{k}: {v}" for k, v in resolved.items())
    return "{" + pairs + "}"
