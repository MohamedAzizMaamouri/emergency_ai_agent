"""
Block 2: Formal First-Order Resolution Refutation Prover with Readable Proof Traces.

Converts facts and Horn rules (A AND B -> C  ===  NOT A OR NOT B OR C) into CNF clauses,
negates the target query (e.g., RequiresICU(P1) -> NOT RequiresICU(P1)), and applies
Set-of-Support BFS resolution with first-order unification until the empty clause {}
(contradiction) is derived.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from block2_reasoning.knowledge_base import KnowledgeBase, Rule
from block2_reasoning.unification import (
    format_substitution,
    is_variable,
    resolve_term,
    substitute,
    unify,
)
from shared.schemas import Predicate


@dataclass(frozen=True)
class CNFClause:
    """Disjunction of Predicate literals in CNF with provenance metadata."""

    literals: FrozenSet[Predicate]
    label: str
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    condition_label: str = ""
    var_map: Tuple[Tuple[str, str], ...] = ()

    def format_literals(self) -> str:
        if not self.literals:
            return "{} [EMPTY CLAUSE - CONTRADICTION]"
        return "{" + ", ".join(sorted(str(lit) for lit in self.literals)) + "}"


def _standardize_clause(clause: CNFClause, suffix: str) -> Tuple[CNFClause, Dict[str, str]]:
    """
    Rename all variables in a clause with a unique suffix to prevent variable capture
    during resolution, returning the standardized clause and a mapping original -> renamed.
    """
    orig_to_new: Dict[str, str] = {}
    new_literals: List[Predicate] = []

    for lit in clause.literals:
        new_args = []
        for arg in lit.args:
            if is_variable(arg):
                if arg not in orig_to_new:
                    orig_to_new[arg] = f"{arg}_{suffix}"
                new_args.append(orig_to_new[arg])
            else:
                new_args.append(arg)
        new_literals.append(Predicate(lit.name, tuple(new_args), lit.negated))

    # Preserve mapping from original rule variable names (like "prob") to standardized names
    if clause.var_map:
        updated_map = tuple(
            (orig, orig_to_new.get(curr, curr)) for orig, curr in clause.var_map
        )
    else:
        updated_map = tuple((orig, renamed) for orig, renamed in orig_to_new.items())

    std_clause = CNFClause(
        literals=frozenset(new_literals),
        label=clause.label,
        condition=clause.condition,
        condition_label=clause.condition_label,
        var_map=updated_map,
    )
    return std_clause, orig_to_new


def kb_to_cnf_clauses(kb: KnowledgeBase) -> List[CNFClause]:
    """Convert all KB facts and Horn-clause rules into CNFClause objects."""
    clauses: List[CNFClause] = []

    for fact in sorted(kb.get_facts(), key=str):
        clauses.append(CNFClause(literals=frozenset({fact}), label="Fact"))

    for rule in kb.get_rules():
        lits = {p.negate() for p in rule.premises}
        lits.add(rule.conclusion)
        clauses.append(
            CNFClause(
                literals=frozenset(lits),
                label=f"Rule {rule.name}",
                condition=rule.condition,
                condition_label=rule.condition_label,
            )
        )

    return clauses


def _evaluate_clause_condition(
    clause: CNFClause, subst: Dict[str, Any]
) -> Optional[bool]:
    """
    Check a semantic condition (e.g., prob >= 0.75) attached to a clause.
    Returns:
      - True if no condition or condition passes with ground values
      - False if condition fails with ground values
      - None if the condition's variables are not yet bound to constants (defer check)
    """
    if clause.condition is None:
        return True

    remapped: Dict[str, Any] = {}
    var_dict = dict(clause.var_map) if clause.var_map else {}
    for orig_var, curr_var in var_dict.items():
        val = resolve_term(curr_var, subst)
        if not is_variable(val):
            remapped[orig_var] = val

    # Also copy direct bindings if no var_map renaming occurred
    for k, v in subst.items():
        val = resolve_term(v, subst)
        if k not in remapped and not is_variable(val):
            remapped[k] = val

    if "prob" not in remapped:
        return None
    return bool(clause.condition(remapped))


@dataclass
class _ProofNode:
    clause: CNFClause
    parent_goal_idx: Optional[int]
    kb_clause: Optional[CNFClause]
    subst_display: Dict[str, Any]
    condition_note: str = ""


def _resolve_selected_literal(
    goal_clause: CNFClause,
    selected_lit: Predicate,
    kb_clause: CNFClause,
    step_counter: int,
) -> List[Tuple[CNFClause, Dict[str, Any], str]]:
    """
    Resolve the selected literal of `goal_clause` against any complementary literal
    in `kb_clause`. Returns a list of (resolvent_clause, display_subst, condition_note).
    """
    std_kb, orig_to_new = _standardize_clause(kb_clause, f"s{step_counter}")
    new_to_orig = {v: k for k, v in orig_to_new.items()}
    resolvents: List[Tuple[CNFClause, Dict[str, Any], str]] = []

    target = selected_lit.negate()
    for k_lit in sorted(std_kb.literals, key=str):
        if k_lit.name != target.name or k_lit.negated != target.negated:
            continue
        subst = unify(target, k_lit)
        if subst is None:
            continue

        # Evaluate any attached numeric threshold condition on either clause
        cond_note_parts: List[str] = []
        carry_condition = None
        carry_label = ""
        carry_var_map: Tuple[Tuple[str, str], ...] = ()

        valid = True
        for src_clause in (goal_clause, std_kb):
            if src_clause.condition is None:
                continue
            res = _evaluate_clause_condition(src_clause, subst)
            if res is False:
                valid = False
                break
            elif res is True:
                if src_clause.condition_label:
                    cond_note_parts.append(f"verified {src_clause.condition_label}")
            else:
                # Variable not yet bound to a numeric constant: propagate condition forward
                carry_condition = src_clause.condition
                carry_label = src_clause.condition_label
                carry_var_map = tuple(
                    (orig, str(resolve_term(curr, subst)))
                    for orig, curr in src_clause.var_map
                )

        if not valid:
            continue

        # Build resolvent clause by applying substitution to remaining literals
        remaining = set()
        for lit in goal_clause.literals:
            if lit != selected_lit:
                remaining.add(substitute(lit, subst))
        for lit in std_kb.literals:
            if lit != k_lit:
                remaining.add(substitute(lit, subst))

        # Clean human-readable substitution using original variable names
        display_subst: Dict[str, Any] = {}
        for k, v in subst.items():
            clean_k = new_to_orig.get(k, k)
            clean_v = resolve_term(v, subst)
            if isinstance(clean_v, str) and clean_v in new_to_orig:
                clean_v = new_to_orig[clean_v]
            if clean_k != clean_v:
                display_subst[clean_k] = clean_v

        resolvent = CNFClause(
            literals=frozenset(remaining),
            label="Resolvent",
            condition=carry_condition,
            condition_label=carry_label,
            var_map=carry_var_map,
        )
        resolvents.append(
            (resolvent, display_subst, ", ".join(cond_note_parts))
        )

    return resolvents


def _canonical_signature(clause: CNFClause) -> Tuple[str, ...]:
    """Variable-renaming-invariant signature used to avoid duplicate BFS states."""
    var_ids: Dict[str, str] = {}
    parts: List[str] = []
    for lit in sorted(clause.literals, key=lambda p: (p.name, p.negated, len(p.args))):
        norm_args = []
        for arg in lit.args:
            if is_variable(arg):
                if arg not in var_ids:
                    var_ids[arg] = f"V{len(var_ids)}"
                norm_args.append(var_ids[arg])
            else:
                norm_args.append(str(arg))
        prefix = "NOT " if lit.negated else ""
        parts.append(f"{prefix}{lit.name}({', '.join(norm_args)})")
    return tuple(sorted(parts))


def resolve_query(
    kb: KnowledgeBase, query: Predicate, max_expansions: int = 500
) -> Tuple[bool, List[str]]:
    """
    Prove whether `query` logically follows from `kb` using formal SLD/BFS
    Resolution Refutation with first-order unification.

    Returns:
        (proven: bool, trace_lines: List[str])
    """
    kb_clauses = kb_to_cnf_clauses(kb)

    # Index KB clauses by (predicate_name, negated) for fast complementary lookup
    clause_index: Dict[Tuple[str, bool], List[CNFClause]] = {}
    for clause in kb_clauses:
        for lit in clause.literals:
            key = (lit.name, lit.negated)
            clause_index.setdefault(key, []).append(clause)

    negated_query = query.negate()
    root_clause = CNFClause(
        literals=frozenset({negated_query}), label="Negated Query"
    )

    nodes: List[_ProofNode] = [
        _ProofNode(
            clause=root_clause,
            parent_goal_idx=None,
            kb_clause=None,
            subst_display={},
        )
    ]
    queue: deque[int] = deque([0])
    visited = {_canonical_signature(root_clause)}
    expansions = 0
    rename_counter = 0

    while queue and expansions < max_expansions:
        node_idx = queue.popleft()
        expansions += 1
        current_clause = nodes[node_idx].clause

        # SLD selection rule: select one deterministic literal from the goal clause
        selected_lit = min(current_clause.literals, key=str)
        target_key = (selected_lit.name, not selected_lit.negated)
        candidate_clauses = clause_index.get(target_key, [])

        for kb_clause in candidate_clauses:
            rename_counter += 1
            for resolvent, display_subst, cond_note in _resolve_selected_literal(
                current_clause, selected_lit, kb_clause, rename_counter
            ):
                new_node = _ProofNode(
                    clause=resolvent,
                    parent_goal_idx=node_idx,
                    kb_clause=kb_clause,
                    subst_display=display_subst,
                    condition_note=cond_note,
                )

                # Empty clause derived -> formal refutation complete!
                if len(resolvent.literals) == 0:
                    nodes.append(new_node)
                    return True, _build_proof_trace(query, nodes, len(nodes) - 1)

                # Keep clause size bounded
                if len(resolvent.literals) > 6:
                    continue

                sig = _canonical_signature(resolvent)
                if sig not in visited:
                    visited.add(sig)
                    nodes.append(new_node)
                    queue.append(len(nodes) - 1)

    failure_trace = [
        f"Query: {query}?",
        f"Negated Query (Goal Clause): {root_clause.format_literals()}",
        f"Resolution explored {len(visited)} goal state(s) without deriving the empty clause {{}}.",
        f"Conclusion: {query} is NOT PROVABLE (False) from the current Knowledge Base.",
    ]
    return False, failure_trace


def _build_proof_trace(
    query: Predicate, nodes: List[_ProofNode], goal_idx: int
) -> List[str]:
    """Reconstruct only the minimal linear proof chain from negated query to {}."""
    chain: List[_ProofNode] = []
    idx: Optional[int] = goal_idx
    while idx is not None:
        chain.append(nodes[idx])
        idx = nodes[idx].parent_goal_idx
    chain.reverse()

    trace: List[str] = [
        f"Query: {query}?",
        f"Negated Query (Goal Clause): {chain[0].clause.format_literals()}",
    ]

    for step_num, node in enumerate(chain[1:], start=1):
        prev_clause = chain[step_num - 1].clause
        kb_clause = node.kb_clause
        assert kb_clause is not None

        subst_str = format_substitution(node.subst_display)
        cond_str = f" ({node.condition_note})" if node.condition_note else ""
        trace.append(
            f"Step {step_num}: Resolve {prev_clause.format_literals()} "
            f"with [{kb_clause.label}] {kb_clause.format_literals()} "
            f"using {subst_str}{cond_str} => {node.clause.format_literals()}"
        )

    trace.append(f"Conclusion: {query} is PROVEN (True).")
    return trace
