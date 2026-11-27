"""Block 2: Logical Reasoning, Deduction, Unification, and Resolution."""

from block2_reasoning.deduction import forward_chain
from block2_reasoning.knowledge_base import KnowledgeBase, Rule, default_emergency_rules
from block2_reasoning.reasoning_engine import ReasoningEngine
from block2_reasoning.resolution import resolve_query
from block2_reasoning.unification import is_variable, substitute, unify

__all__ = [
    "KnowledgeBase",
    "ReasoningEngine",
    "Rule",
    "default_emergency_rules",
    "forward_chain",
    "is_variable",
    "resolve_query",
    "substitute",
    "unify",
]
