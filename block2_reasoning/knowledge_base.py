"""Block 2: Knowledge Base (Facts and Horn-Clause Logical Rules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from shared.constants import (
    DL_CONFIDENCE_THRESHOLD,
    ML_CONFIDENCE_THRESHOLD,
    PRED_CRITICAL_RISK,
    PRED_DL_RISK,
    PRED_HAS_SYMPTOM,
    PRED_HIGH_RISK,
    PRED_LOW_BP,
    PRED_LOW_RISK,
    PRED_LOW_SPO2,
    PRED_MEDIUM_RISK,
    PRED_ML_RISK,
    PRED_REQ_EMERG_BED,
    PRED_REQ_EXAM_ROOM,
    PRED_REQ_ICU,
    PRED_REQ_NURSE,
    PRED_REQ_SPECIALIST,
    PRED_REQ_URGENT_EVAL,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    SPEC_CARDIOLOGY,
    SYMPTOM_CHEST_PAIN,
    SYMPTOM_SHORTNESS_OF_BREATH,
)
from shared.schemas import Predicate


@dataclass
class Rule:
    """
    A first-order Horn clause rule:
      premises[0] AND premises[1] AND ... [optional condition] -> conclusion
    """

    name: str
    premises: List[Predicate]
    conclusion: Predicate
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    condition_label: str = ""
    description: str = ""

    def __str__(self) -> str:
        lhs = " AND ".join(str(p) for p in self.premises)
        cond = f" [{self.condition_label}]" if self.condition_label else ""
        return f"[{self.name}] {lhs}{cond} -> {self.conclusion}"


def _prob_at_least(threshold: float) -> Callable[[Dict[str, Any]], bool]:
    def _check(subst: Dict[str, Any]) -> bool:
        if "prob" not in subst:
            return False
        try:
            return float(subst["prob"]) >= threshold
        except (TypeError, ValueError):
            return False

    return _check


def default_emergency_rules() -> List[Rule]:
    """
    Canonical rule set for the Emergency Management Knowledge Base (16 Horn rules
    covering R1-R14 from Plan.md, including ML_Risk and DL_Risk integration).
    """
    return [
        Rule(
            name="R1",
            premises=[
                Predicate(PRED_HAS_SYMPTOM, ("x", SYMPTOM_CHEST_PAIN)),
                Predicate(PRED_LOW_BP, ("x",)),
            ],
            conclusion=Predicate(PRED_HIGH_RISK, ("x",)),
            description="Chest pain combined with low blood pressure indicates high risk.",
        ),
        Rule(
            name="R2",
            premises=[
                Predicate(PRED_HAS_SYMPTOM, ("x", SYMPTOM_SHORTNESS_OF_BREATH)),
                Predicate(PRED_LOW_SPO2, ("x",)),
            ],
            conclusion=Predicate(PRED_HIGH_RISK, ("x",)),
            description="Shortness of breath combined with low SpO2 indicates high risk.",
        ),
        Rule(
            name="R3",
            premises=[Predicate(PRED_ML_RISK, ("x", RISK_HIGH, "prob"))],
            conclusion=Predicate(PRED_HIGH_RISK, ("x",)),
            condition=_prob_at_least(ML_CONFIDENCE_THRESHOLD),
            condition_label=f"prob >= {ML_CONFIDENCE_THRESHOLD:.2f}",
            description="High-confidence ML High risk prediction implies HighRisk.",
        ),
        Rule(
            name="R4",
            premises=[Predicate(PRED_ML_RISK, ("x", RISK_CRITICAL, "prob"))],
            conclusion=Predicate(PRED_CRITICAL_RISK, ("x",)),
            condition=_prob_at_least(ML_CONFIDENCE_THRESHOLD),
            condition_label=f"prob >= {ML_CONFIDENCE_THRESHOLD:.2f}",
            description="High-confidence ML Critical risk prediction implies CriticalRisk.",
        ),
        Rule(
            name="R5",
            premises=[Predicate(PRED_DL_RISK, ("x", RISK_CRITICAL, "prob"))],
            conclusion=Predicate(PRED_CRITICAL_RISK, ("x",)),
            condition=_prob_at_least(DL_CONFIDENCE_THRESHOLD),
            condition_label=f"prob >= {DL_CONFIDENCE_THRESHOLD:.2f}",
            description="High-confidence temporal DL Critical prediction implies CriticalRisk.",
        ),
        Rule(
            name="R6",
            premises=[Predicate(PRED_DL_RISK, ("x", RISK_HIGH, "prob"))],
            conclusion=Predicate(PRED_HIGH_RISK, ("x",)),
            condition=_prob_at_least(DL_CONFIDENCE_THRESHOLD),
            condition_label=f"prob >= {DL_CONFIDENCE_THRESHOLD:.2f}",
            description="High-confidence temporal DL High prediction implies HighRisk.",
        ),
        Rule(
            name="R7",
            premises=[
                Predicate(PRED_HIGH_RISK, ("x",)),
                Predicate(PRED_LOW_SPO2, ("x",)),
            ],
            conclusion=Predicate(PRED_CRITICAL_RISK, ("x",)),
            description="A high-risk patient with low oxygen saturation escalates to CriticalRisk.",
        ),
        Rule(
            name="R8",
            premises=[Predicate(PRED_CRITICAL_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_ICU, ("x",)),
            description="Critical-risk patients require an ICU bed.",
        ),
        Rule(
            name="R9",
            premises=[Predicate(PRED_CRITICAL_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_URGENT_EVAL, ("x",)),
            description="Critical-risk patients require urgent medical evaluation.",
        ),
        Rule(
            name="R10",
            premises=[Predicate(PRED_HIGH_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_URGENT_EVAL, ("x",)),
            description="High-risk patients require urgent medical evaluation.",
        ),
        Rule(
            name="R11",
            premises=[Predicate(PRED_HIGH_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_EMERG_BED, ("x",)),
            description="High-risk patients require an emergency bed.",
        ),
        Rule(
            name="R12",
            premises=[Predicate(PRED_HAS_SYMPTOM, ("x", SYMPTOM_CHEST_PAIN))],
            conclusion=Predicate(PRED_REQ_SPECIALIST, ("x", SPEC_CARDIOLOGY)),
            description="Patients presenting with chest pain require a Cardiology specialist.",
        ),
        Rule(
            name="R13a",
            premises=[Predicate(PRED_ML_RISK, ("x", RISK_MEDIUM, "prob"))],
            conclusion=Predicate(PRED_MEDIUM_RISK, ("x",)),
            description="ML Medium risk prediction implies MediumRisk.",
        ),
        Rule(
            name="R13b",
            premises=[Predicate(PRED_MEDIUM_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_EMERG_BED, ("x",)),
            description="Medium-risk patients require an emergency bed.",
        ),
        Rule(
            name="R14a",
            premises=[Predicate(PRED_ML_RISK, ("x", RISK_LOW, "prob"))],
            conclusion=Predicate(PRED_LOW_RISK, ("x",)),
            description="ML Low risk prediction implies LowRisk.",
        ),
        Rule(
            name="R14b",
            premises=[Predicate(PRED_LOW_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_EXAM_ROOM, ("x",)),
            description="Low-risk patients require an examination room.",
        ),
        Rule(
            name="R15",
            premises=[Predicate(PRED_CRITICAL_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_NURSE, ("x",)),
            description="Critical-risk patients require a dedicated nurse for stabilization and monitoring.",
        ),
        Rule(
            name="R16",
            premises=[Predicate(PRED_HIGH_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_NURSE, ("x",)),
            description="High-risk patients require a dedicated nurse for active monitoring.",
        ),
        Rule(
            name="R17",
            premises=[Predicate(PRED_MEDIUM_RISK, ("x",))],
            conclusion=Predicate(PRED_REQ_NURSE, ("x",)),
            description="Medium-risk patients require nursing support during emergency care.",
        ),
    ]


class KnowledgeBase:
    """Stores symbolic facts and first-order logical rules."""

    def __init__(
        self,
        facts: Optional[Iterable[Predicate]] = None,
        rules: Optional[List[Rule]] = None,
    ) -> None:
        self.facts: Set[Predicate] = set(facts) if facts is not None else set()
        self.rules: List[Rule] = (
            list(rules) if rules is not None else default_emergency_rules()
        )

    def add_fact(self, fact: Predicate) -> None:
        self.facts.add(fact)

    def add_facts(self, facts: Iterable[Predicate]) -> None:
        self.facts.update(facts)

    def add_rule(self, rule: Rule) -> None:
        self.rules.append(rule)

    def get_facts(self) -> Set[Predicate]:
        return set(self.facts)

    def get_rules(self) -> List[Rule]:
        return list(self.rules)
