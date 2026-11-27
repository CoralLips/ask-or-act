"""One-step clarification decisions with a finite intent and answer alphabet."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Question:
    name: str
    likelihood: np.ndarray  # rows: hidden states, columns: possible answers


@dataclass(frozen=True)
class Decision:
    action: int
    question: Optional[str]
    response_actions: tuple
    value: float  # expected utility, including cost when asking


@dataclass(frozen=True)
class Evaluation:
    confidence: float
    direct: Decision
    best_question: Optional[Decision]  # value before paying for clarification


def evaluate(prior, utilities, questions):
    """Use joint probabilities so zero-probability answers need no division."""
    p = np.asarray(prior, dtype=float)
    u = np.asarray(utilities, dtype=float)  # action by state, may be rectangular
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("prior must be a finite nonnegative vector")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-9):
        raise ValueError("prior must sum to one")
    if u.ndim != 2 or not u.shape[0] or u.shape[1] != len(p) or not np.isfinite(u).all():
        raise ValueError("utilities must contain one column per state and one row per action")
    direct_values = u @ p
    action = int(np.argmax(direct_values))
    direct = Decision(action, None, (), float(direct_values[action]))
    best = None
    names = set()
    for q in questions:
        if not q.name or q.name in names:
            raise ValueError("question names must be nonempty and distinct")
        names.add(q.name)
        matrix = np.asarray(q.likelihood, dtype=float)
        if (matrix.ndim != 2 or matrix.shape[0] != len(p) or matrix.shape[1] == 0
                or not np.isfinite(matrix).all() or (matrix < 0).any()
                or not np.allclose(matrix.sum(axis=1), 1., rtol=0, atol=1e-9)):
            raise ValueError("each state must specify a distribution over answers")
        joint_utility = u @ (p[:, None] * matrix)
        actions = tuple(int(a) for a in np.argmax(joint_utility, axis=0))
        value = float(joint_utility.max(axis=0).sum())
        if best is None or value > best.value + 1e-12:
            best = Decision(action, q.name, actions, value)
    return Evaluation(float(p.max()), direct, best)


class Router:
    def decide(self, prior, utilities, questions, c_ask):
        return self.choose(evaluate(prior, utilities, questions), c_ask)

    def choose(self, evaluation, c_ask):
        if not np.isfinite(c_ask) or c_ask < 0:
            raise ValueError("question cost must be finite and nonnegative")
        candidate = evaluation.best_question
        if candidate is not None and self.should_ask(evaluation, c_ask):
            return Decision(evaluation.direct.action, candidate.question,
                            candidate.response_actions, candidate.value - c_ask)
        return evaluation.direct


class VOIRouter(Router):
    def should_ask(self, evaluation, cost):
        # Prefer acting when a question only ties the existing decision.
        return evaluation.best_question.value - evaluation.direct.value > cost + 1e-12


class ThresholdRouter(Router):
    def __init__(self, threshold):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        self.threshold = threshold

    def should_ask(self, evaluation, cost):
        return evaluation.confidence < self.threshold


class AlwaysActRouter(Router):
    def should_ask(self, evaluation, cost):
        return False


class AlwaysAskRouter(Router):
    def should_ask(self, evaluation, cost):
        return True
