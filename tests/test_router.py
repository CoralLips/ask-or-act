"""Decision-level checks with an oracle that enumerates complete policies."""

from itertools import product

import numpy as np
import pytest

from ask_or_act import AlwaysActRouter, AlwaysAskRouter, Question, ThresholdRouter, VOIRouter, evaluate


def policy_value(prior, utilities, question, actions):
    """Score a complete policy by explicitly summing over hidden states and replies."""
    return sum(
        prior[state] * question.likelihood[state, answer] * utilities[action, state]
        for answer, action in enumerate(actions)
        for state in range(len(prior))
    )


@pytest.mark.parametrize("cost", [0.0, 0.15, 0.6, 5.0])
def test_voi_matches_exhaustive_policies_with_rectangular_payoffs(cost):
    rng = np.random.default_rng(52)
    for _ in range(8):
        prior = rng.dirichlet(np.ones(3))
        utilities = rng.normal(size=(4, 3))
        menu = [
            Question("coarse", rng.dirichlet(np.ones(2), size=3)),
            Question("fine", rng.dirichlet(np.ones(3), size=3)),
        ]
        direct_values = [sum(row * prior) for row in utilities]
        values = direct_values.copy()
        for question in menu:
            for actions in product(range(len(utilities)), repeat=question.likelihood.shape[1]):
                values.append(policy_value(prior, utilities, question, actions) - cost)
        decision = VOIRouter().decide(prior, utilities, menu, cost)
        assert decision.value == pytest.approx(max(values))
        assert decision.action == np.argmax(direct_values)
        if decision.question is not None:
            question = next(q for q in menu if q.name == decision.question)
            value = policy_value(prior, utilities, question, decision.response_actions)
            assert decision.value == pytest.approx(value - cost)


def test_impossible_reply_does_not_change_utility_or_reachable_actions():
    question = Question("which", np.array([[0, 1, 0], [0, 0, 1]]))
    decision = VOIRouter().decide([0.55, 0.45], np.eye(2), [question], 0.1)
    assert decision.question == "which"
    assert decision.response_actions[1:] == (0, 1)
    assert decision.value == pytest.approx(0.9)


def test_ties_prefer_acting_and_equal_questions_preserve_menu_order():
    prior, utilities = [0.5, 0.5], np.eye(2)
    menu = [Question("first", np.eye(2)), Question("second", np.eye(2))]
    evaluation = evaluate(prior, utilities, menu)
    tied = VOIRouter().choose(evaluation, 0.5)
    assert (tied.question, tied.action, tied.value) == (None, 0, 0.5)
    assert VOIRouter().choose(evaluation, 0.49).question == "first"
    assert AlwaysActRouter().choose(evaluation, 0.0).question is None
    assert AlwaysAskRouter().choose(evaluation, 2.0).value == pytest.approx(-1.0)
    assert ThresholdRouter(0.5).choose(evaluation, 0.0).question is None
    assert ThresholdRouter(0.6).choose(evaluation, 0.0).question == "first"
    assert AlwaysAskRouter().decide(prior, utilities, [], 0.0).question is None


@pytest.mark.parametrize("prior", [[], [[1.0]], [0.8, 0.3], [1.1, -0.1], [np.nan, 0.0]])
def test_invalid_priors_raise(prior):
    with pytest.raises(ValueError):
        evaluate(prior, np.eye(2), [])


@pytest.mark.parametrize("utilities", [np.eye(3), np.empty((0, 2)), [0.0, 1.0], [[np.inf, 1.0]]])
def test_invalid_payoffs_raise(utilities):
    with pytest.raises(ValueError):
        evaluate([0.5, 0.5], utilities, [])


@pytest.mark.parametrize("matrix", [np.eye(3), [[1, 0], [-0.1, 1.1]], [[0.5], [1]], [[], []],
                                    [[0, np.nan], [1, 0]]])
def test_invalid_answer_channel_raises(matrix):
    with pytest.raises(ValueError):
        evaluate([0.5, 0.5], np.eye(2), [Question("q", matrix)])


@pytest.mark.parametrize("names", [("",), ("duplicate", "duplicate")])
def test_question_names_must_be_distinct_and_nonempty(names):
    with pytest.raises(ValueError):
        evaluate([0.5, 0.5], np.eye(2), [Question(name, np.eye(2)) for name in names])


@pytest.mark.parametrize("cost", [-0.1, np.inf, np.nan])
def test_invalid_cost_rejected_even_without_questions(cost):
    with pytest.raises(ValueError):
        VOIRouter().decide([0.5, 0.5], np.eye(2), [], cost)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        ThresholdRouter(threshold)
