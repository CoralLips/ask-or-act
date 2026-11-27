"""Brief replay checks that do not overwrite published benchmark results."""

from dataclasses import replace

import numpy as np
import pytest

from ask_or_act import PositiveCountTracker
from benchmarks import agent, confetti, hawkins


def test_agent_replay_scores_only_displayed_actions_and_costs():
    traces = agent.generate(301, 2)
    turns = [t for user in traces for t in user]
    forecasts = agent.predictions(traces, PositiveCountTracker)
    assert len(turns) == len(forecasts) == 144
    for t, p in zip(turns, forecasts):
        assert p.sum() == pytest.approx(1)
        np.testing.assert_array_equal(np.flatnonzero(p), np.sort(t.ids))
    table = agent.outcome_table(turns, forecasts, temperature=1.0)
    cost = 0.2
    # Cost = predicted action's mismatch loss plus cost only on asked turns.
    asks = table[:, 1] > cost + 1e-12
    report = agent.metrics(table, asks, cost)
    expected = [
        table[i, 5] + cost if ask else table[i, 4]
        for i, ask in enumerate(asks)
    ]
    assert report["total_cost"] == pytest.approx(np.mean(expected))
    assert report["ask_rate"] == pytest.approx(np.mean(asks))


def test_hawkins_word_prediction_cannot_read_current_target_or_click():
    first = hawkins.Trial("code", (2, 1, 0, 3), target=2, click=0)
    second = replace(first, target=0, click=1)
    original = hawkins.forecast([first, second], PositiveCountTracker)
    changed = hawkins.forecast([replace(first, target=1), second], PositiveCountTracker)
    np.testing.assert_array_equal(original[0], changed[0])
    assert original[1, 0] > original[1, 1]
    assert changed[1, 1] > changed[1, 0]
    other_click = hawkins.forecast([replace(first, click=1), second], PositiveCountTracker)
    np.testing.assert_array_equal(original, other_click)


def test_hawkins_reference_sample_smoke(hawkins_games):
    games, audit = hawkins_games
    assert len(games) == audit["complete_dyads"] == 127
    assert audit["rounds"] == 12_192
    first_game = games[0]
    probabilities = hawkins.forecast(first_game, PositiveCountTracker)
    targets = np.array([t.screen.index(t.target) for t in first_game])
    gain, assumed_error, realized_error = hawkins.evaluate_questions(probabilities, targets, 0.1, 0.1)
    assert probabilities.shape == (96, 4)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert np.all(gain >= -1e-12)
    np.testing.assert_allclose(assumed_error, realized_error)


def test_confetti_visible_input_is_invariant_to_masked_dialogue_history():
    turns = [
        {"role": "user", "content_type": "text", "content": "earlier utterance"},
        {"role": "assistant", "content_type": "text", "content": "clarification"},
        {"role": "user", "content_type": "text", "content": "please show order 42"},
        {"role": "assistant", "content_type": "toolUse", "content": "private API reply"},
        {"role": "user", "content_type": "toolResult", "content": "reference output"},
    ]
    masked = [dict(t, content="masked output") if i != 2 else t for i, t in enumerate(turns)]
    original, position = confetti.user_turn(turns)
    observed, new_position = confetti.user_turn(masked)
    assert original == observed == "please show order 42"
    assert position == new_position == 2
    assert confetti.tokens(observed) == {"please": 1, "show": 1, "order": 1, "number": 1}


def test_confetti_dialogue_split_and_nonidentifiability_witness():
    report = confetti.run()
    audit = report["audit"]
    assert sum(f["rows"] for f in report["test_folds"]) == audit["eligible_decisions"]
    assert sum(f["dialogues"] for f in report["test_folds"]) == audit["eligible_dialogues"]
    witness = report["non_identifiability_witness"]
    assert witness["revealing"]["ask"]
    assert not witness["uninformative"]["ask"]
    assert witness["revealing"]["expected_net_utility"] == pytest.approx(0.9)
    assert witness["uninformative"]["expected_net_utility"] == pytest.approx(0.5)
