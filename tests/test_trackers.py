"""Check the public behavior of all trackers and the two evidence timescales."""

import numpy as np
import pytest

from ask_or_act import TRACKERS, PositiveCountTracker, TwoTimescalePRDTracker


@pytest.mark.parametrize("name", TRACKERS)
def test_mask_and_history_are_scoped_to_display_and_alias(name):
    tracker = TRACKERS[name](4)
    np.testing.assert_allclose(tracker.predict("alias", [3, 1]), [0, 0.5, 0, 0.5])
    for _ in range(4):
        tracker.update("alias", 1, [3, 1])
    forecast = tracker.predict("alias", [0, 1, 3])
    assert forecast.sum() == pytest.approx(1)
    assert forecast[2] == 0
    if name == "stateless":
        np.testing.assert_allclose(forecast, [1 / 3, 1 / 3, 0, 1 / 3])
    else:
        assert forecast[1] > max(forecast[0], forecast[3])
    np.testing.assert_allclose(tracker.predict("new"), np.full(4, 0.25))


def test_confirmed_target_gains_odds_over_undisplayed_objects():
    tracker = TwoTimescalePRDTracker(4, strength=1.4, alpha=0.0)
    tracker.update("alias", 2, [0, 2])
    forecast = tracker.predict("alias")
    assert forecast[2] > forecast[1]
    np.testing.assert_allclose(forecast[2] / forecast[[0, 1, 3]], np.exp(1.4))


@pytest.mark.parametrize("alpha", [0.0, 0.2])
def test_new_session_discards_fast_evidence_and_uses_slow_mixture(alpha):
    tracker = TwoTimescalePRDTracker(3, strength=1.25, alpha=alpha)
    uniform = np.full(3, 1.0 / 3.0)
    tracker.update("alias", 2, [0, 2])
    current = tracker.predict("alias")
    expected_prior = (1.0 - alpha) * uniform + alpha * current
    tracker.reset_session()
    np.testing.assert_allclose(tracker.predict("alias"), expected_prior)
    assert tracker.predict("alias")[2] < current[2]
    # A new observation starts with zero fast evidence and the persisted slow prior.
    tracker.update("alias", 0, [0, 1])
    expected = expected_prior * [np.exp(1.25), 1.0, 1.0]
    np.testing.assert_allclose(tracker.predict("alias"), expected / expected.sum())


def test_count_tracker_only_adds_to_confirmed_target_and_keeps_history():
    tracker = PositiveCountTracker(3, mass=2)
    tracker.update("word", 1, [0, 1])
    tracker.update("word", 1, [1, 2])
    tracker.reset_session()
    np.testing.assert_allclose(tracker.predict("word"), [0.25, 0.5, 0.25])


@pytest.mark.parametrize("name", TRACKERS)
def test_invalid_target_does_not_modify_existing_state(name):
    tracker = TRACKERS[name](4)
    tracker.update("alias", 2, [0, 2])
    before = tracker.predict("alias")
    with pytest.raises(ValueError):
        tracker.update("alias", 1, [0, 2])
    np.testing.assert_array_equal(tracker.predict("alias"), before)


@pytest.mark.parametrize("candidates", [[], [1, 1], [4], [-1], [[2]], [1.5]])
def test_invalid_candidate_sets_rejected(candidates):
    tracker = PositiveCountTracker(4)
    with pytest.raises(ValueError):
        tracker.predict("alias", candidates)


def test_long_repeated_evidence_stays_finite():
    tracker = TwoTimescalePRDTracker(4, strength=100, gamma=1.0, alpha=0.1)
    for _ in range(40):
        tracker.update("alias", 2, [1, 2])
    forecasts = tracker.predict("alias")
    assert np.isfinite(forecasts).all()
    assert forecasts.sum() == pytest.approx(1)
    assert forecasts.argmax() == 2
