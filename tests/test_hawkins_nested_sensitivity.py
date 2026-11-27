"""Sensitivity at matched 10% reply noise and 0.10 query cost on locked Hawkins data.

Each outer held-out dyad is excluded from every step of cutoff training. On the
four remaining folds, four-way inner cross-fitting supplies training confidences
and post-query losses. Intervals resample dyads conditional on the fitted policy.
Run with `python -m pytest -q -s tests/test_hawkins_nested_sensitivity.py`.
"""

import numpy as np
import pytest

from ask_or_act import TRACKERS, TemperatureCalibrator
from benchmarks import hawkins


def inner_training_predictions(raw, targets, folds, outer_fold):
    train = folds != outer_fold
    training_folds = folds[train]
    predictions = np.empty_like(raw[train])
    for inner_fold in np.unique(training_folds):
        fit = train & (folds != inner_fold)
        calibrator = TemperatureCalibrator().fit(raw[fit], targets[fit])
        predictions[training_folds == inner_fold] = calibrator.transform(raw[folds == inner_fold])
    return predictions


@pytest.mark.parametrize(
    "tracker_name,expected_cutoffs,expected_delta",
    [
        ("count", [0.7] * 5, [-0.0028789370, -0.0048968586, -0.0007871965]),
        ("contextual", [0.625, 0.625, 0.625, 0.525, 0.625],
         [-0.0034776903, -0.0054297900, -0.0015748031]),
        ("two_timescale", [0.725, 0.7, 0.7, 0.725, 0.7],
         [-0.0065370735, -0.0090389190, -0.0038053642]),
    ],
)
def test_nested_hawkins_threshold_sensitivity(hawkins_games, tracker_name, expected_cutoffs, expected_delta):
    games, _ = hawkins_games
    folds = np.repeat(np.arange(len(games)) % 5, 96)
    targets = np.array([trial.screen.index(trial.target) for game in games for trial in game])
    raw = np.concatenate([hawkins.forecast(game, TRACKERS[tracker_name]) for game in games])
    direct_error = raw.argmax(axis=1) != targets
    outer_predictions, _ = hawkins.crossfit_calibration(raw, targets, folds)
    cost = 0.10
    gain, asked_error, _ = hawkins.evaluate_questions(outer_predictions, targets, 0.10, 0.10)
    voi_loss = np.where(gain > cost + 1e-12, asked_error + cost, direct_error)
    threshold_loss = np.empty(len(targets))
    cutoffs = []
    for outer_fold in range(5):
        train = folds != outer_fold
        inner = inner_training_predictions(raw, targets, folds, outer_fold)
        _, inner_asked_error, _ = hawkins.evaluate_questions(inner, targets[train], 0.10, 0.10)
        confidence = inner.max(axis=1)
        losses = [
            np.where(confidence < value, inner_asked_error + cost, direct_error[train]).mean()
            for value in hawkins.THRESHOLDS
        ]
        cutoff = hawkins.THRESHOLDS[np.argmin(losses)]
        cutoffs.append(cutoff)
        held_ask = outer_predictions[~train].max(axis=1) < cutoff
        threshold_loss[~train] = np.where(held_ask, asked_error[~train] + cost, direct_error[~train])

    rng = np.random.default_rng(90137)
    resamples = rng.integers(0, len(games), (2000, len(games)))
    contrast = hawkins.paired_interval(voi_loss - threshold_loss, resamples)
    estimates = [contrast["mean"], *contrast["dyad_bootstrap_95"]]
    np.testing.assert_allclose(cutoffs, expected_cutoffs, rtol=0, atol=1e-8)
    np.testing.assert_allclose(estimates, expected_delta, rtol=0, atol=1e-8)
    print(f"{tracker_name}: VOI {voi_loss.mean():.8f}, nested threshold {threshold_loss.mean():.8f}, "
          f"delta {estimates[0]:.8f} [{estimates[1]:.8f}, {estimates[2]:.8f}]")
