"""Temperature changes dispersion inside the observed support."""

import numpy as np
import pytest

from ask_or_act import TemperatureCalibrator, calibrate_probs


@pytest.mark.parametrize("probs", [[0.3, 0, 0.7], [[1, 0, 0], [0.2, 0.3, 0.5]]])
def test_identity_returns_independent_copy(probs):
    original = np.array(probs, dtype=float)
    output = calibrate_probs(original, 1.0)
    np.testing.assert_array_equal(output, original)
    assert not np.shares_memory(output, original)


@pytest.mark.parametrize("temperature", [0.25, 0.5, 2.0, 8.0])
def test_calibration_matches_power_rule_preserving_mask_and_ranking(temperature):
    probabilities = np.array([[0.0, 0.6, 0.4], [0.25, 0.0, 0.75]])
    powered = probabilities ** (1.0 / temperature)
    result = calibrate_probs(probabilities, temperature)
    np.testing.assert_allclose(result, powered / powered.sum(axis=1, keepdims=True))
    np.testing.assert_array_equal(result == 0, probabilities == 0)
    np.testing.assert_array_equal(result.argmax(axis=1), probabilities.argmax(axis=1))
    original_peaks = probabilities.max(axis=1)
    if temperature < 1.0:
        assert np.all(result.max(axis=1) > original_peaks)
    else:
        assert np.all(result.max(axis=1) < original_peaks)


def test_fit_selects_an_interior_temperature_minimizing_nll():
    # Odds 4:1 raised to 1/2 yield 2:1, exactly the empirical label odds.
    observations = np.tile([0.8, 0.2, 0.0], (6, 1))
    targets = np.array([0, 0, 0, 0, 1, 1])
    grid = [0.5, 1.0, 2.0, 4.0]
    calibrator = TemperatureCalibrator(grid=grid).fit(observations, targets)
    assert calibrator.temperature == 2.0
    transformed = calibrator.transform(observations)
    np.testing.assert_allclose(transformed[0], [2 / 3, 1 / 3, 0])
    loss = -np.log(transformed[np.arange(len(targets)), targets]).mean()
    for temperature in grid:
        powered = observations ** (1.0 / temperature)
        normalized = powered / powered.sum(axis=1, keepdims=True)
        assert loss <= -np.log(normalized[np.arange(len(targets)), targets]).mean() + 1e-12


@pytest.mark.parametrize("temperature", [0, -2, np.inf, np.nan])
def test_invalid_temperature_rejected_by_both_entry_points(temperature):
    with pytest.raises(ValueError):
        calibrate_probs([0.2, 0.8], temperature)
    with pytest.raises(ValueError):
        TemperatureCalibrator(temperature)


@pytest.mark.parametrize("probs", [[], [0, 0], [0.8, 0.3], [1.1, -0.1], [0.4, np.nan],
                                   [[[0.5, 0.5]]]])
def test_invalid_distribution_rejected(probs):
    with pytest.raises(ValueError):
        calibrate_probs(probs, 0.5)


@pytest.mark.parametrize("targets", [[], [0], [0, 2], [-1, 0], [[0], [1]]])
def test_invalid_target_shape_or_range_rejected(targets):
    with pytest.raises(ValueError):
        TemperatureCalibrator().fit([[0.5, 0.5], [0.3, 0.7]], targets)


@pytest.mark.parametrize("grid", [[], [0.5, -1], [np.nan]])
def test_invalid_fit_grid_rejected(grid):
    with pytest.raises(ValueError):
        TemperatureCalibrator(grid=grid)
