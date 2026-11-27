"""Replay one-step clarification policies with observed targets and modeled answers.

The published log places the intended referent in its fourth object column on
every retained trial. Reconstructing the listener's screen avoids leaking it.
Only a completed trial updates a word's tracker. Clarifications are never
inserted into the subsequent experimental history.
"""
import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ask_or_act.calibration import TemperatureCalibrator
from ask_or_act.router import (AlwaysActRouter, AlwaysAskRouter, Question,
                               ThresholdRouter, VOIRouter, evaluate)
from ask_or_act.trackers import TRACKERS

OBJECTS = ("blueSquare1", "blueSquare2", "redSquare1", "redSquare2",
           "spottedCircle1", "spottedCircle2", "stripedCircle1", "stripedCircle2")
OBJECT_IDS = {name: index for index, name in enumerate(OBJECTS)}
LAYOUT = ((1, 1), (2, 1), (1, 2), (2, 2))
COSTS = (0., .025, .05, .10, .20, .35, .50)
CHANNELS = ((.10, .10), (.25, .25), (.10, .25))
THRESHOLDS = np.linspace(0., 1., 41)
SHA256 = {"allClicks.csv": "2af17e44ad91df85853ddf93ac04135c32f93339b64c4c2d4591cbd9c36b7fb9",
          "allDrops.csv": "3e3e8e4c3d0b9d7e4d81a92e0f75faa78754c944689a11746763da87fdb417c2"}


@dataclass(frozen=True)
class Trial:
    word: str
    screen: tuple
    target: int
    click: int


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load(data_path):
    directory = Path(data_path)
    sha = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
           for name in SHA256}
    if sha != SHA256:
        raise ValueError("The replay requires the reference TSV files; SHA-256 mismatch.")
    clicks = defaultdict(list)
    for row in read_tsv(directory / "allClicks.csv"):
        clicks[row["gameid"]].append(row)
    completed = sorted(key for key, rows in clicks.items() if len(rows) == 96)
    completed_ids = set(completed)
    words = {}
    for row in read_tsv(directory / "allDrops.csv"):
        if row["gameid"] in completed_ids:
            key = (row["gameid"], int(row["trialNum"]))
            if key in words:
                raise ValueError("Multiple speaker words in one retained trial")
            words[key] = row["text"]
    all_trials, condition_counts, log_target_slots = [], Counter(), Counter()
    for key in completed:
        rows = sorted(clicks[key], key=lambda row: int(row["trialNum"]))
        if [int(row["trialNum"]) for row in rows] != list(range(1, 97)):
            raise ValueError("Unexpected trial sequence")
        trials = []
        condition_counts[rows[0]["condition"]] += 1
        for row in rows:
            screen = {}
            for slot in range(1, 5):
                name = row[f"object{slot}name"]
                xy = tuple(int(row[f"object{slot}listener{axis}"]) for axis in ("X", "Y"))
                screen[xy] = OBJECT_IDS[name]
                if name == row["intendedName"]:
                    log_target_slots[slot] += 1
            candidates = tuple(screen[xy] for xy in LAYOUT)
            if len(set(candidates)) != 4:
                raise ValueError("Duplicate screen object")
            target = OBJECT_IDS[row["intendedName"]]
            click = OBJECT_IDS[row["clickedName"]]
            if target not in candidates or click not in candidates:
                raise ValueError("Target or click absent from displayed candidates")
            if (target == click) != (row["correct"].lower() == "true"):
                raise ValueError("Recorded correctness disagrees with click and target")
            trials.append(Trial(words[(key, int(row["trialNum"]))], candidates, target, click))
        all_trials.append(trials)
    audit = {"sha256": sha, "logged_dyads": len(clicks), "complete_dyads": len(completed),
             "rounds": sum(map(len, all_trials)), "conditions": dict(condition_counts),
             "raw_target_column_counts": dict(log_target_slots)}
    if (len(completed), len(words), audit["rounds"]) != (127, 12192, 12192):
        raise ValueError("Unexpected joint sample")
    return all_trials, audit


def forecast(game, tracker_type):
    tracker = tracker_type(len(OBJECTS))
    probabilities = []
    for trial in game:
        prior = tracker.predict(trial.word, trial.screen)[list(trial.screen)]
        probabilities.append(prior)
        tracker.update(trial.word, trial.target, trial.screen)
    return np.array(probabilities)


def check_timing(games):
    pivot = 31
    sample = games[0]
    altered = [replace(t, target=t.screen[(t.screen.index(t.target) + 1) % 4])
               if i >= pivot else t for i, t in enumerate(sample)]
    clicks_changed = [replace(t, click=t.screen[(t.screen.index(t.click) + 1) % 4]) for t in sample]
    for name, cls in TRACKERS.items():
        base = forecast(sample, cls)
        perturbed = forecast(altered, cls)
        np.testing.assert_array_equal(perturbed[:pivot+1], base[:pivot+1])
        np.testing.assert_array_equal(base, forecast(clicks_changed, cls))
        if name != "stateless" and np.array_equal(base[pivot+1:], perturbed[pivot+1:]):
            raise AssertionError("Learning tracker ignored later feedback")


def questions(noise):
    # Ask explicitly about two named objects. Positions choose the partitions
    # in the listener's display; the speaker need not see the same layout.
    halves = {"name_top_pair": np.array([1, 1, 0, 0]), "name_left_pair": np.array([1, 0, 1, 0])}
    return [Question(key, np.where(np.arange(2) == side[:, None], 1. - noise, noise))
            for key, side in halves.items()]


def crossfit_calibration(probs, target, folds):
    """Fit a single temperature per fold on training dyads only (zero test leakage)."""
    calibrated = np.empty_like(probs)
    temperatures = []
    for fold in range(5):
        train = folds != fold
        cal = TemperatureCalibrator().fit(probs[train], target[train])
        calibrated[~train] = cal.transform(probs[~train])
        temperatures.append(cal.temperature)
    return calibrated, temperatures


def crossfit_threshold(confidence, direct_error, asked_error, folds, cost):
    """Choose a fixed cutoff on the other dyads, including always-act/ask endpoints."""
    selected = np.empty_like(confidence)
    fitted = []
    for fold in range(5):
        train = folds != fold
        training_risk = [np.where(confidence[train] < t, asked_error[train] + cost,
                                  direct_error[train]).mean() for t in THRESHOLDS]
        cutoff = float(THRESHOLDS[np.argmin(training_risk)])
        selected[~train] = cutoff
        fitted.append(cutoff)
    return selected, fitted


def evaluate_questions(probabilities, target, noise, actual_noise):
    menu, true_menu = questions(noise), questions(actual_noise)
    direct = probabilities.argmax(axis=1)
    best_value = np.full(len(target), -np.inf)
    best_id = np.zeros(len(target), dtype=int)
    response_actions = np.zeros((len(target), 2), dtype=int)
    rows = np.arange(len(target))
    for index, q in enumerate(menu):
        # Identity utility: joint utility of each action is the corresponding mass.
        joint = probabilities[:, :, None] * q.likelihood[None, :, :]
        actions = joint.argmax(axis=1)
        values = joint.max(axis=1).sum(axis=1)
        better = values > best_value + 1e-12
        best_value[better] = values[better]
        best_id[better] = index
        response_actions[better] = actions[better]

    conditional_error = response_actions != target[:, None]
    expected_error = np.stack([q.likelihood for q in menu])[best_id, target]
    realized_error = np.stack([q.likelihood for q in true_menu])[best_id, target]
    gain = best_value - probabilities[rows, direct]
    checked = np.linspace(0, len(target)-1, 23, dtype=int)
    for index in checked:
        result = evaluate(probabilities[index], np.eye(4), menu)
        assert result.direct.action == direct[index]
        assert result.best_question.question == menu[best_id[index]].name
        assert result.best_question.response_actions == tuple(response_actions[index])
        assert abs(result.best_question.value - best_value[index]) < 1e-12
        for cost in COSTS:
            assert bool(VOIRouter().choose(result, cost).question) == (gain[index] > cost + 1e-12)
            assert bool(ThresholdRouter(.75).choose(result, cost).question) == (result.confidence < .75)
            assert AlwaysActRouter().choose(result, cost).question is None
            assert AlwaysAskRouter().choose(result, cost).question is not None
    return (gain, (expected_error * conditional_error).sum(axis=1),
            (realized_error * conditional_error).sum(axis=1))


def frontier(rows):
    """Keep distinct non-dominated prediction/interrupt pairs for each answer channel."""
    unique = {}
    for row in rows:
        coordinates = (round(row["error_rate"], 12), round(row["ask_rate"], 12))
        unique.setdefault(coordinates, []).append(
            {"tracker": row["tracker"], "router": row["router"], "c_ask": row["c_ask"]})
    results, lowest_error = [], float("inf")
    for error, ask in sorted(unique, key=lambda k: (k[1], k[0])):
        if error < lowest_error - 1e-12:
            results.append({"error_rate": error, "ask_rate": ask, "settings": unique[(error, ask)]})
            lowest_error = error
    return results


def paired_interval(values, rng):
    means = values.reshape(-1, 96).mean(axis=1)
    replicated = means[rng].mean(axis=1)
    return {"mean": float(means.mean()), "dyad_bootstrap_95": np.quantile(replicated, [.025, .975]).tolist()}


def run(data_path):
    games, audit = load(data_path)
    check_timing(games)
    target = np.array([t.screen.index(t.target) for g in games for t in g])
    click = np.array([t.screen.index(t.click) for g in games for t in g])
    folds = np.repeat(np.arange(len(games)) % 5, 96)
    indices = np.arange(len(target))
    draws = np.random.default_rng(90137).integers(0, len(games), (2000, len(games)))
    audit["screen_target_counts_row_major"] = np.bincount(target).tolist()
    audit["observed_human_error"] = float((click != target).mean())
    scores, rows = {}, []
    contrasts = {"raw": {}, "calibrated": {}}
    contrasts_c20 = {"raw": {}, "calibrated": {}}
    for name, cls in TRACKERS.items():
        raw_probs = np.concatenate([forecast(game, cls) for game in games])
        np.testing.assert_allclose(raw_probs.sum(axis=1), 1., atol=1e-12, rtol=0)
        cal_probs, fitted_temps = crossfit_calibration(raw_probs, target, folds)
        np.testing.assert_allclose(cal_probs.sum(axis=1), 1., atol=1e-12, rtol=0)
        direct_error = (raw_probs.argmax(axis=1) != target).astype(float)
        # Positive temperature scaling preserves argmax ordering (zero change to direct error).
        np.testing.assert_array_equal(cal_probs.argmax(axis=1), raw_probs.argmax(axis=1))
        scores[name] = {
            "target_nll": float(-np.log(np.maximum(raw_probs[indices, target], 1e-300)).mean()),
            "calibrated_target_nll": float(-np.log(np.maximum(cal_probs[indices, target], 1e-300)).mean()),
            "click_nll": float(-np.log(np.maximum(raw_probs[indices, click], 1e-300)).mean()),
            "calibrated_click_nll": float(-np.log(np.maximum(cal_probs[indices, click], 1e-300)).mean()),
            "target_error": float(direct_error.mean()),
            "raw_mean_confidence": float(raw_probs.max(axis=1).mean()),
            "calibrated_mean_confidence": float(cal_probs.max(axis=1).mean()),
            "early_target_error": float(direct_error.reshape(-1, 96)[:, :24].mean()),
            "late_target_error": float(direct_error.reshape(-1, 96)[:, -24:].mean()),
            "fitted_temperatures_by_fold": fitted_temps,
        }
        for cal_label, probs in (("raw", raw_probs), ("calibrated", cal_probs)):
            confidence = probs.max(axis=1)
            for noise, actual_noise in CHANNELS:
                gain, modeled_asked_error, observed_target_asked_error = evaluate_questions(
                    probs, target, noise, actual_noise)
                for cost in COSTS:
                    cutoff, fitted = crossfit_threshold(confidence, direct_error, modeled_asked_error, folds, cost)
                    masks = {"always_act": np.zeros(len(target), bool), "always_ask": np.ones(len(target), bool),
                             "threshold": confidence < cutoff, "voi": gain > cost + 1e-12}
                    losses = {}
                    for router, mask in masks.items():
                        errors = np.where(mask, observed_target_asked_error, direct_error)
                        losses[router] = errors + cost * mask
                        row = {"calibration": cal_label, "tracker": name, "router": router, "noise": noise,
                               "actual_noise": actual_noise, "c_ask": cost, "ask_rate": float(mask.mean()),
                               "error_rate": float(errors.mean()), "success_rate": float(1-errors.mean()),
                               "total_cost": float(losses[router].mean())}
                        if router == "threshold":
                            row["training_cutoffs_by_fold"] = fitted
                        if abs(row["error_rate"] + cost * row["ask_rate"] - row["total_cost"]) > 1e-12:
                            raise AssertionError("Risk decomposition failed")
                        rows.append(row)
                    if noise == actual_noise == .10 and cost == .10:
                        contrasts[cal_label][name] = {b: paired_interval(losses["voi"]-losses[b], draws)
                                                      for b in ["always_act", "always_ask", "threshold"]}
                    if noise == actual_noise == .10 and cost == .20:
                        contrasts_c20[cal_label][name] = {b: paired_interval(losses["voi"]-losses[b], draws)
                                                          for b in ["always_act", "always_ask", "threshold"]}
    pareto = [{"calibration": cal_label, "noise": n, "actual_noise": a, "points": frontier(
        [r for r in rows if r["calibration"] == cal_label and r["noise"] == n and r["actual_noise"] == a])}
        for cal_label in ("raw", "calibrated") for n, a in CHANNELS]
    representative = [r for r in rows if r["noise"] == r["actual_noise"] == r["c_ask"] == .10]
    return {"audit": audit, "tracker_scores": scores, "rows": rows, "pareto": pareto,
            "representative": representative, "representative_voi_minus_comparator": contrasts,
            "representative_c20_voi_minus_comparator": contrasts_c20,
            "limitations": ["Only the word, displayed options, intended object, and listener click are observed.",
                            "Answers are hypothetical independent noisy binary responses, scored analytically.",
                            "History remains as logged after every policy decision; long-run intervention effects are unidentified.",
                            "Tracker defaults are fixed engineering settings; calibrated regime adds 1-parameter 5-fold cross-fitted temperature scaling on training dyads.",
                            "Bootstrap samples dyads with the cross-fitted cutoffs and temperatures held fixed."]}

