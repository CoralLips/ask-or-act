"""Route a closed-set intent classification from plain probabilities or Chat Completions JSON.

The token adapter expects a one-token choice from A/B/C and the scores for all
three labels at that position. Truncated or open-ended completions need a different
scorer. The example runs offline; no provider or SDK is required.
"""

from collections.abc import Mapping
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ask_or_act import Question, TemperatureCalibrator, VOIRouter


LABELS = {"A": "docs", "B": "code", "C": "data"}


def candidate_probs_from_chat(response: Mapping, *, max_outside_mass=0.01):
    """Read one Chat Completions response decoded as JSON (or SDK model_dump()).

    Permit conditioning on the three declared labels only if they jointly carry
    at least 1 - max_outside_mass of the original next-token distribution.
    On failure the caller can ask for clarification or obtain exhaustive scores.
    """
    if not 0 <= max_outside_mass < 1:
        raise ValueError("max_outside_mass must lie in [0,1)")
    try:
        tokens = response["choices"][0]["logprobs"]["content"]
        if len(tokens) != 1 or tokens[0]["token"] not in LABELS:
            raise ValueError("expected a single A/B/C decision token")
        entries = tokens[0]["top_logprobs"]
        weights = {}
        for entry in entries:
            label = entry["token"]
            if label in LABELS:
                logp = float(entry["logprob"])
                if not math.isfinite(logp) or logp > 0 or label in weights:
                    raise ValueError("invalid or duplicate candidate log probability")
                weights[label] = math.exp(logp)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("expected choices[0].logprobs.content with top_logprobs") from exc
    if weights.keys() != LABELS.keys():
        raise ValueError("top_logprobs omits at least one candidate; request complete candidate scores")
    mass = math.fsum(weights.values())
    if mass < 1 - max_outside_mass - 1e-9 or mass > 1 + 1e-9 or mass == 0:
        raise ValueError(f"candidate probability mass {mass:.4f} is outside the accepted range")
    return {intent: weights[label] / mass for label, intent in LABELS.items()}


def route(candidate_probs: Mapping[str, float], calibrator: TemperatureCalibrator, *, cost=0.25):
    """Accept normalized intent probabilities in any key order; return the core Decision."""
    if set(candidate_probs) != set(LABELS.values()):
        raise ValueError("expected one probability for each of docs, code, and data")
    prior = calibrator.transform([candidate_probs[intent] for intent in LABELS.values()])
    utilities = np.eye(len(prior))  # 1 for selecting the intended workspace.
    question = Question("Which workspace?", np.eye(len(prior)))  # Explicit, accurate answers assumed.
    return VOIRouter().decide(prior, utilities, [question], c_ask=cost)


def main():
    # Replace this dict with your client's decoded JSON (logprobs=True, top_logprobs >= 3).
    # k >= 3 alone does not guarantee the labels appear. Keep token spelling exact.
    mock_response = {"choices": [{"logprobs": {"content": [{
        "token": "B",
        "top_logprobs": [{"token": label, "logprob": math.log(probability)}
                         for label, probability in zip(LABELS, (0.2, 0.55, 0.25))],
    }]}}]}
    # In a deployed classifier fit temperature on separate labeled decisions first.
    calibrator = TemperatureCalibrator(temperature=1.0)
    intents = tuple(LABELS.values())
    for source, probabilities in (("chat logprobs", candidate_probs_from_chat(mock_response)),
                                  ("intent scorer", {"code": 0.9, "data": 0.05, "docs": 0.05})):
        decision = route(probabilities, calibrator)
        action = f"ASK: {decision.question}" if decision.question else f"ACT: {intents[decision.action]}"
        print(f"{source}: {action} | expected net utility {decision.value:.3f}")


if __name__ == "__main__":
    main()
