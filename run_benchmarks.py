"""Run the stage-1 independent benchmark checks from a clean checkout."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from ask_or_act.calibration import TemperatureCalibrator, calibrate_probs
from ask_or_act.router import AlwaysActRouter, AlwaysAskRouter, Question, ThresholdRouter, VOIRouter
from ask_or_act.trackers import TRACKERS, TwoTimescalePRDTracker
from benchmarks import agent


ROOT = Path(__file__).resolve().parent
DEFAULT_HAWKINS = ROOT.parent / "paper2-prd-model" / "data" / "hawkins_exp2"


def check_kernel():
    # Exhaust every conditional policy independently of the matrix optimizer.
    rng = np.random.default_rng(9351)
    for _ in range(30):
        p = rng.dirichlet([1., 1., 1.])
        u = rng.normal(size=(4, 3))
        qs = [Question(str(i), rng.dirichlet(np.ones(k), size=len(p))) for i, k in enumerate((2, 3))]
        direct = max(u @ p)
        cost = rng.random()
        exhaustive = [direct]
        for q in qs:
            for acts in itertools.product(range(len(u)), repeat=q.likelihood.shape[1]):
                # Explicit summation over states and answers, no optimizer code.
                reward = sum(p[s] * q.likelihood[s, j] * u[a, s]
                             for j, a in enumerate(acts) for s in range(len(p)))
                exhaustive.append(reward - cost)
        assert np.isclose(VOIRouter().decide(p, u, qs, cost).value, max(exhaustive))
    p = [.5, .5]
    u = np.eye(2)
    qs = [Question("silence", [[1., 0.], [1., 0.]]), Question("which", np.eye(2))]
    assert VOIRouter().decide(p, u, qs, .5).question is None
    assert VOIRouter().decide(p, u, qs, .49).question == "which"
    assert AlwaysActRouter().decide(p, u, qs, 0.).question is None
    assert AlwaysAskRouter().decide(p, u, qs, 99.).response_actions == (0, 1)
    assert ThresholdRouter(.50).decide(p, u, qs, .01).question is None
    for factory in TRACKERS.values():
        tracker = factory(4)
        for i in range(15):
            before = tracker.predict("mine", [0, 2, 3])
            np.testing.assert_allclose(before.sum(), 1.)
            assert before[1] == 0.
            tracker.update("mine", 2, [0, 2, 3])
        np.testing.assert_allclose(tracker.predict("new", [1, 3]), [0., .5, 0., .5])
        if isinstance(tracker, TwoTimescalePRDTracker):
            np.testing.assert_raises(ValueError, tracker.update, "mine", 1, [0, 3])
            # Regression check: confirmed target (2) must strictly outrank undisplayed ID (1).
            full_pred = tracker.predict("mine")
            assert full_pred[2] > full_pred[1], "confirmed target must strictly outrank undisplayed ID"
            learned = tracker.priors["mine"].copy()
            tracker.reset_session()
            np.testing.assert_allclose(tracker.predict("mine"), learned)
            assert tracker.predict("mine")[2] > tracker.predict("mine")[1]
    # Calibration identities: T=1 identity, exact zero-mask preservation, sharpening/softening, validation.
    masked = np.array([0.4, 0.0, 0.3, 0.3])
    np.testing.assert_allclose(calibrate_probs(masked, 1.0), masked, atol=1e-14)
    sharper = calibrate_probs(masked, 0.5)
    assert sharper[1] == 0.0 and sharper[0] > masked[0] and np.isclose(sharper.sum(), 1.0)
    softer = calibrate_probs(masked, 2.0)
    assert softer[1] == 0.0 and softer[0] < masked[0] and np.isclose(softer.sum(), 1.0)
    np.testing.assert_raises(ValueError, calibrate_probs, masked, 0.0)
    np.testing.assert_raises(ValueError, calibrate_probs, masked, -1.0)
    underconf = np.tile([0.45, 0.25, 0.15, 0.15], (40, 1))
    cal = TemperatureCalibrator().fit(underconf, np.zeros(40, dtype=int))
    assert cal.temperature < 1.0 and cal.transform(underconf[0])[0] > 0.85
    # The materialized replay gates must match the actual public router classes.
    traces = agent.generate(789721, 1)
    raw = agent.predictions(traces, TRACKERS["contextual"])
    table = agent.outcome_table(traces[0], raw, 1.)
    for n, t in enumerate(traces[0]):
        c = .2
        rg = [.3, .5, .75, .85]
        gates = agent.gates(table[n:n+1], c, .73, (.55, .90), rg)
        policies = {"act": AlwaysActRouter(), "ask": AlwaysAskRouter(), "voi": VOIRouter(),
                    "threshold": ThresholdRouter(.73),
                    "risk_threshold": ThresholdRouter(.9 if t.risk == agent.HIGH_RISK else .55),
                    "risk_quality_threshold": ThresholdRouter(rg[2 * int(t.risk == agent.HIGH_RISK)
                                                                  + int(t.quality == "distracted")])}
        for name, router in policies.items():
            decision = router.decide(raw[n], t.utilities[t.ids], agent.QUESTIONS[t.quality], c)
            assert gates[name][0] == (decision.question is not None)


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path, rows):
    keys = [k for k, value in rows[0].items() if not isinstance(value, (list, dict, tuple))]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate_agent(data):
    assert data["design"]["test_turns"] == data["design"]["test_users"] * data["design"]["turns_per_user"]
    assert len(data["rows"]) == len(agent.COSTS) * len(TRACKERS) * 6 * 2
    for row in data["rows"]:
        assert abs(row["success_rate"] + row["error_rate"] - 1) < 1e-12
        assert 0 <= row["same_action_after_reply_per_turn"] <= row["ask_rate"] <= 1
        assert row["total_cost"] + 1e-12 >= row["c_ask"] * row["ask_rate"]
        if row["router"] == "act":
            assert row["ask_rate"] == 0
        if row["router"] == "ask":
            assert row["ask_rate"] == 1
    assert data["pareto"] == agent.pareto(data["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("both", "agent", "hawkins", "confetti", "check"), default="both")
    parser.add_argument("--hawkins-data", type=Path, default=DEFAULT_HAWKINS)
    parser.add_argument("--confetti-data", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    check_kernel()
    print("Kernel checks passed, including exhaustive decision policies and route parity.")
    if args.only == "check":
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.only in ("both", "agent"):
        result = agent.run()
        validate_agent(result)
        write_json(args.output / "agent.json", result)
        write_csv(args.output / "agent_routes.csv", result["rows"])
        write_csv(args.output / "agent_pareto.csv", result["pareto"])
        print(f"Agent benchmark: {result['design']['test_turns']} held-out requests.")
    if args.only in ("both", "hawkins"):
        # Defer loading the external data reader to support the standalone audit.
        from benchmarks import hawkins
        result = hawkins.run(args.hawkins_data)
        write_json(args.output / "hawkins.json", result)
        write_csv(args.output / "hawkins_routes.csv", result["rows"])
        frontier = [{"calibration": group["calibration"], "noise": group["noise"], "actual_noise": group["actual_noise"],
                     "error_rate": point["error_rate"], "ask_rate": point["ask_rate"], **setting}
                    for group in result["pareto"] for point in group["points"] for setting in point["settings"]]
        write_csv(args.output / "hawkins_pareto.csv", frontier)
        print(f"Hawkins replay: {len(result['rows'])} policies and conditions scored.")
    if args.only == "confetti":
        from benchmarks import confetti
        write_json(args.output / "confetti.json", confetti.run(args.confetti_data))
        print("ConFETTI transcript audit completed.")


if __name__ == "__main__":
    main()
