"""Learn a person's workspace aliases locally. Run with --demo for a scripted session."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ask_or_act import Question, TemperatureCalibrator, TwoTimescalePRDTracker, VOIRouter, evaluate


WORKSPACES = ("docs", "code", "data")
UTILITIES = np.eye(len(WORKSPACES))  # 1 for selecting the intended workspace, 0 otherwise.
CONFIRM = Question("Which workspace?", np.eye(len(WORKSPACES)))  # Assumes a reliable reply.


def show_turn(alias, tracker, calibrator, router, cost):
    prior = calibrator.transform(tracker.predict(alias))
    evaluation = evaluate(prior, UTILITIES, [CONFIRM])
    decision = router.choose(evaluation, cost)
    gain = evaluation.best_question.value - evaluation.direct.value
    scores = ", ".join(f"{name}={p:.2f}" for name, p in zip(WORKSPACES, prior))
    print(f"{alias!r}: {scores} | expected gain from asking {gain:.3f}, cost {cost:.3f}")
    if decision.question:
        print(f"ASK: {decision.question} ({'/'.join(WORKSPACES)})")
    else:
        print(f"ACT: select {WORKSPACES[decision.action]} (simulation only)")
    return decision


def record_reply(alias, reply, tracker, decision):
    target = WORKSPACES.index(reply)
    if decision.question:
        print(f"After reply: select {WORKSPACES[decision.response_actions[target]]}")
    tracker.update(alias, target)
    print(f"Learned from explicit feedback: {alias!r} meant {reply}.\n")


def run_demo(tracker, calibrator, router, cost):
    alias = "lab"
    for session in (1, 2):
        if session == 2:
            tracker.reset_session()
            print("New session: recent evidence cleared; the slower alias prior carries over.")
        print(f"Session {session}")
        for intended in (("code", "code", "code") if session == 1 else ("docs", "docs")):
            decision = show_turn(alias, tracker, calibrator, router, cost)
            print(f"Scripted user {'reply' if decision.question else 'feedback'}: {intended}")
            record_reply(alias, intended, tracker, decision)


def run_interactively(tracker, calibrator, router, cost):
    print("Type a workspace alias, :reset for a new session, or :quit to exit.")
    try:
        while True:
            alias = input("alias> ").strip().casefold()
            if alias == ":quit":
                return
            if alias == ":reset":
                tracker.reset_session()
                print("New session: recent evidence cleared; the slower alias prior carries over.")
                continue
            if not alias:
                continue
            decision = show_turn(alias, tracker, calibrator, router, cost)
            prompt = "reply> " if decision.question else "Optional feedback (actual workspace)> "
            while True:
                reply = input(prompt).strip().casefold()
                if reply == ":quit":
                    return
                if not reply:
                    print("No feedback recorded.\n")
                    break
                if reply in WORKSPACES:
                    record_reply(alias, reply, tracker, decision)
                    break
                print(f"Use {', '.join(WORKSPACES)} or press Enter to skip.")
    except (EOFError, KeyboardInterrupt):
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the scripted session without input")
    parser.add_argument("--cost", type=float, default=0.30, help="question cost in reward units")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="use a temperature fitted on separate feedback; 1 leaves probabilities unchanged")
    args = parser.parse_args()
    if not np.isfinite(args.cost) or args.cost < 0:
        parser.error("--cost must be finite and nonnegative")
    if not np.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive")
    tracker = TwoTimescalePRDTracker(len(WORKSPACES))
    calibrator = TemperatureCalibrator(temperature=args.temperature)
    router = VOIRouter()
    run = run_demo if args.demo else run_interactively
    run(tracker, calibrator, router, args.cost)


if __name__ == "__main__":
    main()
