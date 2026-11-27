"""Controlled requests to choose a tool and a workspace under private user aliases."""

from dataclasses import dataclass

import numpy as np

from ask_or_act.router import Question, evaluate
from ask_or_act.trackers import TRACKERS, softmax


SERVICES = (
    (("post_chat", "send_email", "append_ticket"), ("atlas", "birch"),
     ("send the regular update", "send the follow-up")),
    (("restart_service", "promote_release", "rerun_job"), ("staging", "production"),
     ("run the usual recovery", "apply the fallback")),
    (("reschedule_meeting", "send_handoff", "reassign_issue"), ("sales", "support"),
     ("move the weekly handoff", "route the weekly exception")),
)
N = 6  # the local action slot is 2*tool + workspace
COSTS = (0., .05, .20, .50, 1., 2.)
THRESHOLDS = np.linspace(0., 1., 101)
TEMPERATURES = (.5, .7, 1., 1.4, 2., 3.)
LAYOUTS = {"tool": np.arange(N) // 2, "workspace": np.arange(N) % 2, "full_id": np.arange(N)}
LOW_RISK, HIGH_RISK = .5, 3.


def channels(quality):
    """P(answer | intent). Different questions have different reply alphabets."""
    accuracies = {"tool": .9, "workspace": .93, "full_id": .56}
    if quality == "distracted":
        accuracies = {"tool": .62, "workspace": .63, "full_id": .32}
    result = {}
    for name, slots in LAYOUTS.items():
        k = slots.max() + 1
        accuracy = accuracies[name]
        matrix = np.full((N, k), (1. - accuracy) / (k - 1))
        matrix[np.arange(N), slots] = accuracy
        result[name] = matrix
    return result


CHANNELS = {k: channels(k) for k in ("focused", "distracted")}
QUESTIONS = {k: [Question(name, m) for name, m in value.items()] for k, value in CHANNELS.items()}


@dataclass
class Turn:
    user: int
    session: int
    drifting: bool
    family: int
    key: str
    ids: np.ndarray
    target: int
    quality: str
    risk: float
    utilities: np.ndarray
    # A pairing draw shared across methods (never shown before choosing).
    response_draw: float


def generate(seed, n_users):
    rng = np.random.default_rng(seed)
    traces = []
    for user in range(n_users):
        drifting = user % 2 == 1
        heads = rng.integers(N, size=(len(SERVICES), 2))
        strengths = rng.uniform(5., 15., size=heads.shape)
        turns = []
        for session in range(3):
            if session and drifting:
                switches = rng.random(heads.shape) < .8
                heads = (heads + switches * rng.integers(1, N, size=heads.shape)) % N
            for _ in range(24):
                family, alias = int(rng.integers(len(SERVICES))), int(rng.integers(2))
                ids = rng.choice(N, rng.integers(3, N + 1), replace=False)
                head = heads[family, alias]
                w = np.where(ids == head, strengths[family, alias], 1.)
                target = int(rng.choice(ids, p=w / w.sum()))
                # The risk level and question noise are independent of the target.
                high_prob = .68 if family == 1 else .23
                risk = HIGH_RISK if rng.random() < high_prob else LOW_RISK
                quality = "focused" if rng.random() < .60 else "distracted"
                mismatch_tool = LAYOUTS["tool"][:, None] != LAYOUTS["tool"][None, :]
                mismatch_space = LAYOUTS["workspace"][:, None] != LAYOUTS["workspace"][None, :]
                harm = risk * (.6 * mismatch_tool + .6 * mismatch_space)
                # A wrong execution on an elevated workspace costs more.
                harm *= (1. + .4 * (LAYOUTS["workspace"] == 1))[:, None]
                turns.append(Turn(user, session, drifting, family, SERVICES[family][2][alias],
                                  ids, target, quality, risk, -harm, rng.random()))
        traces.append(turns)
    return traces


def predictions(traces, factory):
    dist = []
    for turns in traces:
        tracker = factory(N)
        session = None
        for turn in turns:
            if turn.session != session:
                tracker.reset_session()
                session = turn.session
            dist.append(tracker.predict(turn.key, turn.ids))
            tracker.update(turn.key, turn.target, turn.ids)
    return dist


def calibrate(raw, turns):
    losses = []
    for temperature in TEMPERATURES:
        probs = [scale(p, t.ids, temperature)[t.target] for p, t in zip(raw, turns)]
        losses.append(float(-np.mean(np.log(np.maximum(probs, 1e-300)))))
    return TEMPERATURES[int(np.argmin(losses))]


def scale(p, ids, temperature):
    if temperature == 1:
        return p
    result = np.zeros_like(p)
    result[ids] = softmax(np.log(np.maximum(p[ids], 1e-300)) / temperature)
    return result


def outcome_table(turns, raw, temperature, miscalibrated=False):
    rows = []
    for t, distribution in zip(turns, raw):
        p = scale(distribution, t.ids, temperature)
        assumed = "focused" if miscalibrated else t.quality
        account = evaluate(p, t.utilities[t.ids], QUESTIONS[assumed])
        candidate = account.best_question
        direct = t.ids[account.direct.action]
        real_channel = CHANNELS[t.quality][candidate.question][t.target]
        response = int(np.searchsorted(real_channel.cumsum(), t.response_draw, side="right"))
        answered = t.ids[candidate.response_actions[min(response, len(real_channel) - 1)]]
        rows.append([account.confidence, candidate.value - account.direct.value,
                     direct != t.target, answered != t.target, -t.utilities[direct, t.target],
                     -t.utilities[answered, t.target], answered == direct,
                     t.user, t.drifting, t.risk == HIGH_RISK, t.quality == "distracted",
                     assumed == "distracted"])
    return np.asarray(rows, dtype=float)


def gates(table, c, threshold, split_threshold, risk_quality_threshold):
    confidence, gain = table[:, :2].T
    group = (2 * table[:, 9] + table[:, 11]).astype(int)
    return {"act": np.zeros(len(table), bool), "ask": np.ones(len(table), bool),
            "threshold": confidence < threshold, "voi": gain > c + 1e-12,
            "risk_threshold": confidence < np.where(table[:, 9], split_threshold[1], split_threshold[0]),
            "risk_quality_threshold": confidence < np.asarray(risk_quality_threshold)[group]}


def loss(table, ask, c):
    return np.where(ask, table[:, 5], table[:, 4]) + c * ask


def tune(table, c):
    averages = [loss(table, table[:, 0] < tau, c).mean() for tau in THRESHOLDS]
    return float(THRESHOLDS[np.argmin(averages)])


def metrics(table, ask, c):
    err = np.where(ask, table[:, 3], table[:, 2])
    return {"error_rate": float(err.mean()), "success_rate": float(1-err.mean()),
            "ask_rate": float(ask.mean()), "total_cost": float(loss(table, ask, c).mean()),
            "same_action_after_reply_per_turn": float((ask * table[:, 6]).mean())}


def paired_ci(table, left, right, c):
    # Users, rather than dependent turns, are independent simulation units.
    delta = loss(table, left, c) - loss(table, right, c)
    users = table[:, 7].astype(int)
    values = np.bincount(users, weights=delta) / np.bincount(users)
    draws = np.random.default_rng(99067).choice(values, (2500, len(values))).mean(axis=1)
    return [float(values.mean()), *map(float, np.quantile(draws, [.025, .975]))]


def pareto(rows):
    keep = []
    for item in rows:
        competitors = [r for r in rows if r["c_ask"] == item["c_ask"] and r["stress"] == item["stress"]]
        axes = ("ask_rate", "error_rate", "total_cost")
        if not any(all(r[k] <= item[k] + 1e-12 for k in axes)
                   and any(r[k] < item[k] - 1e-12 for k in axes) for r in competitors):
            keep.append({k: item[k] for k in ("tracker", "router", "stress", "c_ask", *axes)})
    return keep


def run():
    dev_traces = generate(811319, 40)
    test_traces = generate(494129, 80)
    dev = [t for user in dev_traces for t in user]
    test = [t for user in test_traces for t in user]
    rows, contrasts, settings = [], [], {}
    for name, factory in TRACKERS.items():
        d, h = predictions(dev_traces, factory), predictions(test_traces, factory)
        temperature = calibrate(d, dev)
        training = outcome_table(dev, d, temperature)
        settings[name] = {"temperature": temperature, "thresholds": {}}
        for stress in ("matched", "overconfident_answers"):
            held = outcome_table(test, h, temperature, stress != "matched")
            for c in COSTS:
                th = tune(training, c)
                sth = [tune(training[training[:, 9] == flag], c) for flag in (0., 1.)]
                qth = [tune(training[(training[:, 9] == flag) & (training[:, 11] == noise)], c)
                       for flag in (0., 1.) for noise in (0., 1.)]
                settings[name]["thresholds"][str(c)] = {"pooled": th, "by_risk": sth, "by_risk_and_quality": qth}
                gate = gates(held, c, th, sth, qth)
                for router, flag in gate.items():
                    item = dict(tracker=name, router=router, stress=stress, c_ask=c, **metrics(held, flag, c))
                    item["strata"] = {label: metrics(held[mask], flag[mask], c) for label, mask in
                                      (("stable", held[:,8] == 0), ("drifting", held[:,8] == 1),
                                       ("low_risk", held[:,9] == 0), ("high_risk", held[:,9] == 1),
                                       ("focused", held[:,10] == 0), ("distracted", held[:,10] == 1))}
                    rows.append(item)
                for baseline in ("act", "ask", "threshold", "risk_threshold", "risk_quality_threshold"):
                    contrasts.append(dict(tracker=name, stress=stress, c_ask=c, baseline=baseline,
                                          voi_minus_baseline_cost_ci=paired_ci(held, gate["voi"], gate[baseline], c)))
    return dict(design=dict(source="controlled simulation", dev_users=40, test_users=80, turns_per_user=72,
                            test_turns=len(test), dev_seed=811319, test_seed=494129, costs=COSTS,
                            intent_space=SERVICES, temperature_grid=TEMPERATURES,
                            threshold_grid_points=len(THRESHOLDS)),
                settings=settings, rows=rows, pareto=pareto(rows), paired_contrasts=contrasts)
