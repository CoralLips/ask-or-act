"""Held-out diagnosis of *first* actionable CONFeTTI dialogue acts.

Labels diagnose the reference behavior. There are no answer distributions
or observed downstream utilities for an intervention to ask instead of act.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from ask_or_act.router import Question, VOIRouter

DEFAULT_DATA = Path(__file__).resolve().parent / "confetti_data"
SHA = {"requests.jsonl": "748ccd448752c122631f8e69365629d54716e7350c14355624bca691ec0be24f",
       "labels.jsonl": "de321a2c143cc534a9738dcf718b7dfd1b750dfea059182bb2b54d4f2e195b0e"}
ASK = "agent_seek_information"
CALL = "agent_function_calling"
INFORM = "agent_inform_user"


def read_rows(file):
    return [json.loads(line) for line in file.open(encoding="utf-8")]


def user_turn(question):
    """Expose exclusively the most recent natural user message."""
    positions = [i for i, turn in enumerate(question) if
                 turn["role"] == "user" and turn["content_type"] == "text"]
    idx = positions[-1]
    message = question[idx]["content"]
    if not isinstance(message, str):
        raise ValueError("Natural user turn must be text")
    return message, idx


def tokens(message):
    # Delexicalize numbers, e-mail addresses and URLs before learning features.
    text = re.sub(r"https?://\S+", " url ", message.lower())
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\b", " email ", text)
    text = re.sub(r"\d+", " number ", text)
    return Counter(re.findall(r"[a-z]+|\?", text))


def extract(data_path):
    hashes = {n: hashlib.sha256((data_path / n).read_bytes()).hexdigest() for n in SHA}
    if hashes != SHA:
        raise ValueError("CONFeTTI input hashes do not match the locked revision")
    requests = read_rows(data_path / "requests.jsonl")
    labels = read_rows(data_path / "labels.jsonl")
    by_id = {row["id"]: row for row in requests}
    if len(by_id) != len(requests) or {r["id"] for r in labels} != set(by_id):
        raise ValueError("Request/annotation keys do not agree")
    excluded = Counter()
    cases, sources, alignment = [], Counter(), Counter()
    duplicates = set()
    for annotation in labels:
        row = by_id[annotation["id"]]
        if row["dialog_id"] != annotation["dialog_id"]:
            raise ValueError("Dialog identity mismatch")
        group = row["dialog_id"].rsplit("_", 1)[0]
        acts = set(annotation["ground_truth"])
        sources[tuple(sorted(acts))] += 1
        if acts not in ({ASK}, {CALL, INFORM}):
            excluded["; ".join(sorted(acts))] += 1
            continue
        message, last = user_turn(row["question"])
        suffix = row["question"][last + 1:]
        sanitized = [dict(t, content="withheld") if t["role"] != "user"
                     or t["content_type"] != "text" else t for t in row["question"]]
        if user_turn(sanitized) != (message, last):
            raise AssertionError("Current reference output is visible to the predictor")
        reference = annotation["ground_truth_content"]
        if acts == {ASK}:
            if suffix or len(reference) != 1:
                raise ValueError("Ambiguous immediate-ask alignment")
            target = 1
            alignment["ask_only_no_current_tool_suffix"] += 1
        else:
            if not suffix or suffix[0]["role"] != "assistant" or suffix[0]["content_type"] != "toolUse":
                raise ValueError("No immediate tool-call evidence")
            if suffix[0]["content"] != reference[0]:
                raise ValueError("First reference call differs from observed first action")
            alias = reference[0].split("(", 1)[0].replace(".", "_")
            if alias not in {f["name"] for f in row["function"]}:
                raise ValueError("Reference call absent from tool schema")
            target = 0
            alignment["call_first_then_inform_reference_alias_verified_and_suffix_removed"] += 1
        if (group, message) in duplicates:
            raise ValueError("Duplicate decision context")
        duplicates.add((group, message))
        cases.append((group, tokens(message), target))
    audit = {"sha256": hashes, "release_annotated_rows": len(labels), "eligible_decisions": len(cases),
             "eligible_dialogues": len({r[0] for r in cases}), "coverage": len(cases) / len(labels),
             "excluded_by_act_combination": dict(excluded), "alignment": dict(alignment),
             "strict_single_tag_ask": sources[(ASK,)], "strict_single_tag_call": sources[(CALL,)]}
    return cases, audit


def fold_ids(groups, count, salt):
    """Assign all turns from a dialogue to one fold, independent of annotations."""
    ordered = sorted(set(groups), key=lambda g: hashlib.sha256((salt+g).encode()).digest())
    assignment = {g: i % count for i, g in enumerate(ordered)}
    return np.array([assignment[g] for g in groups])


def text_probabilities(documents, y, train, test):
    vocabulary_counts = Counter()
    word_counts = [Counter(), Counter()]
    for idx in np.flatnonzero(train):
        document = documents[idx]
        vocabulary_counts.update(document.keys())
        word_counts[y[idx]].update(document)
    vocab = {w for w, n in vocabulary_counts.items() if n >= 2}
    totals = [sum(c[w] for w in vocab) + len(vocab) for c in word_counts]
    log_ratios = {w: np.log((word_counts[1][w]+1)/totals[1]) -
                  np.log((word_counts[0][w]+1)/totals[0]) for w in vocab}
    prior = (y[train].sum() + 1.) / (train.sum() + 2.)
    base = np.log(prior/(1-prior))
    scores = [base + sum(n * log_ratios.get(w, 0.) for w, n in documents[idx].items())
              for idx in np.flatnonzero(test)]
    return 1. / (1. + np.exp(-np.clip(scores, -50., 50.)))


def choose_threshold(p, y, miss_cost):
    grid = np.linspace(0., 1., 101)
    risks = [np.mean(miss_cost * ((p >= t) == 0) * y +
                     (p >= t) * (1-y)) for t in grid]
    # On a training-risk tie, use the more conservative (higher) ask threshold.
    return float(grid[len(grid) - 1 - int(np.argmin(risks[::-1]))])


def metrics(y, ask, miss_cost):
    missed = (y == 1) & ~ask
    surplus = (y == 0) & ask
    recall = float(ask[y == 1].mean())
    specificity = float((~ask[y == 0]).mean())
    return {"ask_rate": float(ask.mean()), "agreement": float((y == ask).mean()),
            "ask_recall": recall, "call_recall": specificity,
            "balanced_accuracy": (recall + specificity)/2,
            "missed_reference_asks": int(missed.sum()),
            "extra_reference_asks": int(surplus.sum()),
            "mean_label_mismatch_penalty": float((miss_cost*missed + surplus).mean())}


def run(data_path=None):
    cases, audit = extract(DEFAULT_DATA if data_path is None else Path(data_path))
    groups = np.array([g for g, _, _ in cases])
    docs = [d for _, d, _ in cases]
    y = np.array([i for _, _, i in cases])
    fold = fold_ids(groups, 5, "confetti-held-out-dialogues-v1")
    priors, text = np.empty(len(cases)), np.empty(len(cases))
    ratios = (1., 4.)
    calls = {cost: np.zeros(len(cases), bool) for cost in ratios}
    cutoffs = {cost: [] for cost in ratios}
    splits = []
    for f in range(5):
        test = fold == f
        train = ~test
        splits.append({"fold": f, "dialogues": len(set(groups[test])),
                       "rows": int(test.sum()), "asks": int(y[test].sum())})
        assert set(groups[test]).isdisjoint(set(groups[train]))
        priors[test] = (y[train].sum()+1) / (train.sum()+2)
        text[test] = text_probabilities(docs, y, train, test)
        assignment = fold_ids(groups[train], 4, "confetti-inner-v1")
        train_indices = np.flatnonzero(train)
        inner_scores = np.empty(train.sum())
        for j in range(4):
            inner_test = np.zeros(len(cases), bool)
            inner_test[train_indices[assignment == j]] = True
            inner_scores[assignment == j] = text_probabilities(docs, y, train & ~inner_test, inner_test)
        for cost in ratios:
            t = choose_threshold(inner_scores, y[train], cost)
            calls[cost][test] = text[test] >= t
            cutoffs[cost].append(t)
    summary = []
    equal_cost_contrast = None
    for cost in ratios:
        for model, decision in {"always_call": np.zeros(len(cases), bool),
                                "always_ask": np.ones(len(cases), bool),
                                "train_prevalence": priors >= 1/(1+cost),
                                "text_probability_cost_cutoff": text >= 1/(1+cost),
                                "text_nested_threshold": calls[cost]}.items():
            summary.append({"missed_ask_penalty": cost, "model": model, **metrics(y, decision, cost)})
        if cost == 1.:
            # Paired, turn-weighted contrast with whole conversations resampled.
            gain = (calls[cost] == y).astype(float) - (y == 0).astype(float)
            group_ids, group_index = np.unique(groups, return_inverse=True)
            counts = np.bincount(group_index)
            gains = np.bincount(group_index, weights=gain)
            draws = np.random.default_rng(20261125).integers(0, len(group_ids), (4000, len(group_ids)))
            intervals = np.quantile(gains[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
            equal_cost_contrast = {"mean_agreement_gain_over_always_call": float(gain.mean()),
                                   "dialogue_bootstrap_95_conditional_on_fits": intervals.tolist()}
    witness = {}
    for label, channel in {"revealing": np.eye(2), "uninformative": np.full((2, 2), .5)}.items():
        result = VOIRouter().decide([.5, .5], np.eye(2), [Question("clarify", channel)], .10)
        witness[label] = {"ask": result.question is not None, "expected_net_utility": result.value}
    assert witness["revealing"]["ask"] and not witness["uninformative"]["ask"]
    return {"audit": audit, "test_folds": splits, "thresholds_by_outer_fold": cutoffs,
            "label_probability_brier": {k: float(np.mean((p-y)**2)) for k,p in
                                        {"training_prevalence": priors, "text": text}.items()},
            "comparisons": summary, "equal_penalty_text_threshold_contrast": equal_cost_contrast,
            "non_identifiability_witness": witness,
            "estimated": "Agreement with the annotated first action on selected turns.",
            "unidentified": "No recorded alternate clarifying answer, intervention utility, or VOI."}

