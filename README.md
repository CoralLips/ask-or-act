# Ask or act

[中文说明](README_CN.md)

A tool can have two plausible destinations. Should the assistant choose one or interrupt the user? `ask-or-act` compares the expected cost of an error with what each available question can resolve. It returns a direct action or a question and a map from each reply to the next action. The library runs locally with NumPy and leaves execution to the calling application.

## Try it

From the checkout, use Python 3.10 or later in a virtual environment. `python -m pip install -e .` installs the library. `python -m pip install -e ".[dev]"` adds the tests and plotting tools.

```python
import numpy as np
from ask_or_act import Question, VOIRouter

prior = [0.6, 0.4]
reward = np.eye(2)
question = Question("Which workspace?", [[0.9, 0.1], [0.1, 0.9]])
router = VOIRouter()
decision = router.decide(prior, reward, [question], c_ask=0.10)
assert decision.question == "Which workspace?" and decision.response_actions == (0, 1)
assert router.decide(prior, reward, [question], c_ask=0.30).question is None
```

A correct action is worth one, so acting now is worth 0.60. With this question and the best action for each answer, expected reward is 0.90 before interruption cost. The gain is 0.30. At that price the router executes. Try the [offline interactive demo](examples/cli_demo.py) with `python examples/cli_demo.py --demo`, or omit `--demo` to teach it your own aliases. The [LLM adapter](examples/llm_adapter.py) accepts intent probabilities and demonstrates parsing complete one-token label scores from an OpenAI-compatible response.

## When to use it

Use the router when you can enumerate plausible intents, give each action a payoff under each intent, and estimate how a user would answer each available question. Express the interruption cost in the same units as the payoff. The likelihood matrix has one row per intent and one column per reply. In a question decision, execute `response_actions[reply_index]` after the reply. In a direct decision, execute `action`.

For repeated aliases, update a tracker only after verified feedback. Fit a temperature using validation labels from different users or conversations. Pass integer target indices and use the supplied temperature grid (0.15–3.00) or a comparable range. Two known input edges in this release are fractional indices being converted to integers and extremely small positive temperatures producing non-finite output.

If an intent might be missing from the menu, or if you cannot estimate reply reliability or error costs, the computed preference can be misleading. Multi-step questioning needs a policy that scores later decisions too. Mandatory confirmation and permission checks belong in the application.

## Benchmarks

**Tool routing in a controlled simulation.** A separate set of 80 simulated users supplied 5,760 held-out decisions. With matched reply noise and a question cost of 0.20, lower mean cost is better. [Full results](results/agent.json)

| Tracker with VOI | Asked | Overall cost | Stable users | Drifting users |
|---|---:|---:|---:|---:|
| PositiveCount | 38.14% | 0.5873 | 0.5578 | 0.6168 |
| ContextualAssoc | 36.39% | 0.5709 | 0.5422 | 0.5996 |
| TwoTimescalePRD | 35.42% | 0.5747 | 0.5555 | 0.5938 |

ContextualAssoc saved 0.00989 per decision relative to a threshold fitted by risk (paired user-bootstrap 95% interval [−0.01697, −0.00319] for VOI minus threshold). Relative to a stronger threshold fitted by risk **and** reply quality, the difference was −0.00531 [−0.01336, +0.00209]. At cost 1.00, overestimating answer reliability made VOI more expensive than acting immediately by 0.02037 [0.00323, 0.03735]. [Benchmark design](STAGE1_BENCHMARK.md)

![Cost and question rates across policies, with stable and drifting users shown separately](assets/agent_pareto.png)

**Hawkins human reference-game replay.** The 12,192 targets and clicks came from 127 real dyads. Clarification replies were simulated. In the table, an incorrect action costs one, asking costs 0.10, and the assumed and simulated probability of a wrong reply are both 10%. Temperature calibration and threshold selection each use five dyad folds. Differences and paired dyad-bootstrap 95% intervals are in mean cost per round and conditional on the fitted policies. [Full results](results/hawkins.json)

| Calibrated tracker | VOI asked | VOI cost | Threshold cost | VOI − threshold [95% interval] |
|---|---:|---:|---:|---:|
| PositiveCount | 34.40% | 0.26493 | 0.26781 | −0.00288 [−0.00490, −0.00079] |
| ContextualAssoc | 35.35% | 0.26557 | 0.26963 | −0.00406 [−0.00591, −0.00225] |
| TwoTimescalePRD | 32.01% | 0.26536 | 0.27190 | −0.00654 [−0.00904, −0.00381] |

The original threshold comparison reused out-of-fold calibrated probabilities. In a second check, every test dyad was excluded from **both** calibration and threshold training. ContextualAssoc's difference narrowed to −0.00348 [−0.00543, −0.00157]. The other two differences and intervals held at the reported precision. [Nested comparison](tests/test_hawkins_nested_sensitivity.py)

Calibration matters here. Before calibration, PositiveCount asked on 58.21% of rounds and lost to the threshold by 0.00941 [0.00687, 0.01204]. The replay measures the consequences under the specified reply model. Live users may answer differently, and asking can change subsequent interactions. [Replay protocol](benchmarks/HAWKINS_REPLAY.md)

![Routing cost before and after calibration across three trackers](assets/hawkins_calibration.png)

**ConFETTI tool conversations.** Among 343 first decisions from 109 dialogues, the text-based fitted threshold agreed with the reference action on 80.17%, versus 79.30% for always invoking the tool. The gain was 0.87 percentage points [−3.03, +4.69]. These transcripts record the historical first step. They do not record replies to alternative questions or the costs of competing actions, so they cannot establish savings from clarification. [Results](results/confetti.json) · [Extraction and dataset attribution](benchmarks/CONFETTI.md)

## Reproduce

```sh
python -m pytest -q
python run_benchmarks.py --only check
python run_benchmarks.py --only agent
python run_benchmarks.py --only confetti
python run_benchmarks.py --only hawkins --hawkins-data /path/to/experiment2
python scripts/plot_pareto.py
```

For the Hawkins replay, put `allClicks.csv` and `allDrops.csv` from the [pinned original archive](https://github.com/hawkrobe/conventions_model/tree/efafcf84e27bb5fb0a3f681f80a63cd5eb0c5f21/data/experiment2) in the same directory. Set `HAWKINS_DATA` to that directory to include data-backed Hawkins tests in pytest. The loader checks both hashes. Tests that need these files skip when they are absent. The plotting script reads the committed JSON, so the figures can be regenerated without downloading the Hawkins data.

## Research and licensing

The related review is Chengyi Liang, *Formal models of understanding and semantic information: Construction, use, and communication*. The companion Paper 2 manuscript is *What Carries from One Inference to the Next? Predictive Fit, Mechanism Tests, and Decision Accuracy across Four Behavioral Tasks*. Its cognitive-model comparisons use a separate protocol from this engineering benchmark. [Paper 1](https://doi.org/10.5281/zenodo.24460714) · [Paper 2 preprint](https://doi.org/10.5281/zenodo.24594966)

The original software is distributed under the [MIT license](LICENSE). The bundled ConFETTI inputs retain their authors' [CC BY 4.0 license](benchmarks/confetti_data/LICENSE).
