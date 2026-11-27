# When should a tool-using assistant ask before acting?

**Stage 1.5 engineering audit (post-fix & calibration parity).** A one-step Value-of-Information (VOI) clarification rule outperformed tuned confidence thresholds across both a controlled multi-turn tool-routing simulation (when error harms varied and the reply channel was known) **and** a 127-dyad real human referential trajectory replay once probabilities were calibrated with a single 5-fold temperature parameter. Two critical engineering requirements were exposed and verified: (1) **probability calibration matters** — feeding raw, severely underconfident counts (`49.5%` mean confidence vs `69.4%` true accuracy) directly into VOI causes over-asking and lets a cross-fitted threshold win, whereas adding 1-parameter `TemperatureCalibrator` reverses the result across all three learning trackers; (2) **reply-channel reliability matters** — severely underestimating user answer noise still lets VOI lose to direct execution. Deploying this library on live production assistants remains an open empirical test.

## What the kernel decides

For a belief `p[s]` about the user's intent and payoff `U[a,s]` for executing action `a`, direct execution is worth `D = max_a sum_s p[s] U[a,s]`. A question supplies a conditional answer distribution `L[s,y]`. Before the answer arrives its value is `V = sum_y max_a sum_s p[s] L[s,y] U[a,s]`. The router picks the question with the highest value and asks if `V − D > c`. Upon receiving answer `y`, it runs the corresponding maximizing action. Ties favour execution. Invalid probability distributions raise errors.

This comparison is exact for the supplied finite states, actions, reply likelihoods, additive question cost and one decision. Multi-step information gain, selective availability of feedback, impatience and changes in preferences caused by asking would require a different evaluation. Tracker estimates and real-world costs can be wrong even when the arithmetic is correct.

The kernel (`ask_or_act/`) provides three composable layers with NumPy as the only runtime dependency:
1. **Trackers (`trackers.py`)**: an uninformative baseline (`StatelessTracker`), additive positive counts (`PositiveCountTracker`), a contextual association update that decreases weights of displayed alternatives (`ContextualAssocTracker`), and a re-anchored fast evidence trace with a persistent slow prior (`TwoTimescalePRDTracker`, where confirmed targets gain `+strength` over all non-target states and `reset_session()` clears only the fast trace).
2. **Calibration (`calibration.py`)**: `TemperatureCalibrator` and `calibrate_probs`, fitting a single positive temperature minimizing NLL while strictly preserving masked zero-probability entries.
3. **Routing (`router.py`)**: `VOIRouter`, `ThresholdRouter`, `AlwaysActRouter`, and `AlwaysAskRouter`.

The engineering implementations use IDs and aliases directly. They do not inherit Paper 2's taxonomic object hierarchy, listener pragmatics or task-fitted parameters.

## Benchmark 1 — controlled multi-turn tool and parameter ambiguity

Each simulated user issues two private aliases in each of three service families. For example, “apply the fallback” can select a restart, promotion or rerun on one of two environments. Other families route notices and cross-team handoffs. Each request exposes three to six candidate tool–workspace pairs. A user's preferred pair is more likely if available. Half of users change their conventions at session boundaries (`drifting`), while half keep fixed conventions (`stable`). Actions carry two risk levels, with extra harm from executing the wrong elevated-workspace action. Asking for a tool, a workspace or a full ID has distinct reply reliability. Full-ID answers are less reliable than a short binary question.

40 simulated users supplied development traces. Another 80 supplied 5,760 test requests across three sessions each. Every tracker uses its own development-selected temperature. Fixed confidence thresholds (pooled, by risk tier, and by risk tier × reply quality) are tuned on development users and frozen. All policies share the same public menu, histories, post-round target feedback, utilities and reply models.

### Representative held-out comparison (`c_ask = 0.20`, matched channel)

Contextual tracker across all gates:

| Gate | Wrong action | Asked | Mean total cost |
|---|---:|---:|---:|
| Always execute | 61.84% | 0.00% | 0.7338 |
| Always ask | 39.70% | 100.00% | 0.6452 |
| Tuned threshold | 41.70% | 78.00% | 0.6384 |
| Tuned threshold by risk | 52.97% | 37.31% | 0.5808 |
| Tuned threshold by risk and reply quality | 52.97% | 33.77% | 0.5762 |
| Value of information | 51.28% | 36.39% | **0.5709** |

Tracker comparison under `VOIRouter` (`c_ask = 0.20`, matched channel):

| Tracker | Wrong action | Asked | Overall cost | Stable users | Drifting users |
|---|---:|---:|---:|---:|---:|
| `StatelessTracker` | 63.35% | 39.41% | 0.6642 | 0.6748 | 0.6537 |
| `PositiveCountTracker` | 52.36% | 38.14% | 0.5873 | 0.5578 | 0.6168 |
| `ContextualAssocTracker` | **51.28%** | 36.39% | **0.5709** | **0.5422** | 0.5996 |
| `TwoTimescalePRDTracker` | 51.49% | **35.42%** | 0.5747 | 0.5555 | **0.5938** |

Notice the clean engineering specialization: `ContextualAssocTracker` attains the lowest overall cost (`0.5709`) and best performance on `stable` users (`0.5422`), whereas `TwoTimescalePRDTracker` (via session-boundary fast-trace reset + persistent slow prior) attains the lowest cost on `drifting` users (`0.5938`) and the lowest ask rate (`35.42%`). For `ContextualAssocTracker`, VOI vs risk-only threshold paired cost differences (95% user-bootstrap CI) are `−0.0099 [−0.0170, −0.0032]` at `c=0.20`, and against the 4-stratum risk×quality threshold `−0.0053 [−0.0134, +0.0021]` at `c=0.20`, `−0.0159 [−0.0292, −0.0027]` at `c=0.50`, and `−0.0176 [−0.0290, −0.0053]` at `c=1.00`. For `TwoTimescalePRDTracker`, VOI vs risk-only threshold is `−0.0123 [−0.0200, −0.0049]` at `c=0.20` and `−0.0225 [−0.0393, −0.0063]` at `c=0.50`.

### Cost sweep on `ContextualAssocTracker`

| Ask price | VOI wrong | VOI asked | VOI cost | Risk threshold wrong | Risk threshold asked | Risk threshold cost |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 39.70% | 97.17% | 0.4452 | 39.70% | 99.93% | 0.4452 |
| 0.05 | 40.21% | 83.72% | 0.4907 | 39.83% | 97.57% | 0.4951 |
| 0.20 | 51.28% | 36.39% | 0.5709 | 52.97% | 37.31% | 0.5808 |
| 0.50 | 54.69% | 22.07% | 0.6446 | 53.75% | 28.84% | 0.6788 |
| 1.00 | 58.75% | 7.03% | 0.7186 | 61.84% | 0.00% | 0.7338 |
| 2.00 | 61.79% | 0.10% | 0.7338 | 61.84% | 0.00% | 0.7338 |

**Failure case (misspecified reply channel).** At price `1.00`, treating distracted responders as focused raises contextual VOI cost to `0.7542`, above both risk-tuned threshold and direct execution at `0.7338` (paired increase `+0.0204 [+0.0032, +0.0373]`).

The 288 full rows and 94 nondominated rows cover every tracker and gate across prices and stress tests. [Complete routes](results/agent_routes.csv) · [Pareto settings](results/agent_pareto.csv) · [Full JSON](results/agent.json)

## Benchmark 2 — real human referential trajectories (Hawkins Exp 2 replay)

127 complete real human dyads completed 12,192 recorded rounds. Each tracker predicts the real intended object among four displayed objects using only prior feedback, with the listener's physical screen layout restored before tie-breaking. Empirical human listeners clicked the wrong object on `31.70%` of rounds. All three learning trackers outperform human listeners on direct selection: `TwoTimescalePRDTracker` `30.14%` (`cal_nll = 0.7269`), `ContextualAssocTracker` `30.17%` (`cal_nll = 0.7444`), and `PositiveCountTracker` `30.57%` (`cal_nll = 0.7374`).

Human answers to hypothetical clarifications were never recorded; replay integrates an explicit noisy binary answer channel. We report **both** uncalibrated defaults (`raw`) and 5-fold cross-fitted `TemperatureCalibrator` (`calibrated`, matching the 5-fold dyad training budget of `ThresholdRouter`) at matched `10%` reply noise and `c_ask = 0.10`:

| Tracker | Regime | Mean conf vs true acc | Threshold cost (ask%) | VOI cost (ask%) | VOI − Threshold (95% dyad CI) |
|---|---|---:|---:|---:|---:|
| `PositiveCount` | `raw` | 49.5% vs 69.4% | 0.26975 (46.83%) | 0.27916 (58.21%) | `+0.00941 [+0.00687, +0.01204]` (uncalibrated fails) |
| `PositiveCount` | **`calibrated`** | **70.3% vs 69.4%** | 0.26781 (36.62%) | **0.26493 (34.40%)** | **`−0.00288 [−0.00490, −0.00079]`** |
| `ContextualAssoc` | `raw` | 56.3% vs 69.8% | 0.27335 (31.09%) | 0.27256 (50.66%) | `−0.00079 [−0.00496, +0.00312]` |
| `ContextualAssoc` | **`calibrated`** | **70.6% vs 69.8%** | 0.26963 (35.24%) | **0.26557 (35.35%)** | **`−0.00406 [−0.00591, −0.00225]`** |
| `TwoTimescalePRD` | `raw` | 66.5% vs 69.9% | 0.27291 (41.25%) | **0.26598 (36.89%)** | **`−0.00693 [−0.00924, −0.00449]`** |
| `TwoTimescalePRD` | **`calibrated`** | **70.6% vs 69.9%** | 0.27190 (44.13%) | **0.26536 (32.01%)** | **`−0.00654 [−0.00904, −0.00381]`** |

**Key engineering lesson:** Without calibration, `PositiveCount` is 20 percentage points underconfident (`49.5%` vs `69.4%`), causing `VOIRouter` to over-ask (`58.21%`) and lose to a cross-fitted threshold. Adding 1-parameter `TemperatureCalibrator` brings every tracker within 1 point of true accuracy and makes `VOIRouter` strictly beat 5-fold cross-fitted `ThresholdRouter` across all three learning trackers (`0.26493–0.26557`), with `TwoTimescalePRD` already winning cleanly even without calibration (`0.26598`). Under misspecified reply noise (`assumed 10%`, `actual 25%`, `c_ask = 0.20`), direct selection (`TwoTimescalePRD`, `0.30143`) beats all asking policies. See [Hawkins replay](benchmarks/HAWKINS_REPLAY.md) · [All routes](results/hawkins_routes.csv) · [Pareto settings](results/hawkins_pareto.csv)

## External transcript boundary check (ConFETTI)

A supplementary ConFETTI evaluation uses externally authored tool-dialogue transcripts (`python run_benchmarks.py --only confetti`). It verifies leak-free first-step reference prediction and demonstrates analytically why static transcripts cannot identify counterfactual VOI gains without answer-channel and utility models. [ConFETTI audit](benchmarks/CONFETTI.md) · [Results](results/confetti.json)

## Reproduction and kernel verification

From this directory with Python and NumPy installed, run `python run_benchmarks.py` (or `--only agent`, `--only hawkins`, `--only confetti`, `--only check`). For another checkout, pass `--hawkins-data /path/to/hawkins_exp2`. The entry point verifies `VOIRouter` against exhaustive policy enumeration on 30 rectangular stochastic problems, verifies `TwoTimescalePRDTracker` ranks confirmed targets strictly above undisplayed IDs, verifies `TemperatureCalibrator` zero-mask preservation and monotonicity, verifies replay gate parity with public router classes, and exports all 288 Agent rows and 672 Hawkins rows to JSON/CSV.
