# Hawkins replay

The replay follows 127 complete dyads through 96 rounds each. A speaker selected a word for one of four displayed objects. The data identify the intended object, the word, the listener's click, and the subsequent feedback. The listener selected a different object in 31.70% of rounds. See the [published study](https://doi.org/10.1037/rev0000348) and [authors' data archive](https://github.com/hawkrobe/conventions_model).

## Inputs and timing

Read `allClicks.csv` and `allDrops.csv` as tab-separated files. The loader checks their SHA-256 hashes, checks uniqueness of the joined game/round records, and retains the 127 games with 96 distinct numbered rounds among 138 recorded games. Conditions comprise 53 mixed, 38 fine-only and 36 intermediate-only dyads. Each dyad starts with a fresh tracker. Its inputs at prediction are the current word, the four displayed candidates, and previous target feedback. The listener's click is used only for scoring. No post-test responses are loaded. The audit perturbs all later feedback and checks that current and earlier predictions remain identical. It also checks that changing every human click leaves all tracker predictions unchanged.

The source file's fourth object is the intended referent in **all 12,192 trials**. An algorithm accepting candidates in raw file order could appear perfect by always choosing the last item. We reconstruct the listener's screen from the recorded x/y coordinates and resolve exact ties in row-major screen order. The four visible positions were targets 3,009, 3,118, 3,016 and 3,049 times, respectively.

## Which quantities were measured?

- **Direct selection** uses only information available before that round. A wrong selection costs one. We score against the original intended referent. Click and target log scores are computed separately from the same prior probabilities.
- **Calibration parity (`raw` vs `calibrated`)**: Under `raw`, trackers use their fixed engineering defaults with no probability rescaling. Under `calibrated`, a 1-parameter `TemperatureCalibrator` is cross-fitted on the same four training dyad folds used by `ThresholdRouter` (strictly zero leakage onto the held-out fold). Positive temperature scaling leaves `argmax` direct error identically unchanged while aligning predicted probabilities with empirical accuracy.
- **Clarification** is a hypothetical question addressed to the speaker. Each option names two candidate objects explicitly and asks whether the target is among them. The listener's two top-row objects form one pair and the two left-column objects form the other. Our replay supplies the conditional probability of a binary answer flipping, and integrates expected errors over the two answers exactly.
- **Routing** allows one question and then one final action. All policies share the same menu and posterior action rule. The threshold competitor fits a separate fixed cutoff on four of five whole-dyad folds for each tracker, calibration regime, assumed noise and cost.
- **Longer-run interaction** is held to the original history for every policy. Alternative choices would change the history in a deployed system. No counterfactual question was actually asked here.

## Direct tracker performance (all 12,192 trials)

| Tracker | Direct target error | Raw target NLL | Calibrated target NLL | Raw mean conf | Calibrated mean conf | 5-fold temperatures |
|---|---:|---:|---:|---:|---:|---|
| `Stateless` | 75.32% | 1.3863 | 1.3863 | 25.0% | 25.0% | uniform (invariant) |
| `PositiveCount` | 30.57% | 0.8796 | 0.7374 | 49.5% | 70.3% | `[0.35, 0.50, 0.35, 0.50, 0.35]` |
| `ContextualAssoc` | 30.17% | 0.8164 | 0.7444 | 56.3% | 70.6% | `[0.50, 0.65, 0.50, 0.65, 0.50]` |
| `TwoTimescalePRD` | **30.14%** | **0.7319** | **0.7269** | **66.5%** | **70.6%** | `[0.80, 0.80, 0.80, 0.80, 0.80]` |

## Routing results (`noise = 0.10`, `actual_noise = 0.10`, `c_ask = 0.10`)

Total cost is `error_rate + 0.10 * ask_rate`.

| Calibration | Tracker | Policy | Ask rate | Error rate | Total cost | VOI − Threshold (95% dyad CI) |
|---|---|---|---:|---:|---:|---:|
| `raw` | `PositiveCount` | Direct | 0.00% | 30.57% | 0.30569 | — |
| `raw` | `PositiveCount` | Held-out threshold | 46.83% | 22.29% | 0.26975 | — |
| `raw` | `PositiveCount` | VOI | 58.21% | 22.09% | 0.27916 | `+0.00941 [+0.00687, +0.01204]` |
| `raw` | `ContextualAssoc` | Held-out threshold | 31.09% | 24.23% | 0.27335 | — |
| `raw` | `ContextualAssoc` | VOI | 50.66% | 22.19% | 0.27256 | `−0.00079 [−0.00496, +0.00312]` |
| `raw` | `TwoTimescalePRD` | Held-out threshold | 41.25% | 23.17% | 0.27291 | — |
| `raw` | `TwoTimescalePRD` | VOI | 36.89% | 22.91% | **0.26598** | **`−0.00693 [−0.00924, −0.00449]`** |
| `calibrated` | `PositiveCount` | Held-out threshold | 36.62% | 23.12% | 0.26781 | — |
| `calibrated` | `PositiveCount` | VOI | 34.40% | 23.05% | **0.26493** | **`−0.00288 [−0.00490, −0.00079]`** |
| `calibrated` | `ContextualAssoc` | Held-out threshold | 35.24% | 23.44% | 0.26963 | — |
| `calibrated` | `ContextualAssoc` | VOI | 35.35% | 23.02% | **0.26557** | **`−0.00406 [−0.00591, −0.00225]`** |
| `calibrated` | `TwoTimescalePRD` | Held-out threshold | 44.13% | 22.78% | 0.27190 | — |
| `calibrated` | `TwoTimescalePRD` | VOI | **32.01%** | 23.33% | **0.26536** | **`−0.00654 [−0.00904, −0.00381]`** |

**Why calibration flips the raw count counterexample.** Raw `PositiveCount(mass=1.0)` has a mean confidence of only `49.5%` against `69.4%` empirical accuracy. That 20-point underconfidence causes uncalibrated `VOIRouter` to ask on `58.21%` of rounds (`cost = 0.27916`), losing to a cross-fitted threshold (`0.26975`) that implicitly compensates for the bias. Giving `VOIRouter` the same 5-fold dyad training access via 1-parameter `TemperatureCalibrator` brings confidence to `70.3%`, drops asks to `34.40%`, and lowers total cost to **`0.26493`**, significantly beating the cross-fitted threshold (`−0.00288 [−0.00490, −0.00079]`). The same holds for `ContextualAssoc` (`−0.00406 [−0.00591, −0.00225]`) and `TwoTimescalePRD` (`−0.00654 [−0.00904, −0.00381]`, which already wins under `raw` because its uncalibrated confidence `66.5%` is close to `69.9%`).

**Stress tests and higher ask prices.** At `c_ask = 0.20` (matched `10%` noise), `ContextualAssoc + VOI` achieves the lowest grid cost (`0.29520` raw / `0.29657` calibrated), though paired VOI−Threshold intervals at `c_ask = 0.20` are narrower (`−0.00290 [−0.00621, +0.00028]` for calibrated contextual). If planners assume `10%` answer noise when actual noise is `25%` (`c_ask = 0.20`), direct execution (`TwoTimescalePRD`, `0.30143`) beats all asking policies. Calibrated probabilities and a credible reply-noise model are both required for VOI to outperform simple fallback policies.

The [complete results](../results/hawkins.json) retain all 672 `(calibration, tracker, router, noise, actual_noise, c_ask)` rows, per-fold temperatures and cutoffs, paired dyad-bootstrap CIs, and Pareto frontiers. The [replay source](hawkins.py) includes SHA-256 hash, causal timing, monotonicity, risk-decomposition and scalar-router equivalence checks.
