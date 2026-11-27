# ConFETTI external tool-routing check

ConFETTI is a published benchmark of human-simulated multi-turn conversations about tool use. It covers follow-ups, corrections, ambiguous goals and 86 APIs. It gives reference actions and dialogue-act annotations. This check asks whether a low-cost text signal predicts the **first actionable step** in a previously unseen conversation. It also tests exactly where the published evidence runs out for an ask-or-act policy. [Original ACL article](https://aclanthology.org/2025.acl-long.394/) · [Pinned data release](https://github.com/amazon-science/confetti/tree/1fe163c0aba25d192e2c57cb31ade246a217f0cf)

## Which turns are eligible?

The pinned dialogue-act export has 463 annotated rows. A literal single-tag analysis finds 71 `agent_seek_information` rows and **zero** `agent_function_calling`-only rows. The task is therefore defined at the first decision, before returning information to the user.

| First decision | Rule | Rows |
|---|---|---:|
| Seek information | Only the seek tag, one text response and no current tool call | 71 |
| Invoke a tool | Exactly the call and inform tags, with the first action verified as the first reference tool invocation | 272 |
| Excluded | Other blends, refusal, generic informing or other acts | 120 |

The retained 343 rows cover 109 dialogue IDs and 74.08% of the act export. The 120 exclusions comprise 27 call/seek/inform, 4 call/seek, 5 seek/inform, 9 call/reject, 3 reject/seek, 1 call/other and 71 inform-only, reject-only or other-only. The paper's abstract describes 313 user turns in its headline benchmark. These 343 cases are first decisions extracted from the separate 463-row **dialogue-act export**; they are not an attempt to reproduce that headline count or the published LLM scores.

**The unmodified requests contain the answer.** All 272 retained call-first requests include the very tool invocation being predicted. Passing those request objects directly to an agent would let it read the answer in all 272. We take only the latest natural-language user message. The classifier sees no assistant messages, tool calls, tool results, reference response, system prompt, schema metadata, or dialogue ID. A masking test changes every assistant and tool payload without changing any input feature. To audit each label separately, we check the first invocation against the reference content and against a registered tool name after translating the release's dotted name to the schema's underscore alias. All 272 pass. Each retained dialogue/user-message pair is unique.

## Frozen comparison

Assign all rows from a dialogue to one of five outer folds by a salted hash of the dialogue ID. Test folds contain 22, 22, 22, 22 and 21 conversations. This prevents leakage between user turns in the same conversation; it still allows tools and domains to recur across conversations. Baselines include always ask, always call and the training-fold ask frequency. The text estimator is a unigram multinomial naïve Bayes model with add-one smoothing and a fold-local vocabulary. It replaces email addresses, numeric strings and URLs with generic tokens. A cost-derived cutoff and an empirically selected cutoff use the same probabilities. Empirical thresholds are chosen on out-of-fold predictions inside four additional whole-dialogue folds. Training never reads the outer test labels.

| Missed ask penalty | Strategy | Agreement | Reference ask recall | Reference call recall | Mean label penalty |
|---:|---|---:|---:|---:|---:|
| 1 | Always call | 79.30% | 0.00% | 100.00% | 0.207 |
| 1 | Always ask | 20.70% | 100.00% | 0.00% | 0.793 |
| 1 | Text probabilities, cutoff 0.5 | 80.17% | 33.80% | 92.28% | 0.198 |
| 1 | Text probabilities, fitted threshold | 80.17% | 32.39% | 92.65% | 0.198 |
| 4 | Always call | 79.30% | 0.00% | 100.00% | 0.828 |
| 4 | Text probabilities, cutoff 0.2 | 76.97% | 54.93% | 82.72% | 0.510 |
| 4 | Text probabilities, fitted threshold | 71.43% | 64.79% | 73.16% | 0.504 |

With equal penalties, the nested-threshold policy catches 23 of 71 reference questions, misses 48 and adds 20 questions to reference tool calls. Its agreement gain over always calling is 0.87 percentage points, with a paired dialogue-bootstrap 95% interval of [−3.03, +4.69] points conditional on the fitted decisions. When missing a reference question carries four times the penalty of an extra question, it catches 46 of 71 and adds 73. These penalties target agreement with an annotation. They are explicit sensitivity weights, not measurements of damage, interruption costs or end-to-end task success.

## What is still unidentified?

ConFETTI shows what the reference agent did, including the payload of its actual tool call. It does not supply the answer to each question an alternative system might ask on that same turn or the utility of all competing actions. In a two-intent example, give both intents probability 0.5 and charge 0.10 for a question. If its answer reveals the intent perfectly, our router asks and attains expected utility 0.90. If the answer is independent of intent, it acts and attains 0.50. Identical intent probabilities and annotator preferences can coexist with either answer channel. This check consequently measures accuracy of a **reference-action predictor** and provides no estimated real-world advantage for VOI.

The [script](confetti.py) reproduces the selection, nested thresholds, masking check and two-channel calculation. The [full result](../results/confetti.json) contains the hashes, per-fold sizes, all exclusions, all comparator scores and thresholds, and conditional interval. The public files `requests.jsonl` and `labels.jsonl` are unmodified contents of the authors' `data/BFCL_v2_dialogacts.json` and `data/possible_answer/BFCL_v2_dialogacts.json` under the [original CC BY 4.0 license](confetti_data/LICENSE). Credit goes to Tamer Alkhouli, Katerina Margatina, James Gung, Raphael Shu, Claudia Zaghi, Monica Sunkara, and Yi Zhang, *ConFETTI: Conversational Function-Calling Evaluation Through Turn-Level Interactions*, ACL 2025.
