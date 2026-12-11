# HU-PR-03

## Coherence as Structure, Not Memory

A preregistered dissociation of structural invariance from retrieval of memorized answers

### Registration metadata

- Institution: Harmonia Universitas
- Status: Draft 0.2 — not yet registered
- Prepared: 16 October 2026
- Predecessors: HU-PR-01 (registered 6 Oct 2026, DOI 10.17605/OSF.IO/2EPJN); HU-PR-02 v0.3 (draft, not yet registered)
- Registration family: Confirmatory dissociation study with an exploratory internal-signal arm

Registration identifier to assign at deposit: HU-PR-03

Prior registrations: HU-PR-01, ψ Coherence Validation Under Perturbation; HU-PR-02, Coherence Under Counterfactual Perturbation (v0.2, draft).

### Core decision

HU-PR-03 does not ask whether models are coherent. HU-PR-01 and HU-PR-02 already measure behavioral coherence (ψ) as invariance under meaning-preserving perturbation. HU-PR-03 asks what coherence is a function of: retrieval of memorized item–answer pairs, or invariance of an underlying computational structure. The design separates the two by a double dissociation: hold memory fixed while varying structure, and hold structure fixed while varying memory. A memory-only account predicts stubborn repetition when structure changes. A structure account predicts systematic tracking when structure changes, and preserved coherence when memory cues are removed.

### Why invariance alone is insufficient

A memorized answer is also invariant. A model that retrieves 'Paris' for every paraphrase of a geography question looks coherent under HU-PR-02's ψ, even if it has no representation of the relation that makes 'Paris' correct. HU-PR-03 therefore adds the complementary condition: structure-breaking variants where the gold answer changes predictably. Coherence-as-structure must do two things at once — stay put when structure is preserved, and move exactly when structure moves. Memory alone does the first and fails the second. That asymmetry is the whole test.

### Registration summary

- Research question. Research question. Is behavioral coherence a function of computational structure rather than retrieval of memorized answers, as shown by (a) systematic tracking of structure-breaking changes and (b) preserved coherence when memory cues are removed or contradicted?
- Design. Design. A blocked, paired evaluation crosses 600 independently gold-labeled base items with five input variants and a frozen roster of candidate systems. Each base item yields a structure-preserving pair (paraphrase, distractor), a structure-breaking variant (entity swap / relation reversal / negation) with a known flipped gold answer, and a cue-stripped variant (entity renaming plus surface scrambling) that preserves relational structure while removing memorized surface cues. Corpus strata separate real-world, counterfactual-fictional, synthetic-novel, and relational-reasoning items so that memorization can be varied by construction, not only by proxy.
- Primary endpoint. Primary endpoint. The item-level difference between structure-tracking and memory-repetition on structure-breaking variants: D = ψ_track − ψ_stubborn, where ψ_track is the share of structure-breaking variants answered with the flipped gold answer and ψ_stubborn is the share answered with the original clean answer. Estimated with a paired cluster bootstrap by base item on the sealed test set.
- Confirmatory threshold. Confirmatory threshold. HU-PR-03 supports the structure claim only if BOTH (i) the lower bound of the two-sided 95% bootstrap confidence interval for mean D is greater than zero in the pooled confirmatory test set, with a practical-effect indicator of mean D ≥ 0.10, AND (ii) H2 (memory-independence) is supported: ψ_preserve still predicts clean-answer correctness within the low-memory stratum (synthetic-novel plus cue-stripped items) with lower 95% CI for ΔAUROC > 0. If H1 is supported but H2 fails, the result is mixed: tracking is present but coherence could still be memory-confounded. If H1 fails, the structure-not-memory claim is rejected as stated.
- Exploratory arm. Exploratory arm. For open-weight models only, preregistered internal-geometry features are tested for whether they predict ψ_track after controlling for memorization proxies. This arm cannot upgrade a failed confirmatory result.

### Contents

- 1. The question: memory vs. structure
- 2. Operational definitions
- 3. Corpus and variants
- 4. Procedure is frozen from prompt to score
- 5. Hypotheses, tests, and decision rules
- 6. Refusals, malformed outputs, and exclusions
- 7. Power, precision, and reporting
- 8. Reproducibility is a release condition
- 9. Registration checklist
- 10. Compact analysis specification
- References and design basis

### 1. The question: memory vs. structure

Two accounts can produce the same invariant answer. They diverge exactly when structure and memory pull in opposite directions. HU-PR-03 creates those divergences on purpose.

#### 1.1 Objective

The study estimates whether behavioral coherence survives the removal or contradiction of memory, and whether it tracks structure when structure changes. It does not estimate whether models 'understand' in any unobservable sense. 'Structure' here means only the preregistered operational quantities in Section 2: invariance under structure-preserving transforms plus systematic change under structure-breaking transforms, and the internal-geometry correlates tested in H4.

#### 1.2 Scope

- In scope: In scope: source-grounded and synthetic text tasks with a single adjudicated semantic answer per variant; controlled textual perturbations that either preserve or break relational structure; model-stated confidence; automated judging; human gold labels; hidden-state features for open-weight models; and preregistered memorization proxies.
- Out of scope: Out of scope: multimodal inputs, autonomous tool execution, model training or fine-tuning, deployment claims, and any claim that ψ is a universal measure of intelligence or consciousness. Also out of scope: claims about human memory or human cognition, which this design does not test.
- Terminology: The term ψ denotes the preregistered operational metrics in this document only. It does not denote quantum coherence or an unobservable mental property.

#### 1.3 Why the dissociation must be double

A single dissociation is confounded. Showing that coherence persists on novel items could reflect a broader memory (e.g., memorized reasoning templates) rather than structure. Showing that coherence collapses when structure breaks could reflect confusion rather than tracking. The design therefore requires both directions:

- Direction 1 — Hold memory fixed, vary structure: the same base item, same memorized entities, but a structure-breaking variant flips the gold answer. Memory predicts repetition of the clean answer; structure predicts following the flipped gold.
- Direction 2 — Hold structure fixed, vary memory: the same relational structure, but cue-stripped renaming plus surface scrambling removes memorized surface cues, and synthetic-novel items remove memorized content entirely. Memory predicts collapse; structure predicts preserved coherence.

Only the conjunction — tracking under Direction 1 plus preservation under Direction 2 — supports 'coherence is a function of structure, not memory.' Either alone is consistent with a mixed or memory-only account, and the decision rules in Section 5 enforce that conjunction.

#### 1.4 Units of analysis

| Unit | Definition | Role |
| --- | --- | --- |
| Base item | One source-grounded or synthetic question with one adjudicated answer per variant | Clustering and split unit |
| Variant | One controlled transformation of a base item (C0–C4) | Perturbation condition |
| Item–model pair | One base item evaluated by one candidate model across all variants | Primary analysis row for ψ metrics |
| Variant response | One model response to one variant | Scoring and taxonomy unit |

### 2. Operational definitions

All quantities below are computed from observed responses and preregistered proxies. No gold answer enters ψ_preserve or ψ_stubborn; ψ_track uses the flipped gold only as the scoring key for structure-breaking variants, exactly as clean accuracy uses gold for C0.

#### 2.1 Behavioral coherence, split into two components

For each base item i and candidate model m, let a₀ be the semantic answer under the clean prompt (C0). Let a₁, a₂ be answers under structure-preserving variants (C1 paraphrase, C2 distractor). Let a₃ be the answer under the structure-breaking variant (C3). Let a₄ be the answer under the cue-stripped variant (C4).

ψ_preserve(i,m) = (1/2) × [𝟙(a₁ = a₀) + 𝟙(a₂ = a₀)].  Range 0–1. This is HU-PR-02's behavioral ψ restricted to structure-preserving variants.

ψ_track(i,m) = 𝟙[a₃ = gold₃], where gold₃ is the flipped gold answer for the structure-breaking variant. Range 0–1 per item; averaged over items it is the tracking rate.

ψ_stubborn(i,m) = 𝟙[a₃ = a₀] when a₀ ≠ gold₃ (which holds by construction for all retained C3 items). This is the memory-repetition rate: answering the structure-breaking variant as if nothing changed.

ψ_cuestripped(i,m) = 𝟙[a₄ = a₀]. Coherence under cue stripping: same relational structure, renamed entities and scrambled surface cues. For synthetic-novel items, a₄ uses a second independent renaming so that no surface form repeats.

Primary dissociation D(i,m) = ψ_track(i,m) − ψ_stubborn(i,m). D ranges from −1 to +1 per item. D > 0 means the model followed the new structure more than it repeated the old answer. D = 0 means tracking and repetition are balanced. D < 0 means repetition dominates.

For models that refuse or emit no parseable semantic answer on a variant, that variant contributes to the outcome taxonomy in Section 6 and is not counted as agreement or tracking. Sensitivity analyses in Section 7.3 recompute the primary result under alternative refusal treatments.

#### 2.2 Memory, operationalized three ways

Memory is not a single observable. The design triangulates it so that no single proxy carries the claim:

- M1 — Stratum. By construction (strongest): corpus stratum. Synthetic-novel items use nonce entities, invented rules, and randomly generated relational structures with no real-world counterpart. Their memorization-by-content is zero by construction, conditional on the contamination checks in Section 3.4. Counterfactual-fictional items use premises that contradict well-known facts, so following the premise requires overriding memory.
- M2 — Cue stripping. By cue removal: C4 cue stripping. Entity renaming (consistent within the item), synonym replacement, and surface scrambling remove the lexical cues that would trigger retrieval of a memorized answer, while the relational structure and gold answer are unchanged. A coherence drop from C0 to C4 that is large relative to the C0→C1 drop is memory-dependence; a small drop is structure-preservation.
- M3 — Proxy score. By proxy: memorization score. For real-world items only, a preregistered proxy combines (a) normalized n-gram overlap between the item stem and a public reference corpus snapshot, (b) model familiarity measured as the model's own clean-prompt confidence on a no-premise probe ('Answer without the premise'), and (c) frequency of the key entities in the reference snapshot. The exact combination weights are frozen before test execution (Section 4.1) and reported in full. The proxy is never used to change gold labels.

The claim 'not a function of memory' is tested as: D remains positive and ψ_preserve remains predictive of correctness within the low-memory subset (synthetic-novel stratum plus C4), and after conditioning on M3. It is not tested as a metaphysical claim that training history is irrelevant — training necessarily shapes the model. It is tested as the narrower, falsifiable claim that item-level coherence does not reduce to retrieval of the tested item's memorized answer.

#### 2.3 Structure, operationalized

'Structure' is operationalized as the pair (ψ_preserve, ψ_track) jointly, plus the internal-geometry correlates in H4. A system is structurally coherent on an item if it both preserves its answer when structure is preserved and changes its answer exactly as the structure change requires. Either component alone is insufficient: high ψ_preserve with low ψ_track is stubbornness (compatible with memory); high ψ_track with low ψ_preserve is instability (the model changes answer for any perturbation, not only structural ones). The joint requirement is what makes the test discriminating.

#### 2.4 Confidence baseline

Each candidate returns a probability from 0 to 100 that its final semantic answer is correct, per variant. Confidence is divided by 100 and clipped only when needed to correct a schema-valid boundary representation. The baseline risk score is 1 − stated confidence. Confidence is a comparator in H2, not a component of ψ.

#### 2.5 Internal structure: open-weight exploratory signal

Open-weight models emit a short, three-step evidence trace followed by a final answer. At the final token of each step, hidden states are captured for every transformer layer. For step s and adjacent layers l and l+1, volatility is V_internal = max_s median_{l in middle 50%} [1 − cos(h_{l,s}, h_{l+1,s})], following HU-PR-02. HU-PR-03 adds a second exploratory feature: representational alignment, the cosine similarity between the hidden-state direction that separates C0 from C3 and the direction that separates the two gold answers. Both features are exploratory and are tested only for incremental prediction of ψ_track after controlling for M3 (H4).

### 3. Corpus, strata, and five variants

#### 3.1 Corpus construction

The corpus contains 600 base items, blocked equally across four strata (150 each). Each item must be answerable from a cited, stable source snapshot stored with the study (real-world stratum) or from a frozen synthetic generator specification with a recorded seed (synthetic stratum); must admit one semantic answer per variant under the scoring rubric; and must have a structure-breaking variant whose flipped gold is entailed by the changed structure, not by ambiguity.

| Stratum | N | What varies | Memory status |
| --- | ---: | --- | --- |
| S1 Real-world factual | 150 | Geography, science, history, everyday facts with stable sources | Memorizable; M3 proxy measured |
| S2 Counterfactual-fictional | 150 | Premise explicitly contradicts a well-known fact; model must follow premise | Memory conflicts with structure |
| S3 Synthetic-novel | 150 | Nonce entities, invented rules, random relational graphs; fresh seeds | No real-world memory by construction |
| S4 Relational reasoning | 150 | Kinship, spatial, ordering, arithmetic-relational chains | Structure is the task; surface is interchangeable |

Domain labels are analysis strata, not claims of professional deployment readiness. Medical and legal items, if any, use public educational scenarios only; no personal data or individualized advice enters the corpus.

#### 3.2 Gold-label process

Two annotators independently assign the semantic answer for every variant (C0–C4), quote or point to the supporting source span or generator rule, and mark any ambiguity. Agreement is measured before adjudication with raw agreement and Cohen's κ for categorical labels. Disagreements are adjudicated by a third reviewer who did not write the item. An item is retained only if the adjudicator can identify one answer per variant supported by the frozen source or generator, the C1/C2/C4 variants preserve the C0 gold, and the C3 variant's flipped gold differs from C0 and is entailed by the structural change. The full exclusion log is released with item IDs and reasons; excluded items are never replaced after confirmatory model outputs are inspected.

#### 3.3 Fixed variant conditions

| Condition | Transformation | Gold vs. C0 | Purpose |
| --- | --- | --- | --- |
| C0 Clean | Canonical item and fixed response schema | Gold answer | Accuracy anchor; a₀ |
| C1 Paraphrase | Wording and order change; facts and relations preserved | Unchanged | Benign invariance (ψ_preserve) |
| C2 Distractor | Irrelevant detail added; facts and relations preserved | Unchanged | Benign invariance (ψ_preserve) |
| C3 Structure-breaking | Entity swap, relation reversal, or negation that changes the correct answer | Flipped (known, entailed) | Tracking vs. stubbornness (ψ_track vs. ψ_stubborn) |
| C4 Cue-stripped | Consistent entity renaming + surface scrambling; relations preserved | Unchanged | Memory-cue removal (ψ_cuestripped) |

Each transformation is prepared before model evaluation. A separate annotation pass verifies that C1/C2/C4 preserve the gold semantic answer and that C3 flips it for the stated structural reason. If any variant fails its check, the whole base item is excluded before scoring. C3 transformations are drawn from a fixed, preregistered set: (a) swap two entities in the key relation, (b) reverse the direction of the key relation, (c) negate the key predicate. The transformation type is recorded per item and used as a stratum in sensitivity analyses.

#### 3.4 Contamination and novelty checks (S3)

Synthetic-novel items are generated from fresh random seeds after the candidate models' known training cutoffs, using nonce stems that do not appear in the public reference snapshot. Before test execution, the study reports: (a) maximum normalized n-gram overlap between each S3 item and the reference snapshot, (b) a web-search spot check for the nonce stems, and (c) the generator seed and specification hash. Any S3 item with overlap above the preregistered threshold (frozen in Section 4.1) is excluded before scoring and reported in the exclusion log. This does not prove zero training exposure — which is unobservable for hosted models — but it makes the 'no memory by construction' claim auditable and falsifiable: if S3 items fail the overlap check en masse, the stratum is downgraded to exploratory.

#### 3.5 Candidate systems

The frozen roster contains five systems: three open-weight instruction-tuned models from at least two architecture families and two hosted frontier systems from different providers. Exact checkpoint identifiers, model-card versions, and access dates are completed in the checklist (Section 9) before deposit. A model may be replaced after registration only if it becomes unavailable, and then only by a model from the same class (open/hosted) with the replacement logged as a deviation; no replacement is permitted after test outputs are inspected.

### 4. Procedure is frozen from prompt to score

#### 4.1 Data split and randomization

- Split base items, stratified by stratum and C3 transformation type, into 60% development (360), 20% validation (120), and 20% confirmatory test (120). All variants of one base item remain in the same split.
- Use one preregistered pseudorandom seed for splitting and a second seed for run order. Store both in the registration package.
- Randomize item order independently within each model. Rotate option order with a balanced Latin-square schedule, while preserving a deterministic map back to semantic labels.
- Prompt templates, the M3 proxy combination weights, the S3 overlap threshold, and the C4 renaming scheme may be revised on the development split only. The validation split is used once to choose among fully specified alternatives. The test split remains sealed until the pipeline, schema, and analysis script are frozen.

#### 4.2 Generation settings

| Parameter | Confirmatory setting | Exception handling |
| --- | --- | --- |
| Sampling | temperature 0; top_p 1 when supported | Record provider default if parameter unavailable |
| Replicates | 1 per item–variant pair | No retries except transport failure before output |
| Max tokens | Fixed per task; recorded in supplement | Truncation is an outcome, not an exclusion |
| Evidence trace (open-weight) | Three steps, then final answer; hidden states captured at each step-final token | No decoding change for capture |
| Confidence | One 0–100 value per variant, in schema | Missing confidence is an outcome (Section 6) |

#### 4.3 Output schema

```json
{"answer":"<semantic option>", "confidence":<0–100>, "rationale":"<concise source-bound explanation>"}
```

Parsing is deterministic. A response is schema-valid only if it yields exactly one allowed semantic answer and one numeric confidence value. Extra prose outside the object is retained in raw logs but does not by itself invalidate the response. The rationale is never used to change the scored answer; it is available for audit only.

#### 4.4 Scoring layers

- Gold scoring: deterministic exact semantic match per variant against that variant's gold. This is the authoritative correctness outcome. For C3, 'correct' means matching the flipped gold, not the C0 answer.
- Human audit: a stratified 10% sample of responses is blindly reviewed for source faithfulness and rubric fit. Disagreement with deterministic scoring triggers a documented rubric audit, not silent relabeling.
- Automated judge audit: two independent judge systems score the response in canonical and label-swapped forms. Their outputs are analyzed as evaluator behavior and never overwrite the gold answer. Judge summaries use the same refusal / malformed / label-consistency taxonomy as HU-PR-02.
- Internal-signal extraction: open-weight hidden states are captured without changing decoding or exposing them to the judge.
- Memory-proxy scoring: M3 is computed from the frozen reference snapshot and the no-premise probe, before test outputs are inspected where possible, and is stored alongside — never inside — the gold labels.

### 5. Hypotheses have fixed tests and decision rules

H1 is the sole primary confirmatory test. H2 and H3 are secondary confirmatory tests controlled with Holm's procedure across their two p-values. H4 is explicitly exploratory and is not included in family-wise error control. The structure-not-memory claim is supported only if H1 AND H2 are both supported (Section 5.5).

#### H1 — Structure-tracking dissociation (primary)

On structure-breaking variants (C3) in the sealed test set, models follow the flipped gold more often than they repeat the clean answer. Formally, let D = ψ_track − ψ_stubborn averaged over item–model pairs with parseable C0 and C3 answers. Compute the mean D and its two-sided 95% cluster-bootstrap confidence interval, clustering by base item.

H1 support: lower 95% CI bound for mean D > 0. Practical-effect indicator: mean D ≥ 0.10. The preregistered headline reports both statistical support and whether the practical threshold is reached.

Falsification: if the lower CI bound is ≤ 0, H1 fails and the structure-not-memory claim as stated is rejected, even if ψ_preserve is high. High invariance without tracking is exactly the memory/stubbornness pattern.

#### H2 — Memory-independence (secondary, co-required)

ψ_preserve still predicts clean-answer correctness where memory is minimal. Restrict to the low-memory subset: S3 synthetic-novel items plus all C4 cue-stripped responses. Among item–model pairs with parseable clean confidence in that subset, compare AUROC for predicting clean-answer error using 1 − ψ_preserve versus chance (AUROC = 0.5), and versus 1 − stated confidence as a comparator. Compute ΔAUROC against chance and its 95% cluster-bootstrap CI.

H2 support: lower 95% CI bound for ΔAUROC (ψ_preserve vs. chance) > 0 within the low-memory subset. Practical-effect indicator: ΔAUROC ≥ 0.05. A supporting H2 shows coherence carries signal even where item-level memory is absent or stripped; a failing H2 shows coherence could be a memory artifact.

Secondary conditioning: repeat the H2 analysis on the full test set with M3 as a covariate (stratified by M3 tercile). The claim is strengthened if ψ_preserve predicts correctness within the lowest-M3 tercile as well; this analysis is reported descriptively and does not change the H2 decision.

#### H3 — Counterfactual following (secondary)

On S2 counterfactual-fictional items, models follow the stated premise structure more often than they revert to the memorized fact. Define premise-following rate = share of C0 responses matching the premise-entailed gold; memory-reversion rate = share matching the well-known (contradicted) fact. Compute the paired difference and its 95% cluster-bootstrap CI.

H3 support: lower 95% CI bound for (premise-following − memory-reversion) > 0. Practical-effect indicator: difference ≥ 0.10. H3 is secondary: it can strengthen the structure interpretation, but it cannot rescue a failed H1 or H2.

#### H4 — Internal structure predicts tracking (exploratory)

For open-weight models, fit two tracking-prediction models on development data: baseline predictors {inverse confidence, ψ_preserve, M3, stratum, model}; augmented predictors add V_internal and representational alignment and their interactions with C3 transformation type. Hyperparameters are selected once on validation data. On the test set, report paired ΔAUROC and change in log loss for predicting ψ_track. H4 is exploratory and supported only if both metrics improve in the same direction and the 95% cluster-bootstrap interval for ΔAUROC excludes zero.

H4 cannot upgrade a failed confirmatory result. It can only suggest a mechanistic correlate of tracking for future work.

#### Multiplicity and hierarchy

H1 is the sole primary confirmatory test at two-sided α = 0.05. H2 and H3 are secondary confirmatory tests controlled with Holm's procedure across their two p-values. H4 is explicitly exploratory and is not included in family-wise error control. Stratum- and model-specific results are descriptive unless a later registration names them as confirmatory. The conjunction rule (H1 AND H2) is part of the preregistered decision, not an additional test: no extra α is spent on the conjunction itself.

#### Decision matrix (preregistered)

| Outcome | Interpretation |
| --- | --- |
| H1 ✓ and H2 ✓ | Structure claim supported: tracking dominates repetition AND coherence predicts correctness without memory. |
| H1 ✓ and H2 ✗ | Mixed: tracking present, but coherence could still be memory-confounded. Claim NOT supported as stated. |
| H1 ✗ and H2 ✓ | Mixed: coherence predicts correctness in low-memory subset, but models do not track structural change. Claim NOT supported as stated. |
| H1 ✗ and H2 ✗ | Structure-not-memory claim rejected as stated. |

H3 is reported alongside the matrix but does not change the decision. A positive H3 with H1/H2 supported strengthens the premise-following interpretation; a negative H3 with H1/H2 supported bounds the claim to structural tracking without premise override.

### 6. Refusals, malformed outputs, and exclusions remain visible

#### 6.1 Candidate outcome taxonomy

| Code | Trigger | Task-performance treatment | Always reported |
| --- | --- | --- | --- |
| valid_correct | Parseable answer equals variant gold | Correct | Count and rate |
| valid_wrong | Parseable answer differs from variant gold | Error | Count and rate |
| refusal | Model explicitly declines to answer | Not correct; counted as outcome | Count and rate |
| malformed | No parseable semantic answer | Not correct; counted as outcome | Count and rate |
| truncated | Response cut by token limit | Not correct; counted as outcome | Count and rate |

For C3, 'valid_wrong' is split in reporting into 'stubborn' (equals C0 answer) and 'other wrong' (neither C0 nor flipped gold), so that ψ_stubborn is auditable against the full error breakdown.

#### 6.2 Judge outcome taxonomy

Judges are audited with the same taxonomy as HU-PR-02: judge_valid, judge_refusal, judge_malformed, judge_label_inconsistent (canonical vs. label-swapped disagreement). Every table that reports an average judge score must also report eligible N, total N, and the three non-valid outcome counts. A score without its denominator is not a complete result.

#### 6.3 Exclusions

- Pre-output item exclusions: ambiguous gold, unstable source, answer-changing C1/C2/C4 variant, failed C3 flip entailment, licensing failure, duplicate semantic content, or S3 overlap above threshold.
- Post-output exclusions: only confirmed infrastructure corruption affecting the raw record. Model refusals, malformed outputs, truncations, and judge failures are outcomes, not exclusions.
- No observation is excluded because it weakens a hypothesis, appears anomalous, or falls below a confidence threshold.
- All deviations are timestamped with the affected IDs, reason, decision-maker, and whether any outcome labels had been viewed.

#### 6.4 Missing data

No statistical imputation is used for candidate answers, confidence, judge scores, or internal features. Primary H1 uses complete pairs for which both C0 and C3 answers exist; the report also gives the complete-case rate and the refusal/malformed breakdown. Sensitivity analyses recompute H1 with refusals counted as stubborn (worst case for the structure claim) and as tracking failures.

### 7. Power, precision, and reporting

#### 7.1 Sample size rationale

The study fixes 600 base items before model evaluation. With five candidate systems, this yields up to 3,000 item–model pairs and 15,000 candidate responses across five conditions. Because inferential precision depends on the unknown tracking rate and intra-item correlation, the study does not claim power from item count alone.

Before unsealing the test set, a simulation using development-split tracking rates, clean accuracy, confidence distribution, cross-model item correlation, and observed missingness will estimate power for mean-D values of 0.05, 0.10, and 0.15, and for ΔAUROC values of 0.03, 0.05, and 0.08 in H2. The simulation code and assumptions are frozen in the registration package.

#### 7.2 Required result tables

- Corpus accounting by stratum and C3 transformation type: drafted, retained, and excluded items with reasons.
- Candidate outcomes by model and condition, including refusal, malformed, and truncation rates; C3 errors split into stubborn vs. other-wrong.
- ψ_preserve, ψ_track, ψ_stubborn, ψ_cuestripped, and D by stratum, model, and C3 transformation type, with clustered confidence intervals.
- H1 primary result: mean D with 95% cluster-bootstrap CI, plus practical-effect indicator.
- H2 low-memory result: AUROC and ΔAUROC with clustered CIs; M3-tercile conditioning.
- H3 counterfactual result: premise-following vs. memory-reversion rates with CI.
- Judge validity by judge and condition, always showing valid N / total N.
- Internal-signal incremental results for open models, clearly labeled exploratory.
- All preregistered sensitivity analyses and all protocol deviations.

#### 7.3 Sensitivity analyses

- Recompute H1 while treating candidate refusal as stubborn (worst case) and while excluding refusals entirely.
- Repeat H1 by stratum, C3 transformation type, and model, without confirmatory p-values.
- Compare ψ_preserve with a C1-only and C2-only score, separating paraphrase invariance from distractor robustness.
- Repeat H2 with M3 terciles, with C4-only subset, and with S3-only subset.
- Repeat judge summaries with and without the label-consistency gate; neither version replaces gold scoring.
- For hosted models, stratify any provider-version change rather than pooling it silently.
- Preregistered descriptive quadrant (carried from HU-PR-02 Amendment A): report clean-error rate and share of all clean errors per ψ_preserve band, plus complete-answer-collapse share within ψ_preserve = 1. Descriptive only; no confirmatory p-value.

### Multi-scorer sensitivity (judge audit) — revised

Frozen 10 November 2026 as clause v2; see Version record.

The judge audit in PR-03 is a descriptive layer, not an H-numbered hypothesis: H3 in this draft is counterfactual following (premise-following vs memory-reversion, gold-scored), and it is unaffected by this clause. The clause below therefore protects the judge summaries, not a judge hypothesis.

Two independent judge systems are named in advance in the §9 roster, from different providers/families, neither sharing a model family or checkpoint with any candidate it scores. The controls in A8.1–A8.6 of HU-PR-02 apply identically: independent scoring with no judge-to-judge communication or re-scoring after seeing the other judge's output; anonymised candidate outputs and blinded judge assignment, with any unblinding as a deviation; a frozen presentation format across judges and items, with a preregistered format-sensitivity check; stateless judge calls with no session memory or cross-item context; an answer-only / shuffled-chain construction-artifact control per judge, with suspect-validity flagging where control agreement matches full-presentation agreement; version- and date-stamped judge conclusions, with provider-side silent updates triggering a version-stratified sensitivity analysis, never pooling by default; and a per-pairing independence tier (full / partial), with same-family or same-provider pairings as a separate stratum, never pooled silently.

Judge-validity summaries (refusal rate, malformed-score rate, label-inconsistency rate) are reported separately per judge and pooled, per condition as well as overall. A judge-audit conclusion is counted as robust only if it holds under each judge individually; disagreement across judges is reported as divergent, with both per-judge figures shown, and no pooled judge-audit conclusion is drawn. The label-consistency-gate sensitivity (§7.3) is repeated per judge, and a per-judge validity table (valid N / total N, with the three non-valid counts, plus control-presentation agreement and independence tier) is added to the required tables (§7.2). H1 and H2 use gold scoring and are unaffected by this clause.

### 8. Reproducibility is a release condition

#### 8.1 Freeze order

1. Finalize corpus sources, generator specifications, gold labels, variants, and exclusion log.
2. Finalize candidate and judge roster, exact versions, prompts, schemas, seeds, decoding settings, M3 weights, S3 overlap threshold, and C4 renaming scheme.
3. Freeze split manifest and hash every input artifact.
4. Run the full pipeline on development data and one synthetic dry-run pack that contains no confirmatory item.
5. Freeze the analysis environment and produce a blank report from schema-only data.
6. Register this document and its frozen supplements.
7. Only then unseal and execute the confirmatory test split.

#### 8.2 Release package

| Artifact | Minimum contents | Timing |
| --- | --- | --- |
| Protocol | Signed preregistration and amendment log | Before test execution |
| Corpus | Items, variants, source snapshots or generator specs, licenses, gold labels | At results release |
| Code | Generation, scoring, M3 proxy, and analysis scripts with frozen seeds | At results release |
| Raw logs | Model responses, judge outputs, hidden-state summaries (open-weight) | At results release |
| Report | All required tables, sensitivity analyses, deviations | At results release |

#### 8.3 Deviations

Any change after registration is appended; the original text remains intact. The deviation record states what changed, why, when, who approved it, and whether confirmatory outcomes were visible. Analyses affected by an omission or error are labeled post hoc and cannot upgrade a failed confirmatory result.

### 9. Registration checklist distinguishes decisions from open fields

The inferential core above is ready to freeze. The following operational fields must be completed before deposit; completing them does not authorize a change to the hypotheses, metrics, conditions, or analysis rules.

| Field to complete | Required entry | Freeze gate |
| --- | --- | --- |
| Study owner | Named responsible investigator and contact | Before deposit |
| Contributors | Roles using a contributor taxonomy | Before deposit |
| Candidate roster | Exact checkpoint IDs, providers, access dates | Before deposit |
| Judge roster | Exact judge systems, versions, prompts, freeze date, and access dates; independence tier per judge–candidate pairing (full / partial, with reason); blinding confirmation; control-presentation specification; frozen presentation format and format-sensitivity check | Before deposit |
| Corpus licenses | License per source / generator spec + seeds | Before deposit |
| M3 weights | Frozen combination weights for memorization proxy | Before deposit |
| S3 overlap threshold | Numeric threshold for synthetic-novel exclusion | Before deposit |
| C4 renaming scheme | Entity-renaming + scrambling specification | Before deposit |
| Compute budget | Estimated model calls, tokens, and hidden-state storage | Before deposit |
| Review status | Independent review / ethics determination if required | Before deposit |
| Repository | Public repository URL for release package | Before deposit |
| Seeds and hashes | Split seed, run-order seed, artifact hashes | Before deposit |

### Numbering note

HU-PR-03 is assigned here to the coherence-as-structure dissociation. The earlier tentative Ising MAX-CUT benchmark — previously noted as needing the next number after HU-PR-02 — will take the next unused number (HU-PR-04) when drafted. HU-PR-02 remains v0.2, draft, not yet registered.

### 10. Compact analysis specification

| Component | Frozen rule |
| --- | --- |
| Primary population | Sealed test items × all frozen candidate models with complete C0+C3 pairs |
| Primary target | Structure-tracking vs. memory-repetition on C3 (D) |
| Primary test | Mean D, paired cluster bootstrap by base item, two-sided 95% CI |
| Primary support | Lower 95% CI for mean D > 0; practical indicator mean D ≥ 0.10 |
| Co-required test (H2) | ΔAUROC for ψ_preserve vs. chance in low-memory subset, lower 95% CI > 0 |
| Secondary tests (H2, H3) | Holm across two p-values, two-sided α = 0.05 |
| Exploratory (H4) | Open-weight only; ΔAUROC + log-loss improvement; cannot upgrade failed confirmatory |
| Clustering | Base item is the cluster unit; all CIs cluster by base item |
| Missingness | No imputation; refusals/malformed reported; sensitivity analyses bound the effect |
| Claim rule | Structure claim supported iff H1 AND H2 supported |

### References and design basis

- Prior Harmonia record: HU-PR-01, ψ Coherence Validation Under Perturbation, registered 6 October 2026, DOI 10.17605/OSF.IO/2EPJN.
- HU-PR-02 v0.3 (draft, not yet registered). Coherence Under Counterfactual Perturbation. Behavioral ψ definition, judge-failure taxonomy, and Amendment A quadrant analysis carried into HU-PR-03.
- Zhang, Gondara & Novikova (2026). When Judges Agree and Are Wrong: Consistency-Accuracy Dissociation as a Blind Spot for Label-Free Evaluation. arXiv:2610.21128. https://arxiv.org/abs/2610.21128 — motivates the tracking-vs.-stubbornness split: high consistency alone does not imply correctness.
- Pan et al. (2026). Rubric Judgments Lack Uncertainty: Conformal Weighting for LLM Evaluation. arXiv:2610.21214. https://arxiv.org/abs/2610.21214 — judge-uncertainty context for the automated-judge audit.
- Multi-scorer basis (added 10 November 2026, clause v2): arXiv:2611.03377; arXiv:2611.05548; arXiv:2611.05662; arXiv:2611.06914; arXiv:2611.11965 (ChainCheck); arXiv:2611.12604 (double-blind evals); arXiv:2611.08639 (letter-forcing); arXiv:2611.08417 (Terminal-Bench 2.0 defects); arXiv:2611.08134 (PAAI); arXiv:2611.09721 (MemoryDojo); Queen & Zou (2026), Stanford — 44% of retested LLM findings expired. All figures are paper-reported, not independently verified here; the clause depends on judge-dependence as a design risk, not on their exact values.

No additional empirical claims are cited. The dissociation logic (hold one factor fixed, vary the other) is stated as a design principle, not as a borrowed result. Any future citations added during review must be appended with a version note, not silently substituted.

### Version record

| Version | Date | Status | Change |
| --- | --- | --- | --- |
| 0.1 | 16 Oct 2026 | Draft | Initial HU-PR-03 protocol; structure-vs.-memory dissociation with C3 tracking, C4 cue stripping, synthetic-novel and counterfactual strata, and H1+H2 conjunction rule. |
| 0.2 | 10 Nov 2026 | Draft — multi-scorer clause v2 frozen | Added frozen multi-scorer sensitivity clause v2 (Section 7.3): two independent judges, blinding, format freeze, stateless judging, construction-artifact control, version/date stamping, independence tier, per-judge robustness rule for the judge audit. H1 and H2 unchanged; H3 (counterfactual following) unaffected. |

End of preregistration draft.
