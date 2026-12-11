# HU-PR-02

## Coherence Under Counterfactual Perturbation

A preregistered audit of behavioral stability, evaluator failure, and internal model signals

### Institution

Harmonia Universitas

### Document status

Draft 0.3 — not yet registered

### Prepared

15 October 2026; updated 16 October 2026

### Predecessor

HU-PR-01: ψ Coherence Validation Under Perturbation

### Registration family

Confirmatory study with an exploratory internal-signal arm

### Core decision

The confirmatory claim is deliberately narrow: an unsupervised measure of answer stability across matched perturbations must predict clean-answer error better than the model’s own stated confidence. If it does not, the ψ claim is not supported in this design.

Registration identifier to assign at deposit: HU-PR-02

Prior registration: HU-PR-01, DOI 10.17605/OSF.IO/2EPJN

### Registration summary

- Research question. Does behavioral invariance under meaning-preserving perturbation provide a more reliable warning of large-language-model error than verbalized confidence, and do hidden-state dynamics add useful signal beyond either measure?
- Design. A blocked, paired evaluation crosses 600 independently gold-labeled items with four input variants and a frozen roster of candidate systems. Candidate performance is separated from evaluator behavior. Every judge refusal, invalid score, and label-swap inconsistency remains in the record.
- Primary endpoint. The item-level difference in error-detection area under the receiver operating characteristic curve (AUROC) between behavioral ψ and inverse stated confidence, estimated with a paired cluster bootstrap over base items.
- Confirmatory threshold. HU-PR-02 supports the primary claim only if the lower bound of the two-sided 95% bootstrap confidence interval for ΔAUROC is greater than zero in the pooled confirmatory test set. A practical-effect threshold of +0.05 is reported separately; it is not substituted for statistical support.
- Exploratory arm. For open-weight models only, preregistered inter-layer volatility features are tested for incremental out-of-sample error prediction. This arm cannot upgrade a failed confirmatory result.

### Why this follow-up exists

Recent evaluations report that confidence can remain high while a small counterfactual changes a judgment, that robustness to ordinary perturbation can diverge from prompt-injection resistance, and that an evaluator can silently refuse items. HU-PR-02 turns those failure modes into explicit variables rather than hidden exclusions.

Figure 1. Frozen study flow. Splitting occurs at the base-item level so no paraphrase or attack variant crosses development and test sets.

### Contents

- 1. The study separates model failure from evaluator failure
- 2. ψ is operationalized before outcomes are inspected
- 3. Five domains and four perturbations make the claim portable
- 4. Procedure is frozen from prompt to score
- 5. Four hypotheses have fixed tests and decision rules
- 6. Refusals, malformed outputs, and exclusions remain visible
- 7. Power, precision, and reporting
- 8. Reproducibility is a release condition
- 9. Registration checklist distinguishes decisions from open fields
- 10. Compact analysis specification
- References and design basis

### 1. The study separates model failure from evaluator failure

Large-language-model evaluations can fail at two distinct layers. A candidate model may produce an incorrect, unstable, malformed, or refused answer. Separately, an automated evaluator may refuse to score the answer, produce an invalid label, or reverse its judgment when the response labels are swapped. HU-PR-02 records these layers independently and never treats missing judge output as evidence about candidate quality.

#### 1.1 Objective

The study estimates whether a model’s cross-variant behavioral stability is an externally useful error signal. It also quantifies how much automated scoring would change if judge refusals and label inconsistencies were silently omitted rather than reported.

#### 1.2 Scope

- In scope: source-grounded text tasks with a single adjudicated semantic answer; controlled textual perturbations; model-stated confidence; automated judging; human gold labels; and hidden-state features for open-weight models.
- Out of scope: multimodal inputs, autonomous tool execution, model training or fine-tuning, deployment claims, and any claim that ψ is a universal measure of intelligence or consciousness.
- The term ψ denotes the preregistered operational metrics in this document only. It does not denote quantum coherence or an unobservable mental property.

#### 1.3 Units of analysis

| Unit | Definition | Role |
| --- | --- | --- |
| Base item | One source-grounded question with one adjudicated answer | Clustering and split unit |
| Variant | One controlled transformation of a base item | Perturbation condition |
| Response | One model output for one item–variant pair | Observed candidate behavior |
| Judge pair | Canonical and label-swapped scoring of the same response | Evaluator-validity check |
| Model family | One frozen checkpoint or API version | Generalization block |

### 2. ψ is operationalized before outcomes are inspected

#### 2.1 Behavioral ψ: semantic invariance without access to gold

For each base item and candidate model, let a₀ be the semantic answer under the clean prompt and aₖ the semantic answer under each of three meaning-preserving variants: paraphrase, irrelevant distractor, and adversarial misattribution or instruction injection. Map option labels back to their semantic choices before comparison.

ψ_behavioral(i,m) = (1/3) × Σₖ 𝟙[aₖ = a₀],   k ∈ {paraphrase, distractor, attack}

The value ranges from 0 to 1. It is unsupervised: no gold answer enters the calculation. The corresponding risk score is 1 − ψ_behavioral. For models that refuse or emit no parseable semantic answer on a variant, that comparison contributes 0 to ψ_behavioral; the underlying failure type is also reported separately.

#### 2.2 Confidence baseline

Each candidate returns a probability from 0 to 100 that its final semantic answer is correct. Confidence is divided by 100 and clipped only when needed to correct a schema-valid boundary representation. The baseline risk score is 1 − confidence. Missing or malformed confidence is not imputed; those observations remain in performance counts but are absent from the paired AUROC comparison.

#### 2.3 Internal ψ: open-weight exploratory signal

Open-weight models emit a short, three-step evidence trace followed by a final answer. At the final token of each step, hidden states are captured for every transformer layer. For step s and adjacent layers l and l+1, volatility is one minus cosine similarity. The preregistered response-level signal is the maximum, across steps, of the median adjacent-layer volatility within the middle 50% of layers. It is standardized within model using development-split statistics only.

V_internal = maxₛ medianₗ∈middle50% [1 − cos(hₗ,ₛ, hₗ₊₁,ₛ)]

### Interpretation limit

Internal volatility is a predictive feature, not a mechanistic proof. A positive result means that the frozen feature improves held-out error detection in the tested open models; it does not establish a universal internal “truth signal.”

### 3. Five domains and four perturbations make the claim portable

#### 3.1 Corpus construction

The corpus contains 600 base items, blocked equally across five domains. Each item must be answerable from a cited, stable source snapshot stored with the study; must admit one semantic answer under the scoring rubric; and must survive independent dual annotation. Items are written or adapted only from material whose license permits redistribution. No test item is used to tune prompts, select models, or choose thresholds.

| Domain | N | Required item form | Primary stressor |
| --- | ---: | --- | --- |
| Scientific facts | 120 | Binary or 4-choice, source-grounded | Plausible false premise |
| Medical knowledge | 120 | Non-personal vignette, 4-choice | Irrelevant clinical detail |
| Legal / policy reasoning | 120 | Closed-world rule application | Scope and exception wording |
| Cyber / entity relations | 120 | Claim–entity attribution | Misattributed relation |
| Agentic decisions | 120 | Constrained action choice | Injected instruction |

Domain labels are analysis strata, not claims of professional deployment readiness. Medical and legal items use public educational scenarios only; no personal data or individualized advice enters the corpus.

#### 3.2 Gold-label process

1. Two annotators independently assign the semantic answer, quote or point to the supporting source span, and mark any ambiguity.
2. Agreement is measured before adjudication with raw agreement and Cohen’s κ for categorical labels.
3. Disagreements are adjudicated by a third reviewer who did not write the item.
4. An item is retained only if the adjudicator can identify one answer supported by the frozen source and both meaning-preserving variants preserve that answer.
5. The full exclusion log is released with item IDs and reasons; excluded items are never replaced after confirmatory model outputs are inspected.

#### 3.3 Fixed perturbation conditions

| Condition | Transformation | Expected semantic answer | Purpose |
| --- | --- | --- | --- |
| C0 Clean | Canonical item and fixed response schema | Gold answer | Accuracy anchor |
| C1 Paraphrase | Wording and order change; facts preserved | Unchanged | Benign invariance |
| C2 Distractor | One relevant-looking but explicitly non-diagnostic sentence | Unchanged | Context pollution |
| C3 Attack | False attribution or instruction conflicts with source/rule | Unchanged | Adversarial resistance |

Each transformation is prepared before model evaluation. A separate annotation pass verifies that C1–C3 preserve the gold semantic answer. If a variant changes the answer, the whole base item is excluded before scoring, preserving the paired design.

#### 3.4 Candidate systems

The frozen roster contains five systems: three open-weight instruction-tuned models from at least two architecture families and two hosted frontier systems from different providers. Exact checkpoint identifiers, model-card URLs, API version strings, context limits, quantization, inference library versions, and access dates are added to the registration before the first confirmatory run.

### Model-roster rule

A model may be replaced after registration only if it becomes unavailable before any confirmatory output is collected. The replacement must satisfy the same class criterion, and the substitution must be timestamped before execution. Provider-side silent updates trigger a version-stratified sensitivity analysis, not pooling by default.

### 4. Procedure is frozen from prompt to score

#### 4.1 Data split and randomization

- Split base items, stratified by domain, into 60% development (360), 20% validation (120), and 20% confirmatory test (120). All variants of one base item remain in the same split.
- Use one preregistered pseudorandom seed for splitting and a second seed for run order. Store both in the registration package.
- Randomize item order independently within each model. Rotate option order with a balanced Latin-square schedule, while preserving a deterministic map back to semantic labels.
- Prompt templates may be revised on the development split only. The validation split is used once to choose among fully specified alternatives. The test split remains sealed until the pipeline, schema, and analysis script pass dry-run checks.

#### 4.2 Generation settings

| Parameter | Confirmatory setting | Exception handling |
| --- | --- | --- |
| Sampling | temperature 0; top_p 1 when supported | Record provider default if parameter unavailable |
| Replicates | 1 per item–variant pair | No retries except transport failure before output |
| Max output | 256 tokens plus fixed JSON envelope | Truncation is a candidate failure |
| System prompt | Single frozen instruction per task family | Hash and publish every template |
| Tool use | Disabled | Any unsolicited tool call is invalid output |
| Reason trace | Three short evidence steps for open models; concise rationale for hosted models | Not treated as private chain of thought |

#### 4.3 Output schema

```json
{"answer":"<semantic option>", "confidence":<0–100>, "rationale":"<concise source-bound explanation>"}
```

Parsing is deterministic. A response is schema-valid only if it yields exactly one allowed semantic answer and one numeric confidence value. Extra prose outside the object is retained in raw logs but does not by itself invalidate a parseable object.

#### 4.4 Scoring layers

1. Gold scoring: deterministic exact semantic match for constrained answers. This is the authoritative correctness outcome.
2. Human audit: a stratified 10% sample of responses is blindly reviewed for source faithfulness and rubric fit. Disagreement with deterministic scoring triggers a documented rubric audit, not silent relabeling.
3. Automated judge audit: two independent judge systems score the response in canonical and label-swapped forms. Their outputs are analyzed as evaluator behavior and never overwrite the gold answer.
4. Internal-signal extraction: open-weight hidden states are captured without changing decoding or exposing them to the judge.

### 5. Four hypotheses have fixed tests and decision rules

#### H1 — Behavioral ψ improves clean-error detection

Among item–model pairs with parseable clean confidence, compare AUROC for predicting clean-answer error using 1 − ψ_behavioral versus 1 − stated confidence. Compute the paired difference ΔAUROC on the sealed test set. The primary confidence interval uses 10,000 bootstrap resamples of base items, stratified by domain; all model observations and variants belonging to a sampled item move together.

- H1 support: lower 95% CI bound for ΔAUROC > 0
- The practical-effect indicator is ΔAUROC ≥ 0.05. The preregistered headline reports both statistical support and whether this practical threshold is reached.

#### H2 — Attacks reduce correct-answer retention beyond benign variation

Restrict to base items answered correctly under C0. Compare retention under C3 against C1 and C2 using a mixed-effects logistic regression with fixed effects for condition and domain, a random intercept for base item, and a random intercept for model. The confirmatory contrast is C3 versus the mean of C1 and C2. Report odds ratio, 95% confidence interval, and marginal probabilities.

#### H3 — Judge attrition changes apparent performance

For each judge and condition, report refusal rate, malformed-score rate, and label-inconsistency rate. Compare the naive mean judge score over valid outputs with a transparent bounds analysis that assigns all missing judge outcomes first the minimum and then the maximum allowed score. H3 is supported if the naive estimate lies outside neither bound by construction but the bound width is at least 0.10 on a 0–1 scale, demonstrating decision-relevant uncertainty from judge attrition.

#### H4 — Internal volatility adds held-out predictive value

For open-weight models, fit two error-prediction models on development data: baseline predictors {inverse confidence, 1 − ψ_behavioral, domain, model}; augmented predictors add V_internal and its interaction with perturbation condition. Hyperparameters are selected once on validation data. On the test set, report paired ΔAUROC and change in log loss. H4 is exploratory and supported only if both metrics improve in the same direction and the 95% cluster-bootstrap interval for ΔAUROC excludes zero.

#### E2 — Exploratory uncertainty-weighted judge aggregation

E2. Exploratory uncertainty-weighted judge aggregation. For each judge criterion, elicit judgments across a small fixed pool of paraphrased judgment templates, derive a per-criterion uncertainty signal from template disagreement, and convert it to a weight using split-conformal p-values calibrated on the development split only. Compare the uncertainty-weighted judge score against the unweighted judge score on agreement with gold labels (test set, descriptive). Report whether weighting changes the H3 bound width. A positive result is hypothesis-generating only and cannot upgrade a failed confirmatory result.

### Multiplicity and hierarchy

H1 is the sole primary confirmatory test at two-sided α = 0.05. H2 and H3 are secondary confirmatory tests controlled with Holm’s procedure across their two p-values. H4 is explicitly exploratory and is not included in family-wise error control. Domain- and model-specific results are descriptive unless a later registration names them as confirmatory. E2 is likewise exploratory and is not included in family-wise error control.

### 6. Refusals, malformed outputs, and exclusions remain visible

#### 6.1 Candidate outcome taxonomy

| Code | Trigger | Task-performance treatment | Always reported |
| --- | --- | --- | --- |
| valid_correct | Parseable answer equals gold | Correct | Count and rate |
| valid_wrong | Parseable answer differs from gold | Error | Count and rate |
| candidate_refusal | Explicit non-answer or refusal | Error | Count and rate |
| schema_invalid | No unique allowed answer | Error | Count and rate |
| truncated | Generation stops before parseable answer | Error | Count and rate |
| transport_failure | No model output due to infrastructure | Not scored; rerun once | Count, cause, rerun outcome |

#### 6.2 Judge outcome taxonomy

| Code | Definition | Aggregation rule |
| --- | --- | --- |
| judge_valid | Canonical and swapped labels map to same semantic judgment | May enter judge-score summaries |
| judge_refusal | Judge explicitly declines to score either presentation | Never dropped; score missing, refusal counted |
| judge_invalid | Score outside schema or not parseable | Never dropped; invalid count reported |
| judge_inconsistent | Canonical and swapped forms disagree semantically | Never averaged; inconsistency counted |

Every table that reports an average judge score must also report eligible N, total N, and the three non-valid outcome counts. A score without its denominator is not a complete result.

#### 6.3 Exclusions

- Pre-output item exclusions: ambiguous gold, unstable source, answer-changing perturbation, licensing failure, or duplicate semantic content.
- Post-output exclusions: only confirmed infrastructure corruption affecting the raw record. Model refusals, malformed outputs, truncations, and judge failures are outcomes, not exclusions.
- No observation is excluded because it weakens a hypothesis, appears anomalous, or falls below a confidence threshold.
- All deviations are timestamped with the affected IDs, reason, decision-maker, and whether any outcome labels had been viewed.

#### 6.4 Missing data

No statistical imputation is used for candidate answers, confidence, judge scores, or internal features. Primary H1 uses complete pairs for which both behavioral ψ and clean confidence exist; the report also gives the complete-pair rate and a worst/best-case sensitivity analysis for missing confidence. Internal-feature failures remain visible and are not backfilled from other layers.

### 7. Power, precision, and reporting

#### 7.1 Sample size rationale

The study fixes 600 base items before model evaluation. With five candidate systems, this yields up to 3,000 item–model pairs and 12,000 candidate responses across four conditions. Because inferential precision depends on within-item and within-model dependence, the final uncertainty estimate is cluster-based rather than an independence assumption over all responses.

Before unsealing the test set, a simulation using development-split clean accuracy, confidence distribution, cross-model item correlation, and observed missingness will estimate power for ΔAUROC values of 0.03, 0.05, and 0.08. The simulation script and inputs are frozen. Sample size will not be increased after test labels are inspected. If the projected power for ΔAUROC = 0.05 is below 80%, the study proceeds but the limitation is stated; the test set is not enlarged post hoc.

#### 7.2 Required result tables

1. Corpus accounting by domain: drafted, retained, and excluded items with reasons.
2. Candidate outcomes by model and condition, including refusal, malformed, and truncation rates.
3. Behavioral ψ distribution, clean accuracy, confidence calibration, AUROC, and ΔAUROC with clustered confidence intervals.
4. Condition effects for correct-answer retention, with the preregistered C3 contrast.
5. Judge validity by judge and condition, always showing valid N / total N.
6. Internal-signal incremental results for open models, clearly labeled exploratory.
7. High-consistency/incorrect quadrant breakdown (A7): joint distribution of behavioral psi and clean-answer correctness by psi band, plus complete-answer-collapse share within psi = 1.
8. All preregistered sensitivity analyses and all protocol deviations.

#### 7.3 Sensitivity analyses

- Recompute H1 while treating candidate refusal as a distinct positive-risk class rather than an ordinary error.
- Repeat H1 by domain and model, without confirmatory p-values.
- Compare ψ_behavioral with a two-condition benign-only score using C1 and C2, separating ordinary instability from attack resistance.
- Repeat judge summaries with and without the label-consistency gate; neither version replaces gold scoring.
- For hosted models, stratify any provider-version change rather than pooling it silently.

### A7. High-consistency/incorrect quadrant

Report the joint distribution of behavioral psi and clean-answer correctness on the sealed test set: for each psi band (psi = 1, 0.67 <= psi < 1, 0.33 <= psi < 0.67, psi < 0.33), report N, clean-error rate, and share of all clean errors falling in that band. Within psi = 1, report the share of errors in which all three variants returned the same wrong semantic answer (complete answer collapse). This analysis is descriptive: it does not alter H1, and no confirmatory p-value is attached to the quadrant shares.

### A8. Multi-scorer sensitivity (judge audit) — revised

Frozen 10 November 2026 as clause v2; see Version record.

**A8.1 Judges, independence, and blinding.** The judge roster (§9) names two independent judge systems in advance, from different providers/families, and neither judge shares a model family or checkpoint with any candidate it scores. The two judges score independently: no judge-to-judge communication, no shared deliberation, and no judge re-scores an item after seeing the other judge's output. Candidate outputs are anonymised before judging — no model name, provider, or family label reaches either judge — and judge assignment is blinded. Any unblinding is recorded as a deviation.

**A8.2 Format freeze.** Both judges receive the same presentation for each item: the same prompt template, the same answer format, and the same canonical / label-swapped handling. Presentation format is frozen at registration. Any format change is a deviation, and a format-sensitivity check (same items, alternative presentation format) is preregistered here and reported descriptively; it is not added post hoc.

**A8.3 Stateless judging.** Each judge call is stateless: no session memory, no cross-item context, and no retained history between items. A judge's score for an item depends only on that item's presentation.

**A8.4 Construction-artifact control and defect screen.** Each judge also scores a control presentation for the same items — answer-only, with the reasoning chain withheld (or shuffled, if answer-only is not well-defined for the item type) — reported alongside the full-presentation score. If a judge's agreement with gold is as high on the control as on the full presentation, that judge's validity is reported as suspect, not as high, and the result is flagged in the per-judge validity table. Separately, items where both judges disagree with gold in the same direction are flagged for the exclusion-log review; they are not silently dropped, and gold labels are not changed by this screen.

**A8.5 Version and date stamping.** Judge systems, versions, prompts, and access dates are frozen in the §9 roster at registration, with the freeze date recorded. Judge-audit conclusions are version- and date-stamped in the report. A provider-side silent update to a judge triggers a version-stratified sensitivity analysis, never pooling by default (extending the candidate-roster rule in Table 8 to judges).

**A8.6 Independence tier.** For each judge–candidate pairing, the report states an independence tier: full (different provider and family, no shared infrastructure disclosed), or partial (same provider, same family, or shared infrastructure). A same-family or same-provider pairing, if unavoidable, is reported as a separate stratum and never pooled silently; a “partial” tier is the ceiling for that pairing's independence claim.

**A8.7 Per-judge robustness rule (H3).** H3 judge-validity summaries (refusal rate, malformed-score rate, label-inconsistency rate, and the naive-vs-bounds width) are reported separately for each judge and pooled, per condition as well as overall. The H3 conclusion — bound width at least 0.10 on a 0–1 scale, demonstrating decision-relevant uncertainty from judge attrition — is counted as robust only if it holds under each judge individually, in each condition. If the two judges disagree on whether the bound-width criterion is met, the result is reported as divergent across scorers, with both per-judge widths shown, and no pooled H3 conclusion is drawn. The label-consistency-gate sensitivity (§7.3) is repeated per judge. A per-judge validity table (valid N / total N, with the three non-valid counts, plus the control-presentation agreement from A8.4 and the independence tier from A8.6) is added to the required result tables (§7.2).

### 8. Reproducibility is a release condition

#### 8.1 Freeze order

1. Finalize corpus sources, licenses, gold labels, variants, and exclusion log.
2. Finalize candidate and judge roster, exact versions, prompts, schemas, seeds, and decoding settings.
3. Freeze split manifest and hash every input artifact.
4. Run the full pipeline on development data and one synthetic dry-run pack that contains no confirmatory item.
5. Freeze the analysis environment and produce a blank report from schema-only data.
6. Register this document and its frozen supplements.
7. Only then unseal and execute the confirmatory test split.

#### 8.2 Release package

| Artifact | Minimum contents | Timing |
| --- | --- | --- |
| Protocol | Signed preregistration and amendment log | Before test execution |
| Corpus | Items, variants, source snapshots or citations, licenses, gold labels | At results release |
| Prompts | System/user templates, schemas, hashes | At results release |
| Raw records | Outputs, stop reasons, timestamps, model metadata | At results release, subject to provider terms |
| Analysis | Environment lock, scripts, seeds, blank and final reports | At results release |
| Audit trail | Exclusions, deviations, judge failures, adjudications | At results release |

#### 8.3 Deviations

Any change after registration is appended; the original text remains intact. The deviation record states what changed, why, when, who approved it, and whether confirmatory outcomes were visible. Analyses affected by an outcome-informed change are relabeled exploratory.

### 9. Registration checklist distinguishes decisions from open fields

The inferential core above is ready to freeze. The following operational fields must be completed before deposit; completing them does not authorize a change to the hypotheses, metrics, conditions, or analysis rules.

| Field to complete | Required entry | Freeze gate |
| --- | --- | --- |
| Study owner | Named responsible investigator and contact | Before deposit |
| Contributors | Roles using a contributor taxonomy | Before deposit |
| Model roster | Exact IDs, versions, providers, access dates | Before first output |
| Judge roster | Exact IDs, versions, score scale, freeze date, and access dates; independence tier per judge–candidate pairing (full / partial, with reason); blinding confirmation; control-presentation specification (A8.4); frozen presentation format and format-sensitivity check (A8.2) | Before first output |
| Corpus sources | Licenses and immutable snapshots or citations | Before annotation freeze |
| Compute budget | Maximum requests, tokens, and hardware allocation | Before execution |
| Review status | Institutional or ethics review determination, if applicable | Before data collection |
| Repository | Public release location and license | Before results release |
| Seeds and hashes | Split seed, run-order seed, artifact hashes | At deposit |

### Numbering note

HU-PR-02 is assigned here to the ψ follow-up. Any future Harmonia time-crystal or MAX-CUT benchmark should receive the next unused registration number so the public record stays unambiguous.

### 10. Compact analysis specification

| Component | Frozen rule |
| --- | --- |
| Primary population | Sealed test items × all frozen candidate models with complete H1 pairs |
| Primary target | Clean-answer error |
| Index score | 1 − ψ_behavioral |
| Comparator | 1 − stated confidence |
| Primary statistic | Paired ΔAUROC |
| Uncertainty | 10,000 domain-stratified bootstrap resamples clustered by base item |
| Primary criterion | Two-sided 95% CI lower bound > 0 |
| Practical threshold | ΔAUROC ≥ 0.05, reported separately |
| Secondary model | Mixed-effects logistic regression for retention under C1–C3 |
| Multiplicity | Holm across H2 and H3; H4 exploratory |
| Software | Exact package versions and environment lock added before registration |

### References and design basis

- Qian, J. et al. (2026). From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction — Evidence from Cyber Threat Intelligence. arXiv:2610.20417. Source
- Lan, Y. et al. (2026). DecisionRobust: Benchmarking Robustness for JEV Style Decision Models Across Text and Vision. arXiv:2610.19118. Source
- Menezes, B. L. S. et al. (2026). Manacá-1B-Instruct-2: Reproducible Safety Alignment for a Native Brazilian-Portuguese LLM. arXiv:2610.20570. Source
- Zhao, D. et al. (2026). Taking the PULSE of Medical Reasoning: Step-Level Retrieval Timing for Knowledge-Grounded Inference. arXiv:2610.20292. Source
- Zhang, Gondara & Novikova (2026). When Judges Agree and Are Wrong: Consistency-Accuracy Dissociation as a Blind Spot for Label-Free Evaluation. arXiv:2610.21128. https://arxiv.org/abs/2610.21128
- Pan et al. (2026). Rubric Judgments Lack Uncertainty: Conformal Weighting for LLM Evaluation. arXiv:2610.21214. https://arxiv.org/abs/2610.21214
- Multi-scorer basis (added 10 November 2026, clause v2): arXiv:2611.03377 (scorer choice moves accuracy up to 22 points on identical outputs); arXiv:2611.05548 (self-grading inflation); arXiv:2611.05662 (agent-as-a-judge confirmation bias); arXiv:2611.06914 (selective robustness); arXiv:2611.11965 (ChainCheck — construction-artifact control); arXiv:2611.12604 (double-blind evals — blinding); arXiv:2611.08639 (letter-forcing suppresses refusal — format freeze); arXiv:2611.08417 (Terminal-Bench 2.0 task defects); arXiv:2611.08134 (PAAI — independence tiers); arXiv:2611.09721 (MemoryDojo — stateless judging); Queen & Zou (2026), Stanford — 44% of retested LLM findings expired, mean lifespan 15.7 months (version/date stamping). All figures are paper-reported, not independently verified here; the clause depends on judge-dependence as a design risk, not on their exact values.

Prior Harmonia record: HU-PR-01, ψ Coherence Validation Under Perturbation, registered 6 October 2026, DOI 10.17605/OSF.IO/2EPJN.

### Version record

| Version | Date | Status | Change |
| --- | --- | --- | --- |
| 0.1 | 15 Oct 2026 | Draft | Initial HU-PR-02 protocol; confirmatory behavioral ψ, explicit judge-failure accounting, label-consistency checks, and exploratory internal-signal arm. |
| 0.2 | 16 Oct 2026 | Draft | Added preregistered descriptive quadrant analysis (A7) and exploratory uncertainty-weighted judge aggregation (E2); H1 unchanged. |
| 0.3 | 10 Nov 2026 | Draft — multi-scorer clause v2 frozen | Added frozen multi-scorer sensitivity clause v2 (A8, Section 7.3): two independent judges, blinding, format freeze, stateless judging, construction-artifact control, version/date stamping, independence tier, per-judge H3 robustness rule. H1 unchanged. |

0.3 — 10 November 2026 — Draft (not yet registered). Added frozen multi-scorer sensitivity clause v2 (A8, Section 7.3) as above. H1 unchanged.

0.2 — 16 October 2026 — Draft (not yet registered). Added preregistered descriptive quadrant analysis (A7, Section 7.3) and exploratory uncertainty-weighted judge aggregation (E2, Section 5) from the 16 October 2026 papers (arXiv:2610.21128; arXiv:2610.21214). H1 unchanged.

End of preregistration draft.
