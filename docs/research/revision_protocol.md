# Professor-feedback revision protocol

This is an additive revision of commit `e73d961ae6403bb3f6d87f7c6cbf1b9b6139d9cb`.
The existing conversion experiments, 109-scenario simulation, reports, notebooks,
26 tests, and historical frozen protocols remain unchanged. New work uses
`code/revision`, `configs/revision.json`, `datasets/revision`, and `results/revision`.
The new run is dated December 2, 2026; it is not represented as completed before
the earlier December 1 target.

## Research question and estimands

We ask whether restricted-budget targeting produces both incremental outcomes
and reproducible contact decisions. Visits are primary; conversion and observed
spend are secondary. Each Hillstrom customer can receive no email, Men's Email,
or Women's Email, subject to one shared cap of 5%, 10%, or 20%. Criteo is a
two-action selection-reliability replication, not a replication of choosing
between two emails. Equal contact cost is assumed. No result establishes profit,
message-generation effects, or performance of a deployed campaign.

## Data, features, and separation

Hillstrom has 64,000 records. Inputs remain `recency`, `history`, `mens`, `womens`,
`newbie`, `zip_code`, and `channel`. Retaining continuous `history` excludes its
derived `history_segment`. Five numeric/binary columns plus three indicators for
each of two categorical columns give eleven encoded columns when all categories
occur in training. These are campaign-baseline purchase history and channel
attributes. `mens` and `womens` describe prior merchandise purchases, not gender.
No outcome, treatment assignment, or derived post-campaign variable enters X.
The [original publisher's data dictionary](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html?m=0)
identifies these inputs as historical attributes and the outcomes as activity
in the two weeks after the campaign.
The few covariates limit discoverable treatment-effect heterogeneity.

Use Criteo's corrected v2.1 release, verified against its 13,979,592-row count.
Draw 250,000 source-row indices uniformly without replacement using seed
20261202 across the entire file, rather than taking its first rows. Save the
indices and source hash. The twelve anonymized `f0`–`f11` columns are the supplied
predictors; exclude treatment, visit, conversion, and post-treatment `exposure`.
Anonymization prevents independently auditing the meaning/timing of individual
features. The publisher describes nonuniform privacy subsampling, so benchmark
effects do not recover the original advertisers' campaign effects.

Five treatment-stratified 80/20 splits use seeds 42, 1729, 31415, 27182, and 16180.
Unlike the historical conversion-stratified split, outcome counts are not fixed
by the new split rule. Save every source row's role. All models share assignments.
Limit training to 51,200 development rows using an outcome-independent,
treatment-stratified sample. Hillstrom uses all its development rows; Criteo
therefore uses 51,200 training and 50,000 evaluation records, with the remaining
development rows explicitly marked unused. This is a compute-bounded replication,
not full-dataset optimization. No evaluation-based tuning is performed.

Preprocessing is fitted only on each training sample. DR and forest nuisance
models use two-fold cross-fitting with `source_row` groups, keeping bootstrap
duplicates of a customer together. Nuisance-fold preprocessing is fitted afresh.
The full-sample feature transform used by the final stage sees no held-out outcome.

## Fixed learners and ablations

| Label | Exact implementation |
| --- | --- |
| Response logistic | Separate arm logistic regressions; rank by the largest active-arm outcome probability. For spend, replace logistic regression with Ridge. |
| Logistic T-learner | Same arm fits, subtracting the control prediction. |
| Response tree / tree T-learner | Separate `DecisionTreeClassifier` models, depth 3, minimum leaf 200; regressors for spend. This historical tree family is not a causal forest. |
| S-learner | One pooled depth-5 decision tree with baseline features and treatment indicators; predict each intervention and subtract control. |
| Class transformation | For each active arm versus control, classify Z=1 when binary treatment and binary outcome agree. Weight by inverse assignment probability to balance arms; transform the probability to 2p−1. |
| Transformed outcome | Spend counterpart to class transformation: regress TY/e−(1−T)Y/(1−e). The binary class transformation is not applied to continuous spending. |
| DR-learner | Cross-fitted arm outcome nuisance estimates and randomized assignment propensities generate augmented IPW pseudo-outcomes; fit a depth-3 regression tree, minimum leaf 200. |
| Causal forest | EconML 0.16.0 generalized random forest on cross-fitted outcome residuals and centered treatment indicators: 64 honest trees, depth 5, leaf 200, 45% subsamples. Multi-action treatment has two centered indicator columns. |
| Ensemble | Equal-weight average of the logistic T-learner, tree T-learner, and DR-learner effect estimates, fitted within the same resample. This is a heterogeneous ensemble, not bagging. |

The response and uplift policies share their arm fits, isolating ranking-rule
differences. Hyperparameters and ensemble weights are fixed. Baselines include
no contact and uniform-random targeting with each active action. Random policy
value uses the exact expectation across random lists; 100 separate random draws
describe allocation variation. They are not treated as model refits.

## Policy value and ranking metrics

For a policy π, the per-customer incremental IPW score is

`s_i = 1[π_i>0] Y_i {1[A_i=π_i]/e(A_i) − 1[A_i=0]/e(0)}`.

The mean estimates the incremental outcome per eligible customer. Multiplying
by 10,000 expresses additional outcomes per 10,000 eligible customers. Hillstrom
uses equal one-third assignment probabilities; Criteo uses the publisher's
rounded 0.85 treatment ratio. The latter is an approximation to the released
benchmark allocation, not an independently known exact experimental propensity.

For deployment, choose the highest-scoring action and contact at most floor(bN)
customers. Uplift policies require positive predicted benefit; response policies
fill the cap. Fixed seeded tie-breaking is shared across models and refits.

For ranking evaluation, order all customers without the positive-score filter:

- **Uplift at k:** mean incremental score among the top floor(bN) customers.
- **AUUC:** trapezoidal area under cumulative IPW gain normalized by N, with
  population fraction on the horizontal axis.
- **Qini:** AUUC minus half the all-customer gain, the area above the straight
  line connecting the origin and curve endpoint.

Report all three for each active action versus control and for the combined
best-action ranking. These are explicitly defined unstandardized IPW areas,
not numerically interchangeable with normalized library Qini coefficients.
For the combined curve, the straight-line reference randomizes the ordering
while retaining each customer's recommended action; it is not random Men's
Email targeting. The latter remains a separate policy-value comparator.

## Evaluation uncertainty and comparisons

Use 2,000 ordinary customer bootstrap draws with the same draws for every model,
metric, and contrast. Predictions, action choices, rank weights, and selected
lists remain frozen. The interval describes fixed-score evaluation uncertainty;
it does not incorporate retraining, threshold re-estimation, or new model
selection. All-zero score rows are aggregated for speed without changing the
multinomial bootstrap distribution.

Save percentile intervals, contributing-event counts, sparse flags (<10), and
zero-width flags. Initial frozen-run exports for binary outcomes also contain the envelope of the
bootstrap interval and an empirical-Bernstein bounded-score interval. This
initial sensitivity check stays nonzero when a nonempty policy observes
zero events. It relies on independent bounded scores; sample-dependent top-k
thresholds and the Criteo propensity approximation limit a universal coverage
claim. For unbounded spend, do not invent a finite bound from the observed
maximum. Report percentile intervals and coverage problems explicitly.

**Final inference review:** use `all_metrics_reviewed.csv` and
`all_paired_comparisons_reviewed.csv` for binary sensitivity limits. The
one-sided empirical-Bernstein inequality requires allocating alpha/2 to each
tail for a two-sided interval. The reviewed radius is
`sqrt(2*s²*log(4/alpha)/n) + 7*R*log(4/alpha)/(3*(n-1))`, where R is the
bounded-score range. It is reported directly as a sensitivity interval around
the mean, without claiming universal coverage for adaptive top-k selection.
The review retains initial frozen-run exports and leaves point estimates and
bootstrap intervals unchanged. It rechecks the corrected radius against the
same initial event draws in all 72 binary simulation scenarios;
`simulation/coverage_reviewed.csv` is the final interval-coverage table.

Each learned policy is paired with random action 1 and logistic response at each
budget. Report raw effect, effect per 10,000, bootstrap CI, conservative binary
sensitivity CI, and standardized score difference. Apply Holm adjustment to the
asymptotic paired-score p-values within each dataset/outcome/split family.
Sparse-sample p-values remain unreliable despite adjustment. No winner is
chosen by these comparisons. Five overlapping splits are sensitivity analyses,
not five independent trials; do not divide their standard deviation by √5 to
claim a new independent-sample confidence interval.

## Retraining reliability and null reference

For each study cell, train on twenty within-arm bootstrap resamples and score
the same evaluation customers. Stochastic model seeds also vary reproducibly
between refits, so this is total retraining instability rather than a pure
training-data-only variance component. Matched seeds are reused across outcomes
and permutation designs. Run visits on all five splits; run secondary
outcomes on split 42. Compare mean pairwise exact-k overlap, Jaccard, positive-cap
overlap, and email agreement among customers shared by the exact-k candidate
lists. The latter is candidate email-choice stability; positive-cap audience
overlap separately describes the deployed lists after eligibility filtering. Report score
Spearman correlation for the combined score and each active action. Constant
scores have undefined correlation, not perfect correlation. Report valid-pair
counts; the 190 refit pairs share models and are not 190 independent observations.
Criteo has no active-treatment choice, so omit trivial email agreement.

For each of nineteen null replicates, shuffle treatment labels once on distinct
training rows, then carry out the same twenty-refit analysis. Keep the shuffled
labels fixed when resampling each source customer. This preserves X–Y structure
but destroys the treatment association; it is an all-treatment-signal null,
not a null of homogeneous nonzero effects. It is more relevant than overlap
against independent random lists, but high null stability can still arise from
stable prognostic features and fixed tie handling.

Every reported stability summary has its corresponding null mean and empirical
2.5%/97.5% reference quantiles. With nineteen permutations these quantiles and
upper-tail proportions are coarse (minimum p=0.05), and are not precise 95%
confidence intervals or a basis for strong significance claims. Save individual
null summaries, not only their average. Ensemble-minus-single stability
differences use matched refit pairs and matched permutation contrasts. Compare
outcomes using the same split, resample seeds, budgets, and measures.

## Power, inference self-checks, and interpretation

Minimum detectable uplift is reported per outcome, budget, split, and action.
It uses a normal approximation with two-sided α=.05 and target power .80, with
development-control moments as a homogeneous selected-population assumption.
Binary rates vary under the alternative; spend assumes an additive mean shift
and unchanged conditional variance. Values are conditional planning quantities,
not retrospective observed power or guarantees for between-model comparisons.

The new independent simulation uses 72 binary scenarios (two evaluation sizes
and allocation schemes, three budgets, four control rates, three effect sizes)
and twelve zero-inflated Gamma spending scenarios. Each uses 2,000 trials and
2,000 bootstraps, saving bias, coverage, width, zero-width frequency, and positive
detection rate. Include Wilson Monte Carlo intervals for binary coverage. Keep
the earlier 109-scenario simulation unchanged. Simulation coverage is evidence
for the specified data-generating processes, not proof of universal coverage.

Test the predictive-versus-causal explanation using (a) outcome-choice stability
and paired policy contrasts, (b) response-score deciles with held-out incremental
outcomes, and (c) response/uplift ranking agreement. These diagnostics can support
or contradict the proposed mechanism but cannot reveal individual causal truth.

## Failure analysis, threats, and ethics

Use predefined history quartiles (development cutoffs), channel, geography
category, and newcomer groups to examine contact-list and treatment-choice
disagreements. Report negative observed held-out uplift for recommended groups
with sample counts and uncertainty. A negative estimate alone does not establish
harm. Groups overlap; all subgroup comparisons are exploratory.
Group disagreement compares the nine fitted policy variants on split 42,
including response baselines and any degenerate zero-effect learner. It is
between-model disagreement, distinct from the within-model retraining measures.
An uninformative S-learner can therefore contribute to these disagreement rates.

Internal threats include rare events, multiple comparisons, prior full-data
EDA, repeated evaluation reuse, approximate intervals, model misspecification,
and limited permutation resolution. External threats include Hillstrom's single
2008 retailer campaign and Criteo's anonymization/privacy sampling; the second
dataset broadens selection-reliability evidence but not multi-email generality.
Construct threats include the gap between offline uplift, actual deployment
value, contact costs, and long-term customer outcomes. Stable lists can be
consistently ineffective. Behavioral targeting can manipulate susceptible
customers or systematically exclude groups. The study has no protected-class
fairness assessment and does not infer gender from merchandise flags.

GenAI is excluded from the revised analysis and paper claims. Historical
prototype code is retained without expansion. Segmentation remains supporting
interpretation, not a new primary contribution.

## Related work and contribution

Fernández-Loría and Provost (2022) describe a causal bias–variance tradeoff:
outcome prediction can be preferable for targeting when its informative signal
outweighs the extra estimation variance of treatment-effect scores. This is a
possible explanation to test, not a theorem that response models always win.

Pacella, Papadia, and Giliberti (2026) already study stability-aware policy
selection. Yang, Liu, and Huang (2026) investigate uplift metrics and robustness
under structural biases, including semi-synthetic evaluation. We therefore do
not claim to invent uplift stability. Our contribution is **a comparative
reliability audit of randomized benchmarks, including multiple treatments under
one shared budget, that separates audience stability from treatment-choice
stability and evaluation uncertainty from retraining instability**.

Zhu et al. (2025) describe limitations of conventional ranking metrics for
binary negative outcomes. Verbeken et al. (2025) propose pROCini using ordinal
dominance graphs and more outcome information. These motivate reporting several
metrics alongside policy value; this project does not implement PUC or pROCini,
or claim that Qini/AUUC fully resolve evaluation validity.

Primary sources:

- Fernández-Loría & Provost, *Causal Classification: Treatment Effect Estimation vs. Outcome Prediction*, JMLR 23(59), 2022: https://www.jmlr.org/papers/v23/19-480.html
- Pacella, Papadia & Giliberti, *Stability-Aware Uplift Policy Selection for Customer Retention: From Predictive Scores to Actionable Segments*, Applied Sciences 16(10), 4918, 2026: https://www.mdpi.com/2076-3417/16/10/4918
- Yang, Liu & Huang, *Evaluating Uplift Modeling under Structural Biases: Insights into Metric Stability and Model Robustness*, 2026: https://arxiv.org/abs/2603.20775
- Zhu et al., *Rethinking Causal Ranking: A Balanced Perspective on Uplift Model Evaluation*, ICML 2025: https://proceedings.mlr.press/v267/zhu25s.html
- Verbeken et al., *Uplift Model Evaluation with Ordinal Dominance Graphs*, JMLR 26(90), 2025: https://www.jmlr.org/papers/v26/22-1455.html
- Criteo AI Lab, corrected dataset and privacy caveats: https://ailab.criteo.com/criteo-uplift-prediction-dataset/ ; publisher mirror: https://huggingface.co/datasets/criteo/criteo-uplift
- EconML generalized causal forest implementation: https://www.pywhy.org/EconML/_autosummary/econml.grf.CausalForest.html
- Maurer & Pontil, *Empirical Bernstein Bounds and Sample Variance Penalization*, COLT 2009: https://arxiv.org/abs/0907.3740
