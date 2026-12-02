# Reliable Customer Targeting Under Limited Marketing Campaign Budgets

## Revised empirical results — December 2026

Manav Mendonca and Srajan Jain · CIS 631 · Minnesota State University, Mankato

This results draft accompanies the revised protocol and executable evidence package. It describes completed runs, not the November revision plan. It does not replace the original reports.

## Abstract

We evaluated budget-constrained targeting on Hillstrom and a frozen 250,000-row sample of corrected Criteo v2.1. Visits are primary, with conversion and spending as secondary outcomes where available. Nine policy variants, repeated splits, matched treatment-permutation references, and independent interval simulations distinguish audience stability, treatment choice, and evaluation uncertainty. Results depend on outcome, model, budget, and split; list consistency alone does not establish causal targeting value. Sparse-outcome inference remains a material limitation.

## Contribution and literature positioning

Our contribution is a comparative reliability audit of randomized benchmarks, including multiple treatments under one shared budget, that separates audience stability from treatment-choice stability and evaluation uncertainty from retraining instability. We do not introduce a new uplift estimator or claim to invent stability-aware selection. Fernández-Loría and Provost motivate testing whether response prediction can outperform noisier causal rankings; Pacella et al. and Yang et al. are adjacent work. Zhu et al. and Verbeken et al. motivate caution about interpreting ranking metrics. Full references and methodological differences appear in [the protocol](revision_protocol.md#related-work-and-contribution).

## Design

Five treatment-stratified splits use common training and evaluation customers for every model. Hillstrom uses 51,200 training and 12,800 evaluation rows. Criteo uses 51,200 training rows and 50,000 evaluation rows from the frozen sample. Models include response and T-learners, S-learner, weighted class transformation, cross-fitted DR-learner, an honest causal forest, and a fixed heterogeneous ensemble. Spending uses regression and transformed outcomes. The original seven Hillstrom inputs encode to eleven columns; history_segment and post-treatment variables are excluded. Criteo uses twelve supplied anonymized covariates and excludes exposure. See [the complete protocol](revision_protocol.md) for all formulas and caveats.

## Primary outcome: policy value

The following values are incremental visits per 10,000 eligible customers at a 10% shared contact cap. Ranges describe variation across five overlapping splits, not confidence intervals. Paired comparisons and bootstrap intervals at all three budgets, for each active treatment and the combined policy, are retained in the CSV evidence.

At the 10% cap, the logistic T-learner averages 129.4 additional visits per 10,000 eligible Hillstrom customers, versus 121.9 for logistic response and 73.1 for random Men's Email. On Criteo, the corresponding values are 49.7, 49.5, and 7.7. These are average point estimates across overlapping splits. They do not establish a unique best model, and the earlier conversion-only response advantage should not be generalized to every outcome. The Criteo S-learner contacts nobody in all five primary fits, yielding zero policy increment rather than evidence of a successful policy. Criteo values are benchmark-scale IPW estimates under the approximate released-data allocation, not forecasts of the original advertisers' campaign effects.

| dataset | model | mean visits / 10k | split minimum | split maximum |
| --- | --- | --- | --- | --- |
| criteo | causal_forest | 47.86 | 7.92 | 86.35 |
| criteo | class_transformation | 17.43 | -19.45 | 49.10 |
| criteo | dr_learner | 45.40 | 15.76 | 74.98 |
| criteo | ensemble | 39.95 | 5.25 | 90.35 |
| criteo | random_action_1 | 7.69 | 4.21 | 12.93 |
| criteo | response_logistic | 49.49 | 9.65 | 94.12 |
| criteo | response_tree | 43.87 | 9.02 | 100.86 |
| criteo | s_learner | 0.00 | 0.00 | 0.00 |
| criteo | t_logistic | 49.69 | 32.71 | 74.67 |
| criteo | t_tree | 27.64 | -10.98 | 80.39 |
| hillstrom | causal_forest | 122.34 | 82.03 | 154.69 |
| hillstrom | class_transformation | 131.25 | 82.03 | 161.72 |
| hillstrom | dr_learner | 134.06 | 96.09 | 157.03 |
| hillstrom | ensemble | 125.62 | 75.00 | 150.00 |
| hillstrom | random_action_1 | 73.12 | 63.52 | 82.27 |
| hillstrom | random_action_2 | 47.39 | 38.91 | 56.02 |
| hillstrom | response_logistic | 121.88 | 53.91 | 161.72 |
| hillstrom | response_tree | 115.78 | 42.19 | 166.41 |
| hillstrom | s_learner | 99.84 | 63.28 | 157.03 |
| hillstrom | t_logistic | 129.38 | 79.69 | 150.00 |
| hillstrom | t_tree | 102.19 | 70.31 | 131.25 |

![Visit policy split sensitivity](../../results/revision/figures/visit_policy_split_sensitivity.png)

### Paired model differences

On the prespecified reference split 42, the following effects compare each model with logistic response at the 10% cap. Positive values favor the named model. These pointwise paired-bootstrap intervals retain the shared evaluation customers; they are not pooled intervals over five splits or multiplicity-adjusted intervals. An interval crossing zero does not establish a difference. All random-targeting contrasts, other budgets, split-specific effects, and Holm diagnostics remain in the evidence tables.

| dataset | model | difference / 10k | 95% low / 10k | 95% high / 10k |
| --- | --- | --- | --- | --- |
| hillstrom | causal_forest | -4.69 | -58.59 | 49.22 |
| hillstrom | class_transformation | 7.03 | -42.19 | 51.56 |
| hillstrom | dr_learner | 23.44 | -25.78 | 70.31 |
| hillstrom | ensemble | 7.03 | -42.19 | 51.56 |
| hillstrom | response_tree | 16.41 | -30.47 | 63.34 |
| hillstrom | s_learner | 23.44 | -35.16 | 79.75 |
| hillstrom | t_logistic | 7.03 | -42.19 | 53.91 |
| hillstrom | t_tree | -16.41 | -72.66 | 37.50 |
| criteo | causal_forest | -22.35 | -56.24 | 12.71 |
| criteo | class_transformation | -22.67 | -54.59 | 8.63 |
| criteo | dr_learner | -32.78 | -72.08 | 7.22 |
| criteo | ensemble | -23.53 | -55.30 | 8.86 |
| criteo | response_tree | -9.10 | -28.31 | 8.71 |
| criteo | s_learner | -71.76 | -114.67 | -28.70 |
| criteo | t_logistic | -4.78 | -36.00 | 28.00 |
| criteo | t_tree | -25.41 | -49.34 | 0.39 |

### Per-treatment and combined ranking metrics

The logistic T-learner on visits, split 42, illustrates the metric definitions below; every model and all budgets are in `all_metrics_reviewed.csv`. Entries are estimates with pointwise 95% bootstrap ranges in brackets. AUUC and Qini are unstandardized probability-scale areas; uplift at 10% is incremental visit probability per selected customer. Hillstrom actions 1 and 2 denote Men's and Women's Email; Criteo action 1 is treatment. The combined Hillstrom curve retains model-selected actions and differs from its single-treatment curves. Criteo has one active action, so its combined and action-1 curves coincide.

| dataset | scope | AUUC | Qini | uplift at 10% |
| --- | --- | --- | --- | --- |
| criteo | action_1 | 0.0077 [0.0037, 0.0115] | 0.0028 [0.0007, 0.0049] | 0.0670 [0.0333, 0.0996] |
| criteo | combined | 0.0077 [0.0037, 0.0115] | 0.0028 [0.0007, 0.0049] | 0.0670 [0.0333, 0.0996] |
| hillstrom | action_1 | 0.0418 [0.0320, 0.0525] | 0.0018 [-0.0033, 0.0067] | 0.1477 [0.0820, 0.2156] |
| hillstrom | action_2 | 0.0279 [0.0190, 0.0373] | 0.0064 [0.0016, 0.0112] | 0.0305 [-0.0234, 0.0797] |
| hillstrom | combined | 0.0401 [0.0301, 0.0504] | 0.0001 [-0.0050, 0.0048] | 0.1406 [0.0726, 0.2086] |

## Reliability against the correct reference

At a 5% budget on split 42, compare observed mean overlap with refits of treatment-shuffled training data. The null preserves prognostic X–Y structure, so a response model can remain stable without treatment signal. These ranges come from only nineteen permutations and are coarse descriptive references, not precise confidence intervals. Pairwise comparisons share refits.

| dataset | model | observed % | null mean % | null 2.5% | null 97.5% | rank rho | null rank rho |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hillstrom | causal_forest | 34.74 | 27.14 | 15.22 | 55.82 | 0.61 | 0.35 |
| hillstrom | class_transformation | 53.32 | 27.54 | 15.83 | 45.19 | 0.43 | 0.46 |
| hillstrom | dr_learner | 26.15 | 20.54 | 13.25 | 39.79 | 0.49 | 0.14 |
| hillstrom | ensemble | 43.12 | 21.12 | 13.29 | 34.29 | 0.52 | 0.26 |
| hillstrom | response_logistic | 85.92 | 87.61 | 86.01 | 89.20 | 0.98 | 0.99 |
| hillstrom | response_tree | 36.68 | 31.06 | 24.70 | 41.82 | 0.78 | 0.75 |
| hillstrom | s_learner | 18.58 | 61.16 | 36.56 | 83.82 | 0.20 | 0.08 |
| hillstrom | t_logistic | 53.41 | 33.98 | 18.47 | 45.39 | 0.65 | 0.41 |
| hillstrom | t_tree | 31.05 | 16.53 | 12.63 | 23.60 | 0.38 | 0.19 |
| criteo | causal_forest | 40.96 | 39.53 | 27.28 | 53.44 | 0.60 | 0.36 |
| criteo | class_transformation | 33.59 | 40.33 | 27.05 | 58.52 | 0.30 | 0.45 |
| criteo | dr_learner | 34.97 | 50.88 | 41.71 | 61.18 | 0.13 | 0.12 |
| criteo | ensemble | 47.81 | 38.14 | 28.21 | 50.22 | 0.50 | 0.24 |
| criteo | response_logistic | 97.04 | 96.58 | 95.99 | 96.95 | 0.99 | 0.99 |
| criteo | response_tree | 83.44 | 82.60 | 80.37 | 86.77 | 0.89 | 0.88 |
| criteo | s_learner | 100.00 | 99.35 | 93.91 | 100.00 | — | — |
| criteo | t_logistic | 74.93 | 49.25 | 36.30 | 65.45 | 0.77 | 0.35 |
| criteo | t_tree | 42.08 | 37.30 | 30.93 | 43.87 | 0.29 | 0.18 |

Hillstrom candidate email-choice agreement among customers shared by both exact-k lists (5% budget, split 42) is shown separately below. This is conditional on inclusion in both candidate lists; it is not agreement on the final positive-cap lists.

| model | email agreement % | null email agreement % | valid_pairs |
| --- | --- | --- | --- |
| causal_forest | 93.93 | 74.76 | 190 |
| class_transformation | 95.75 | 73.78 | 190 |
| dr_learner | 89.43 | 54.79 | 187 |
| ensemble | 79.02 | 66.93 | 190 |
| response_logistic | 95.54 | 66.36 | 190 |
| response_tree | 66.57 | 60.50 | 190 |
| s_learner | 92.65 | 85.82 | 179 |
| t_logistic | 99.45 | 74.96 | 190 |
| t_tree | 53.29 | 62.87 | 182 |

![Permutation reference](../../results/revision/figures/stability_vs_permutation.png)

Criteo has only one active treatment; reporting 100% active-treatment agreement there would be uninformative. Constant predictions and empty positive-cap policies are explicitly flagged. Full Spearman, Jaccard, positive-cap overlap, and Hillstrom email agreement results are in `all_stability_vs_null.csv`.

## Ensemble and outcome ablations

The ensemble averages logistic T-learner, tree T-learner, and DR scores using fixed equal weights. Its comparisons with each constituent use matched refit pairs and matched permutation contrasts. An ensemble need not improve stability over every component. Outcome comparisons keep the split, sampling seeds, budgets, and measures fixed. Spending differs from binary outcomes in both rarity and magnitude variability, so its instability cannot be attributed to rarity alone.

| dataset | outcome | reference | observed_difference | null_mean |
| --- | --- | --- | --- | --- |
| hillstrom | visit | t_logistic | -0.1028 | -0.1286 |
| hillstrom | visit | t_tree | 0.1208 | 0.0460 |
| hillstrom | visit | dr_learner | 0.1697 | 0.0058 |
| hillstrom | conversion | t_logistic | -0.0691 | -0.1335 |
| hillstrom | conversion | t_tree | 0.0802 | 0.0427 |
| hillstrom | conversion | dr_learner | 0.0641 | -0.0342 |
| hillstrom | spend | t_logistic | -0.1039 | -0.0607 |
| hillstrom | spend | t_tree | 0.0615 | 0.0264 |
| hillstrom | spend | dr_learner | 0.0079 | -0.0775 |
| criteo | visit | t_logistic | -0.2712 | -0.1111 |
| criteo | visit | t_tree | 0.0573 | 0.0084 |
| criteo | visit | dr_learner | 0.1285 | -0.1275 |
| criteo | conversion | t_logistic | -0.0992 | -0.1426 |
| criteo | conversion | t_tree | 0.0416 | -0.0271 |
| criteo | conversion | dr_learner | -0.0580 | -0.2591 |

![Outcome stability](../../results/revision/figures/outcome_stability.png)

These results extend the multi-treatment audience/action distinction and separated uncertainty analysis; they do not claim that stability-aware uplift evaluation itself is new relative to Pacella et al., or replace the structural-bias analysis of Yang et al.

## Conditional minimum detectable uplift

These are normal-approximation planning values for 80% power at two-sided alpha .05, assuming homogeneous selected-population moments estimated from development controls. They are not observed power or guarantees for between-model comparisons. Binary uplift is an absolute probability change; percentage points are also shown. Spending is in the original monetary units per selected customer. The ratio to the control mean helps compare relative effect requirements across differently scaled outcomes.

| dataset | outcome | budget | control_mean | minimum_detectable_uplift | minimum_detectable_percentage_points | MDE / control mean |
| --- | --- | --- | --- | --- | --- | --- |
| hillstrom | visit | 0.0500 | 0.1058 | 0.0934 | 9.3411 | 0.8826 |
| hillstrom | visit | 0.1000 | 0.1058 | 0.0650 | 6.5033 | 0.6145 |
| hillstrom | visit | 0.2000 | 0.1058 | 0.0455 | 4.5459 | 0.4295 |
| hillstrom | conversion | 0.0500 | 0.0055 | 0.0249 | 2.4929 | 4.5203 |
| hillstrom | conversion | 0.1000 | 0.0055 | 0.0167 | 1.6729 | 3.0335 |
| hillstrom | conversion | 0.2000 | 0.0055 | 0.0113 | 1.1349 | 2.0580 |
| hillstrom | spend | 0.0500 | 0.6527 | 3.2687 | — | 5.0080 |
| hillstrom | spend | 0.1000 | 0.6527 | 2.3056 | — | 3.5324 |
| hillstrom | spend | 0.2000 | 0.6527 | 1.6281 | — | 2.4944 |
| criteo | visit | 0.0500 | 0.0394 | 0.0317 | 3.1696 | 0.8037 |
| criteo | visit | 0.1000 | 0.0394 | 0.0223 | 2.2305 | 0.5656 |
| criteo | visit | 0.2000 | 0.0394 | 0.0157 | 1.5717 | 0.3985 |
| criteo | conversion | 0.0500 | 0.0018 | 0.0072 | 0.7224 | 3.9644 |
| criteo | conversion | 0.1000 | 0.0018 | 0.0050 | 0.5003 | 2.7457 |
| criteo | conversion | 0.2000 | 0.0018 | 0.0035 | 0.3484 | 1.9120 |

## Interval choice and simulation coverage

We retain ordinary paired percentile bootstrap intervals for visits as approximate fixed-score evaluation intervals. In the binary scenarios with control rates at least 4%, their empirical coverage ranged from 93.55% to 96.30%, so nominal 95% coverage is approximate even in this range. For sparse conversion, use the two-sided empirical-Bernstein interval as a sensitivity interval and avoid decisions based on a zero-width bootstrap. This sensitivity interval is very conservative in the tested scenarios. For unbounded, sparse spend, percentile ranges are descriptive: the simulation does not support a blanket 95% coverage claim, and no statistically conclusive spending improvement is asserted.

| outcome_type | method | min_coverage | max_coverage | max_zero_width |
| --- | --- | --- | --- | --- |
| binary | percentile_bootstrap | 0.7045 | 1.0000 | 0.6665 |
| binary | two_sided_bernstein | 0.9990 | 1.0000 | 0.0000 |
| spend | percentile_bootstrap | 0.3920 | 0.9800 | 0.1265 |

![Interval coverage](../../results/revision/figures/interval_coverage.png)

There are 84 additional scenarios with 2,000 trials each. These supplement, rather than overwrite, the historical 109 scenarios. Coverage concerns fixed policies under specified data-generating processes, not arbitrary adaptive selection or every model contrast.

## Predictive-versus-causal mechanism

Response and T-learner policies share their underlying arm fits; differences therefore isolate the ranking rule. The table gives held-out response/uplift score rank agreement. The corresponding response-score decile files relate predicted response levels to observed held-out incremental outcomes. Interpret these alongside paired policy effects and the outcome stability ablation: compatibility with the bias–variance explanation is not identification of an individual treatment effect or proof of the mechanism.

| dataset | outcome | response | uplift | spearman |
| --- | --- | --- | --- | --- |
| hillstrom | visit | response_logistic | t_logistic | 0.5284 |
| hillstrom | visit | response_tree | t_tree | 0.3726 |
| hillstrom | conversion | response_logistic | t_logistic | 0.6314 |
| hillstrom | conversion | response_tree | t_tree | 0.6894 |
| hillstrom | spend | response_logistic | t_logistic | 0.6822 |
| hillstrom | spend | response_tree | t_tree | 0.8141 |
| criteo | visit | response_logistic | t_logistic | 0.7063 |
| criteo | visit | response_tree | t_tree | 0.6697 |
| criteo | conversion | response_logistic | t_logistic | 0.3220 |
| criteo | conversion | response_tree | t_tree | 0.4439 |

![Response-score diagnostic](../../results/revision/figures/response_score_diagnostic.png)

For visits on split 42, the highest response-score decile has the largest observed uplift on each dataset, although the Hillstrom relationship is not monotonic. This is compatible with prognostic scores carrying useful treatment-benefit information. Hillstrom conversion does not show a clean increasing relationship, and sparse Criteo conversion deciles include collapsed bootstrap intervals. These mixed diagnostics support retaining response baselines, not a universal claim that predictive targeting is superior.

## Failure analysis

Groups use development-defined history quartiles and existing baseline categories, or anonymized Criteo feature quartiles. The counts below include overlapping exploratory groups; they are not counts of independently confirmed harmful segments. Negative observed uplift is reported with sample sizes, contributing events, and uncertainty.

| dataset | outcome | negative_slices | slices_tested | sparse_slices |
| --- | --- | --- | --- | --- |
| criteo | conversion | 82 | 234 | 90 |
| criteo | visit | 32 | 225 | 10 |
| hillstrom | conversion | 97 | 757 | 712 |
| hillstrom | spend | 159 | 756 | 707 |
| hillstrom | visit | 35 | 519 | 87 |

Examples of the most negative estimates (small slices can be noisy):

| dataset | outcome | model | budget | group | recommended_action | selected_n | observed_increment_per_selected | bootstrap_low | bootstrap_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hillstrom | visit | causal_forest | 0.2000 | zip_code=Urban | 2 | 1 | -3.0000 | -3.0000 | -3.0000 |
| hillstrom | visit | causal_forest | 0.2000 | channel=Multichannel | 2 | 1 | -3.0000 | -3.0000 | -3.0000 |
| hillstrom | visit | causal_forest | 0.2000 | history_quartile=4 | 2 | 1 | -3.0000 | -3.0000 | -3.0000 |
| hillstrom | conversion | s_learner | 0.1000 | zip_code=Suburban | 1 | 306 | -0.0490 | -0.0980 | -0.0098 |
| hillstrom | conversion | s_learner | 0.0500 | mens=1 | 1 | 166 | -0.0361 | -0.0904 | 0.0000 |
| hillstrom | conversion | s_learner | 0.0500 | zip_code=Suburban | 1 | 113 | -0.0265 | -0.0796 | 0.0000 |
| hillstrom | spend | ensemble | 0.0500 | zip_code=Suburban | 2 | 20 | -15.8310 | -47.4930 | 0.0000 |
| hillstrom | spend | dr_learner | 0.0500 | zip_code=Suburban | 2 | 20 | -15.8310 | -47.4930 | 0.0000 |
| hillstrom | spend | dr_learner | 0.1000 | zip_code=Suburban | 2 | 20 | -15.8310 | -47.4930 | 0.0000 |
| criteo | visit | t_tree | 0.0500 | f0_quartile=3 | 1 | 233 | -0.1936 | -0.4393 | 0.0388 |
| criteo | visit | causal_forest | 0.0500 | f2_quartile=3 | 1 | 92 | -0.1662 | -0.4350 | 0.0512 |
| criteo | visit | response_logistic | 0.0500 | f2_quartile=3 | 1 | 27 | -0.1598 | -0.6972 | 0.1743 |
| criteo | conversion | class_transformation | 0.0500 | f1_quartile=2 | 1 | 38 | -0.2167 | -0.8875 | 0.3509 |
| criteo | conversion | class_transformation | 0.1000 | f1_quartile=2 | 1 | 39 | -0.2112 | -0.8753 | 0.3318 |
| criteo | conversion | class_transformation | 0.2000 | f1_quartile=2 | 1 | 41 | -0.2009 | -0.8034 | 0.3443 |

Groups with the most contact-selection disagreement:

| dataset | outcome | budget | group | n | mean_pairwise_audience_disagreement | mean_active_action_disagreement |
| --- | --- | --- | --- | --- | --- | --- |
| hillstrom | visit | 0.2000 | mens=0 | 5823 | 0.2779 | 0.3304 |
| hillstrom | visit | 0.2000 | zip_code=Rural | 1825 | 0.2650 | 0.0719 |
| hillstrom | visit | 0.2000 | womens=1 | 7081 | 0.2342 | 0.2260 |
| hillstrom | conversion | 0.2000 | history_quartile=4 | 3198 | 0.4013 | 0.2008 |
| hillstrom | conversion | 0.2000 | channel=Multichannel | 1577 | 0.3989 | 0.2976 |
| hillstrom | conversion | 0.1000 | channel=Multichannel | 1577 | 0.2957 | 0.3463 |
| hillstrom | spend | 0.2000 | history_quartile=4 | 3198 | 0.3776 | 0.1790 |
| hillstrom | spend | 0.2000 | channel=Multichannel | 1577 | 0.3383 | 0.2647 |
| hillstrom | spend | 0.1000 | history_quartile=4 | 3198 | 0.3134 | 0.1157 |
| criteo | visit | 0.2000 | f2_quartile=2 | 11333 | 0.4280 | — |
| criteo | visit | 0.2000 | f1_quartile=2 | 636 | 0.3936 | — |
| criteo | visit | 0.1000 | f1_quartile=2 | 636 | 0.3394 | — |
| criteo | conversion | 0.2000 | f0_quartile=1 | 13239 | 0.4127 | — |
| criteo | conversion | 0.2000 | f1_quartile=2 | 636 | 0.3974 | — |
| criteo | conversion | 0.2000 | f2_quartile=2 | 11333 | 0.3669 | — |

### Why some apparently stable policies are uninformative

The following split-42 fits assigned zero treatment effect to almost every evaluation customer. A constant-effect score can produce perfect exact-k overlap simply because the tie order is fixed, while its positive-cap policy contacts nobody. This is a model failure case to disclose, not a successful targeting result. A pooled response tree may ignore treatment when treatment contributes little to its prediction objective.

| dataset | outcome | model | fraction_all_action_scores_zero | unique_best_scores |
| --- | --- | --- | --- | --- |
| criteo | visit | s_learner | 1.0000 | 1 |
| criteo | conversion | s_learner | 1.0000 | 1 |

For Hillstrom visits at the 20% cap, high disagreement occurs among customers with no prior Men’s-merchandise purchases, rural ZIP classifications, and prior Women’s-merchandise purchases. These are overlapping historical-purchase/context groups, not demographic identities. They differ in signals about prior engagement and merchandise mix; the observed pattern is compatible with models using those limited signals differently, but does not establish why a particular customer benefits. Criteo groups describe anonymous feature ranges, so an equally specific behavioral explanation is not supported.

## Threats to validity

**Internal:** prior EDA and repeated evaluation reuse, rare events, multiple comparisons, model misspecification, approximate propensity and interval calculations, and coarse permutation resolution. Holm adjustments are supplied for paired-score diagnostics, but sparse asymptotic p-values remain unreliable. Five overlapping splits do not yield five independent experiments.

**External:** Hillstrom is one 2008 retailer campaign with few covariates. Criteo broadens selection-reliability evidence, but its anonymization, publisher subsampling, and binary treatment differ from the multi-email problem. Training uses a compute-bounded subset of Criteo, not the full release.

**Construct:** offline uplift and reproducible lists are imperfect proxies for deployment value, especially with equal-cost assumptions, short outcome windows, no net-profit analysis, and no direct individual counterfactual labels. Fixed tie-breaking can make uninformative scores appear stable.

## Ethics and scope

Behavior-based targeting can manipulate susceptible customers or exclude groups from opportunities. No protected-class fairness claim is possible with these covariates. Merchandise-history indicators are not treated as gender. GenAI is excluded from this analysis and its effectiveness claims; historical prototype files are preserved only as historical artifacts. Segmentation remains supporting interpretation.

## Reproducibility and evidence

See [README_REVISION.md](../../README_REVISION.md) for the clean-environment commands, dependencies, and evidence map. Source-row samples, split assignments, model predictions, bootstrap draws, null summaries, simulation scenarios, code/configuration hashes, and verification records accompany the results. `verification.json` checks that all original tracked files are byte-for-byte unchanged and reconstructs new metric estimates and interval endpoints from saved evidence.
