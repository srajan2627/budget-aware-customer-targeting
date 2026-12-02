# Response to the professor's feedback

**Project:** Reliable Customer Targeting Under Limited Marketing Campaign Budgets

**Revision date:** December 2, 2026

**Preserved baseline:** `e73d961ae6403bb3f6d87f7c6cbf1b9b6139d9cb`

This document maps the requested changes to the additive revision. Completion is
established by `results/revision/verification.json`, not by this checklist alone.
All November 17 tracked files are preserved, including the original 26 tests and
109-scenario simulation. The historical README describes that historical state;
`README_REVISION.md` is the entry point for this revision.

| Professor's request | Implementation and evidence | Interpretation / remaining limits |
| --- | --- | --- |
| 1. Visits primary; conversion/spend secondary; detectable uplift | `configs/revision.json`; all five splits for each available outcome; `results/revision/{dataset}/minimum_detectable_uplift.csv` | Visits provide more events, but do not guarantee power in every top slice. MDE values use explicit homogeneous-population planning assumptions, not achieved model effects. |
| 2. Treatment-permutation reference plus score ranks | `all_stability_vs_null.csv`; observed pair records and 19 permutation summaries per study cell; per-action and combined Spearman correlations | Each observed and null design uses 20 refits. Nineteen permutations are a coarse descriptive reference; refit pairs are dependent. The null removes all treatment association, not just heterogeneous effects. |
| 3. Second randomized dataset | Corrected Criteo v2.1; fixed uniform 250,000-row sample from the entire release; source-row indices, source hash, and split assignments | Two actions test selection reliability, not email choice. Training is capped at 51,200; treatment allocation is the publisher's rounded 85%; privacy subsampling limits transportability. |
| 4. Baselines and both stability ablations | S-learner, weighted class transformation, cross-fitted DR-learner, honest causal forest; `all_ensemble_ablations.csv` and `outcome_stability_ablation.csv` | The ensemble is a fixed equal-weight average of three different learners. It is not a bagging experiment. Secondary-outcome stability is on split 42; visits stability covers all five splits. |
| 5. Predictive versus causal targeting | Fernández-Loría and Provost in `revision_protocol.md`; shared-fit response/T-learner comparisons, response-score deciles, rank agreement, and outcome ablations | These diagnostics assess compatibility with a bias–variance explanation; they do not prove it or identify individual treatment effects. |
| 6. Novelty and nearby papers | Explicit contribution sentence and discussion of Pacella et al., Yang et al., Zhu et al., and Verbeken et al. in protocol/results | No claim to invent stability-aware uplift selection or a new estimator. Distinction is randomized benchmarks, shared-budget multi-treatment decisions, and separated forms of stability/uncertainty. |
| 7. Five splits, ranking metrics, paired effects, interval coverage | `all_metrics_reviewed.csv`, `all_paired_comparisons_reviewed.csv`, `split_sensitivity.csv`; per-action/combined Qini, AUUC, uplift at 5/10/20%; additional 84 simulation scenarios | Five splits overlap. Their range is sensitivity, not an independent-replication CI. Visits use approximate fixed-score percentile intervals; two-sided binary sensitivity intervals are conservative; sparse-spend ranges are descriptive, without a blanket 95% coverage claim. |
| 8. Stop expanding GenAI | Excluded from the revised analysis, claims, and experiment commands | Historical prototype files are preserved as requested; no claim that generated text improves outcomes. |
| 9. Features, failures, threats, ethics | Seven Hillstrom inputs → eleven encoded columns; retain history, exclude history_segment; group disagreement and negative observed uplift; dedicated validity and ethics text | Historical purchase flags are not gender. Few Hillstrom covariates limit heterogeneity. Anonymous Criteo features cannot be independently audited for meaning/timing. Exploratory negative slices do not by themselves prove harm. |

## Evidence provided for reproducibility

- The original 26 tests plus 14 revision tests, with the run log and machine-readable summary.
- Frozen protocol, all fixed seeds, full source-row split roles, and Criteo sampling provenance.
- Saved predictions, bootstrap draws, metric definitions, permutation summaries, and simulation scenarios/results.
- Code/output hashes, numerical reconstruction checks, and a byte-for-byte preservation check against the baseline.
- A pinned Python 3.12 environment and clean-environment commands in `README_REVISION.md`.
- An executed explanatory notebook and a results draft with figures, limitations, and references.

## What remains outside the analysis package

The authors should review the revised results. The results draft should be integrated
with the final submission's required formatting and institutional author/course
information. Sharing a repository or submitting the paper to the professor is an
author action; this revision does not send either automatically.
