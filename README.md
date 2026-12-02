# Reliable Customer Targeting Under Limited Marketing Campaign Budgets

**CIS 631 · Machine Learning · Fall 2026**  
Minnesota State University, Mankato  
**Authors:** Manav Mendonca and Srajan Jain

When a campaign can contact only a small share of customers, can a model select people who benefit from contact—and keep selecting similar people after retraining?

We compare **response targeting** (who is likely to respond after contact) with **uplift targeting** (whose outcome contact is expected to improve). We measure incremental outcomes, contact-list stability, and treatment-choice agreement under shared **5%, 10%, and 20% contact caps**, separating evaluation uncertainty, retraining instability, and random targeting variation.

**Updated December 2, 2026:** the professor-feedback experiments are completed and published. **Visits are now primary**; conversion and spend remain secondary where available. The results draft still needs author review and integration into the final paper.

[Results and figures](docs/research/revision_results.md) · [Walkthrough notebook](notebooks/Final_Revision_Walkthrough.ipynb) · [Protocol and references](docs/research/revision_protocol.md) · [Feedback response](docs/research/feedback_response.md)

## Study design

| Dataset | Study sample | Training / evaluation rows per split | Actions and outcomes |
| --- | ---: | ---: | --- |
| Hillstrom | 64,000 | 51,200 / 12,800 | Men's Email, Women's Email, no email; visits, conversion, spend |
| Corrected Criteo v2.1 | Fixed 250,000-row sample | 51,200 / 50,000 | Treatment versus control; visits and conversion |

Criteo tests **selection reliability**, not two-email choice. Training is capped for compute. [Dataset provenance](datasets/revision/criteo_source.json) records the source and CC BY-NC-SA 4.0 license.

- **Models:** response models and T-learners with logistic/linear and tree bases; pooled-tree S-learner; weighted class transformation; cross-fitted DR-learner; honest causal forest; equal-weight ensemble of the two T-learners and DR-learner. Random targeting and no contact provide references. Spend uses regression/transformed outcomes. The tree T-learner fits separate arm-specific trees; it is distinct from the causal forest.
- **Validation:** five shared, treatment-stratified splits with seeds `42, 1729, 31415, 27182, 16180`; 2,000 paired evaluation bootstraps. Visits stability covers all five splits; secondary-outcome stability uses split 42. Each stability cell has 20 observed refits and 19 matched treatment-label permutations, each with 20 refits.
- **Features:** Hillstrom uses `recency`, `history`, `mens`, `womens`, `newbie`, `zip_code`, and `channel`: seven pre-treatment inputs become eleven encoded columns. `history_segment` is excluded. Criteo uses `f0`–`f11`; exposure and outcomes are excluded from predictors. Preprocessing is fitted on training data only.
- **Policy:** at most one active action per customer under one shared cap, assuming equal contact costs. Uplift policies contact positive predicted benefits only and may leave budget unused.

## Main results

### Incremental visits

**Additional visits per 10,000 eligible customers at a 10% contact cap**, averaged across five splits. These are inverse-probability-weighted point estimates, not profit forecasts or confidence intervals.

| Policy | Hillstrom | Criteo |
| --- | ---: | ---: |
| Logistic response | 121.88 | 49.49 |
| Tree response | 115.78 | 43.87 |
| Logistic T-learner | 129.38 | 49.69 |
| Tree T-learner | 102.19 | 27.64 |
| S-learner | 99.84 | 0.00 |
| Class transformation | 131.25 | 17.43 |
| DR-learner | 134.06 | 45.40 |
| Causal forest | 122.34 | 47.86 |
| Ensemble | 125.62 | 39.95 |
| Random Men's Email / Criteo treatment | 73.12 | 7.69 |
| Random Women's Email | 47.39 | — |

**There is no established universal winner.** DR has the highest mean here on Hillstrom; logistic T-learning has the highest on Criteo. On reference split 42, every uplift model's paired 95% bootstrap comparison with logistic response crosses zero on Hillstrom; on Criteo, all do except the inferior S-learner. Overlapping splits measure sensitivity, not independent replications. The earlier conversion-only response advantage does not generalize to every outcome.

The Criteo S-learner contacts nobody in all five primary fits. Its zero increment and apparently perfect ranking stability are failure diagnostics, not successful targeting.

### Reliability after retraining

Visits, **5% exact-k candidate lists, split 42**. Overlap is the shared fraction of two lists; rank correlation is Spearman's rho across customer scores. Null values average matched refits after treatment labels are shuffled.

| Dataset | Model | Overlap | Null overlap | Rank rho | Null rank rho |
| --- | --- | ---: | ---: | ---: | ---: |
| Hillstrom | Logistic T-learner | 53.41% | 33.98% | 0.65 | 0.41 |
| Hillstrom | Logistic response | 85.92% | 87.61% | 0.98 | 0.99 |
| Criteo | Logistic T-learner | 74.93% | 49.25% | 0.77 | 0.35 |
| Criteo | Logistic response | 97.04% | 96.58% | 0.99 | 0.99 |

**A stable list does not by itself demonstrate treatment benefit:** response models remain highly stable under the null. Nineteen permutations give coarse descriptive references, and refit pairs are dependent. Candidate-list overlap differs from overlap of the final positive-benefit contact lists. Full outputs include both, per-treatment ranks, and separate Hillstrom email agreement.

The ensemble improves stability over some components but remains less stable than the logistic T-learner in the reported reference comparisons. Outcome ablations show that stability depends on the outcome; spending adds magnitude variability as well as sparsity. Response-score diagnostics support retaining predictive baselines, without proving universal superiority over causal targeting.

### Power, inference, and failure analysis

Minimum-detectable-uplift tables cover every available outcome and budget. These are conditional planning calculations for 80% power, not effects achieved by a model. An **additional 84 known-truth scenarios** supplement the historical 109. Visit bootstrap coverage in tested binary scenarios with control rates of at least 4% ranged from **93.55% to 96.30%**. Sparse conversion also receives a conservative two-sided empirical-Bernstein sensitivity interval; sparse-spend bootstrap ranges do not support a blanket 95% coverage claim.

Group diagnostics retain negative observed uplift and locate disagreement about contact or email choice. These exploratory, overlapping slices do not independently establish harm. **GenAI is excluded from the revised analysis and impact claims**; historical prototypes remain in the repository.

## Setup and explore

Use **Python 3.12** and a separate environment. [requirements-revision.txt](requirements-revision.txt) pins the versions, including NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, EconML 0.16.0, and scikit-uplift 0.5.1.

From a macOS/Linux terminal:

```bash
git clone https://github.com/srajan2627/budget-aware-customer-targeting.git
cd budget-aware-customer-targeting
python3.12 -m venv .venv-revision
source .venv-revision/bin/activate
python -m pip install -r requirements-revision.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
```

Already cloned? Use your existing checkout and pull `main` after saving or committing local changes. On Windows PowerShell, create the environment with `py -3.12 -m venv .venv-revision`, activate `.venv-revision\Scripts\Activate.ps1`, and set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`.

**VS Code:** open the folder, install the Python and Jupyter extensions, and select `.venv-revision` as the interpreter and notebook kernel. Open [Final_Revision_Walkthrough.ipynb](notebooks/Final_Revision_Walkthrough.ipynb) and choose **Run All**. It explains saved results without retraining or downloading raw data. The delivered notebook has 13 successfully executed code cells.

## Reproduce the published experiment

The experiment snapshot is commit [`05e635c`](https://github.com/srajan2627/budget-aware-customer-targeting/commit/05e635c9697f0d6f1e5895d4592a52e8666a1c24). Its verifier checks every November 17 file—including the old README—byte-for-byte. Reproduce in the separate checkout below to preserve those checks while leaving your current project and updated README in place. Keep the environment above activated and run from the checkout root.

<details>
<summary>Data preparation, experiments, verification, and notebook commands</summary>

```bash
git worktree add --detach ../budget-aware-customer-targeting-reproduce 05e635c9697f0d6f1e5895d4592a52e8666a1c24
cd ../budget-aware-customer-targeting-reproduce

python code/revision/data.py --dataset hillstrom
python code/revision/data.py --prepare-criteo --dataset criteo

python code/revision/run.py --dataset hillstrom --stage evaluation
python code/revision/run.py --dataset criteo --stage evaluation
python code/revision/run.py --dataset hillstrom --stage stability --jobs 2
python code/revision/run.py --dataset criteo --stage stability --jobs 2

python code/revision/power.py --dataset hillstrom
python code/revision/power.py --dataset criteo
python code/revision/power.py --simulate
python code/revision/analyze.py --diagnostics
python code/revision/interval_review.py
python code/revision/report.py
python code/revision/verify.py
python code/revision/build_notebook.py --execute
python -c "import sys; sys.path.insert(0, 'code/revision'); from common import manifest; manifest()"
```

Initial downloads require internet; corrected Criteo is approximately **297 MiB compressed**. Raw data stay local; sampling indices and split assignments are committed. **Completed experiment cells resume from saved outputs.** To refit everything, first run `mv results/revision results/revision-published` once inside the reproduction checkout, before the data commands. Keep that backup for comparison. Stability is compute-intensive; `--jobs 2` limits concurrent refits, and `--jobs 1` further reduces memory use without changing seeds. Do not reuse caches after changing model code or the frozen configuration.

Verification reconstructs metrics and refits the Hillstrom visit reference case. For notebook execution, use `--in-process` instead of `--execute` where Jupyter kernel sockets are restricted. The last command refreshes hashes after notebook generation.

</details>

## Evidence and repository guide

Published validation records **40 passing tests** (26 historical + 14 new), **25 evaluation cells**, **13 stability cells**, and reconstruction of **3,745 metric rows and 1,275 paired comparisons**. See [verification](results/revision/verification.json), [test summary](results/revision/test_summary.json), and [reference reproduction](results/revision/deterministic_reproduction.json). These records describe the published experiment snapshot.

| Location | Contents |
| --- | --- |
| [code/revision/](code/revision/) | Revised data preparation, learners, evaluation, stability, simulations, and reporting |
| [configs/revision.json](configs/revision.json) / [datasets/revision/](datasets/revision/) | Fixed settings and seeds; source provenance and sample-row indices |
| [results/revision/](results/revision/) | Predictions, bootstrap draws, split assignments, null summaries, figures, and hashes |
| [Reviewed metrics](results/revision/all_metrics_reviewed.csv) / [paired effects](results/revision/all_paired_comparisons_reviewed.csv) | Policy values, AUUC, Qini, uplift at 5/10/20%, intervals, and model comparisons |
| [Stability](results/revision/all_stability_vs_null.csv) / [ensemble](results/revision/all_ensemble_ablations.csv) / [outcome ablation](results/revision/outcome_stability_ablation.csv) | Observed-versus-null reliability and ablations |
| [Hillstrom power](results/revision/hillstrom/minimum_detectable_uplift.csv) / [Criteo power](results/revision/criteo/minimum_detectable_uplift.csv) / [coverage](results/revision/simulation/coverage_reviewed.csv) | Detectable effects and interval validation |
| [docs/research/](docs/research/) / [notebooks/](notebooks/) / [tests/](tests/) | Methods, literature, feedback mapping, explanations, and automated checks |

Use **`*_reviewed.csv`** for final binary sensitivity intervals. Older evaluation/report folders remain historical evidence. The [revision guide](README_REVISION.md) supplies additional file-level details for the frozen experiment.

## Interpretation, limitations, and ethics

This is an exploratory reanalysis after prior EDA, not an untouched confirmatory trial. Hillstrom is a 2008 campaign with few covariates; Criteo is anonymized, privacy-subsampled, and evaluated with an approximate allocation ratio. Sparse outcomes, multiple comparisons, overlapping splits, and limited permutations constrain conclusions. Stable selection and offline uplift do not establish deployment profit or individual causal truth. Behavioral targeting can manipulate customers or exclude groups; these features do not establish protected-group fairness, and merchandise-history indicators are not gender labels.

The contribution combines randomized benchmarks, shared-budget multiple treatments, separate audience/treatment-choice stability, and distinct sources of uncertainty. It does not introduce a new uplift estimator. [Related work](docs/research/revision_protocol.md#related-work-and-contribution) covers Fernández-Loría and Provost, Pacella et al., Yang et al., Zhu et al., and Verbeken et al.
