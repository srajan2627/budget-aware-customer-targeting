# Professor-feedback revision — December 2026

This branch adds the revised study without changing any file from the November
17 baseline. The historical README and results remain historical records.

Start with [the revised results and interpretation](docs/research/revision_results.md),
then [the full revised protocol](docs/research/revision_protocol.md). The
[feedback response](docs/research/feedback_response.md) maps all nine requests
to their evidence and limitations. The
[walkthrough notebook](notebooks/Final_Revision_Walkthrough.ipynb) explains the
analyses in plain language using saved outputs. Check
[`results/revision/verification.json`](results/revision/verification.json) for
the actual completion and numerical-verification status; code presence alone
does not prove that an experiment finished.

## What this revision adds

- Visits primary, conversion and spend secondary; conditional minimum detectable
  uplift tables for each outcome and budget.
- Matched treatment-label permutation references, score rank correlations,
  separate contact-list and active-treatment agreement.
- Corrected Criteo v2.1 replication using a fixed random 250,000-customer sample.
- S-learner, class transformation, DR-learner, honest causal forest, and an
  equal-weight three-model ensemble; single-versus-ensemble and outcome ablations.
- Five shared development/evaluation splits, per-action and combined-policy
  AUUC/Qini/uplift-at-k, paired effects, bootstrap intervals, and Holm diagnostics.
- An additional 84-scenario interval study, failure-group diagnostics, literature
  positioning, validity threats, and ethics. GenAI is excluded from the revision.

Important limits: Criteo training is capped at 51,200 rows, its published
allocation ratio is approximate, and nineteen permutations give a coarse null
reference. Secondary spend intervals remain vulnerable to sparse heavy tails.
No output authorizes claims about campaign profit or individual causal truth.

## Reproduce in a clean environment

The revision was run in a new Python 3.12 environment. Do not install these
dependencies over your historical project environment.

```bash
python3.12 -m venv .venv-revision
source .venv-revision/bin/activate
python -m pip install -r requirements-revision.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python -m unittest discover -s tests -v
python code/revision/data.py --dataset hillstrom
python code/revision/data.py --prepare-criteo --dataset criteo

python code/revision/run.py --dataset hillstrom --stage evaluation
python code/revision/run.py --dataset criteo --stage evaluation
python code/revision/run.py --dataset hillstrom --stage stability --jobs 7
python code/revision/run.py --dataset criteo --stage stability --jobs 7

python code/revision/power.py --dataset hillstrom
python code/revision/power.py --dataset criteo
python code/revision/power.py --simulate
python code/revision/analyze.py --diagnostics
python code/revision/interval_review.py
python code/revision/report.py
python code/revision/verify.py
python code/revision/build_notebook.py --execute
```

Verification also refits the Hillstrom visit reference case and reproduces its
bootstrap draws; it checks numerical tolerance for cross-platform differences
and records whether the match was exact in the current environment.

The delivered notebook's thirteen Python cells were executed sequentially with
IPython in process because this runtime prohibits kernel socket binding. The
execution method is recorded in the notebook and `notebook_execution.json`.
On your laptop, run it normally in VS Code/Jupyter, use the `--execute` command
above, or reproduce the in-process check with
`python code/revision/build_notebook.py --in-process`.

Use the `*_reviewed.csv` tables for final binary sensitivity intervals. The
inference review allocates alpha/2 to each tail of the empirical-Bernstein
inequality. Initial frozen-run exports remain available; model fits, point
estimates, bootstrap intervals, and stability measures are unchanged.

For Windows PowerShell, activate with `.venv-revision\Scripts\Activate.ps1` and
set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`. Use an
installed Python 3.12 interpreter, such as `py -3.12`, to create the environment.

The corrected Criteo compressed download is approximately 297 MiB. The loader
tries the publisher's direct link and official Hugging Face mirror, checks the
release row count, and records the file hash. Raw datasets stay local; the sample
indices and split assignments are saved. Initial downloads require internet.

Stability is the expensive step: each reported study cell has twenty observed
refits and nineteen sets of twenty permutation refits, with all model families.
Reduce `--jobs` for a laptop with limited memory; this does not change seeds or
the experiment. Completed study cells and permutation summaries resume from disk.
To rebuild results rather than resume, preserve the existing `results/revision`
directory under another name first. Do not change the frozen configuration or
model code and silently reuse cached outputs. Use a separately documented run.

## Evidence map

| Requirement | Saved evidence |
| --- | --- |
| All split comparisons | `results/revision/all_metrics_reviewed.csv`, `all_paired_comparisons_reviewed.csv`, `split_sensitivity.csv` |
| Matched stability nulls | `all_stability_vs_null.csv`; per-cell observed pair records and all 19 permutation summaries |
| Outcome / ensemble ablations | `outcome_stability_ablation.csv`, `all_ensemble_ablations.csv` |
| Power | Each dataset's `minimum_detectable_uplift.csv` |
| Interval coverage | `simulation/scenarios.csv`, `simulation/coverage_reviewed.csv`, per-scenario files; `interval_review.json` |
| Failure / mechanism diagnostics | Split 42 `group_disagreement.csv`, `group_recommended_uplift.csv`, `response_deciles.csv`, `model_diagnostics.csv` |
| Predictions and uncertainty | Per-cell `predictions.npz`, `evaluation_bootstrap.npz`, `metric_columns.json` |
| Seeds / assignments / hashes | `frozen_protocol.json`, dataset split-assignment exports, `manifest.json`, `verification.json` |

The `.npz` files are NumPy archives, not executable serialized models. Point
estimates and bootstrap endpoints can be reconstructed from them. Raw source
data, fitted model objects, and every null prediction matrix are not duplicated
in Git; their deterministic inputs/configuration and the pair-level or null
summary outputs behind reported numbers are retained.

## Import a delivered revision bundle safely

If GitHub publishing is unavailable, import the supplied bundle into a **separate
worktree**. This keeps your existing checkout, uncommitted files, and `main`
unchanged. Replace the download path as needed:

```bash
cd ~/Projects/budget-aware-customer-targeting
git fetch origin
git bundle verify ~/Downloads/CIS631_Professor_Feedback_Revision.bundle
git fetch ~/Downloads/CIS631_Professor_Feedback_Revision.bundle revision/professor-feedback
git worktree add -b revision/professor-feedback ../budget-aware-customer-targeting-revision FETCH_HEAD
cd ../budget-aware-customer-targeting-revision
code .
```

After reviewing the results, publish the new branch:

```bash
git push -u origin revision/professor-feedback
```

No reset, force push, deletion of old reports, or merge into `main` is required.
