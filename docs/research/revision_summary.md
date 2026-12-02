# Project revision: what changed and what it means

This revision keeps every originally tracked file intact. It adds a separate analysis under `code/revision` and `results/revision`, with `README_REVISION.md` as the new entry point. The revision adds new paths while preserving the historical files.

## What was added

- Visits as the main outcome, with purchases and spending retained.
- A corrected Criteo sample to check selection reliability on a second dataset.
- Additional causal models, an ensemble, five data splits, and matched comparisons.
- Treatment-label shuffling to distinguish meaningful stability from stability caused by ordinary customer patterns or fixed tie ordering.
- Power tables, an additional 84 interval-simulation scenarios, failure-group analysis, updated literature, threats to validity, and ethics. GenAI is outside the revised research claims.

## What the main results mean

At the 10% cap, the logistic T-learner averages 129.4 additional visits per 10,000 eligible Hillstrom customers, versus 121.9 for logistic response and 73.1 for random Men's Email. On Criteo, the corresponding values are 49.7, 49.5, and 7.7. These are average point estimates across overlapping splits. They do not establish a unique best model, and the earlier conversion-only response advantage should not be generalized to every outcome. The Criteo S-learner contacts nobody in all five primary fits, yielding zero policy increment rather than evidence of a successful policy. Criteo values are benchmark-scale IPW estimates under the approximate released-data allocation, not forecasts of the original advertisers' campaign effects.

**A consistent list is not automatically a good list.** Some models remain highly stable after treatment labels are shuffled. The relevant question is whether the real model is both useful on held-out data and more stable than its matched no-treatment-signal reference.

**An ensemble is not automatically the most stable model.** It can improve on a weaker component while remaining less stable than a stronger one. The saved comparisons measure this directly rather than assuming that averaging helps.

**Rare purchases and spending still require caution.** The simulations show why an interval of zero width can be misleading. Visits use approximate bootstrap intervals; conversion also has a conservative sensitivity interval. Sparse spending does not support a blanket 95% coverage claim.

## Scope and limits to explain

Criteo tests contact selection with one treatment, not choosing between two emails. Its 250,000-row sample supplies 50,000 evaluation rows per split; training is capped at 51,200. The nineteen permutations provide coarse reference ranges. The five splits overlap, so they are not five independent experiments. This is an exploratory reanalysis of data already examined during the project, not a new confirmatory trial.

## Where to look

- [Detailed results and figures](revision_results.md).
- [Each professor request and its evidence](feedback_response.md).
- [Exact methods, assumptions, and references](revision_protocol.md).
- [Plain-English notebook](../../notebooks/Final_Revision_Walkthrough.ipynb).
- [Reproduction and safe branch import](../../README_REVISION.md).

Before submission, review the executed notebook and integrate the results draft into the required final-paper format. Use README_REVISION.md to reproduce the published revision in a separate Python environment.
