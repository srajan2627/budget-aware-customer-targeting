"""Stability across refits, with a matched treatment-permutation reference."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from metrics import policy, rank_and_action


def stability_rows(predictions, budgets, n_actions, tie_seed=42):
    """predictions is a list of independent refit dictionaries on aligned customers."""
    rows = []
    for model in predictions[0]:
        arrays = [p[model] for p in predictions]
        rankings = [rank_and_action(s, tie_seed)[2] for s in arrays]
        for scope, scores in [('combined', rankings)] + [
                (f'action_{a}', [s[:, a - 1] for s in arrays]) for a in range(1, n_actions)]:
            ranks = [rankdata(s, method='average') for s in scores]
            for i, j in combinations(range(len(arrays)), 2):
                constant = np.std(ranks[i]) == 0 or np.std(ranks[j]) == 0
                rho = np.nan if constant else float(np.corrcoef(ranks[i], ranks[j])[0, 1])
                rows.append(dict(model=model, scope=scope, budget=0., metric='spearman',
                                 left=i, right=j, value=rho))
        for budget in budgets:
            exact = [policy(s, budget, positive=False, tie_seed=tie_seed) for s in arrays]
            capped = [policy(s, budget, positive=not model.startswith('response'), tie_seed=tie_seed) for s in arrays]
            for i, j in combinations(range(len(arrays)), 2):
                a, b = exact[i], exact[j]
                shared = (a > 0) & (b > 0)
                union = (a > 0) | (b > 0)
                ca, cb = capped[i] > 0, capped[j] > 0
                denom = min(ca.sum(), cb.sum())
                values = dict(top_k_overlap=shared.sum() / np.count_nonzero(a),
                              top_k_jaccard=shared.sum() / union.sum(),
                              positive_cap_overlap=(ca & cb).sum() / denom if denom else np.nan,
                              email_agreement=(a[shared] == b[shared]).mean() if shared.any() and n_actions > 2 else np.nan)
                for metric, value in values.items():
                    # Binary Criteo has no choice between active treatments.
                    if metric == 'email_agreement' and n_actions == 2:
                        continue
                    rows.append(dict(model=model, scope='combined', budget=budget, metric=metric,
                                     left=i, right=j, value=value))
    return pd.DataFrame(rows)


def summarize_pairs(frame):
    keys = ['model', 'scope', 'budget', 'metric']
    return frame.groupby(keys, dropna=False).value.agg(
        mean='mean', pair_sd='std', valid_pairs='count', total_pairs='size').reset_index()


def compare_null(observed, nulls):
    keys = ['model', 'scope', 'budget', 'metric']
    rows = []
    for _, row in observed.iterrows():
        use = np.ones(len(nulls), dtype=bool)
        for key in keys:
            use &= nulls[key].eq(row[key]).to_numpy()
        values = nulls.loc[use, 'mean'].dropna().to_numpy()
        result = row.to_dict()
        result.update(null_replicates=len(values), null_mean=np.mean(values) if len(values) else np.nan,
                      null_low=np.quantile(values, .025) if len(values) else np.nan,
                      null_high=np.quantile(values, .975) if len(values) else np.nan,
                      observed_minus_null=row['mean'] - np.mean(values) if len(values) else np.nan,
                      permutation_upper_tail=(1 + np.sum(values >= row['mean'])) / (1 + len(values))
                      if len(values) and np.isfinite(row['mean']) else np.nan)
        rows.append(result)
    return pd.DataFrame(rows)


def ensemble_ablation(pairs):
    keys = ['scope', 'budget', 'metric', 'left', 'right']
    ensemble = pairs[pairs.model.eq('ensemble')]
    rows = []
    for reference in ['t_logistic', 't_tree', 'dr_learner']:
        merged = ensemble.merge(pairs[pairs.model.eq(reference)], on=keys, suffixes=('_ensemble', '_single'))
        merged['value'] = merged.value_ensemble - merged.value_single
        for key, sub in merged.groupby(['scope', 'budget', 'metric']):
            rows.append(dict(reference=reference, scope=key[0], budget=key[1], metric=key[2],
                             mean_difference=sub.value.mean(), valid_pairs=sub.value.count()))
    return pd.DataFrame(rows)
