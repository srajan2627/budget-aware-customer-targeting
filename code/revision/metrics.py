"""Explicit policy/curve estimands and paired fixed-score evaluation uncertainty."""
import numpy as np
from scipy.stats import norm


def rank_and_action(scores, tie_seed=42):
    s = np.asarray(scores, float)
    if s.ndim != 2 or s.shape[1] < 1 or not np.isfinite(s).all():
        raise ValueError('Require a finite customer-by-active-action score matrix.')
    rng = np.random.default_rng(tie_seed)
    # Fixed customer-specific action tie ordering, independent of outcomes.
    tie = rng.random(s.shape)
    choices = np.argmax(np.where(s == s.max(axis=1, keepdims=True), tie, -1), axis=1)
    best = s[np.arange(len(s)), choices]
    order = np.lexsort((rng.random(len(s)), -best))
    return order, choices + 1, best


def policy(scores, budget, *, positive=True, tie_seed=42):
    if not 0 <= budget <= 1:
        raise ValueError('Budget must be between zero and one.')
    order, choice, best = rank_and_action(scores, tie_seed)
    if positive:
        order = order[best[order] > 0]
    selected = order[:int(np.floor(len(scores) * budget))]
    actions = np.zeros(len(scores), dtype=int)
    actions[selected] = choice[selected]
    return actions


def increment_coefficient(observed, recommended, e):
    observed = np.asarray(observed, int)
    recommended = np.asarray(recommended, int)
    e = np.asarray(e, float)
    if (e <= 0).any() or not np.isclose(e.sum(), 1):
        raise ValueError('Invalid assignment probabilities.')
    return (recommended > 0) * ((observed == recommended) / e[observed] - (observed == 0) / e[0])


def curve_weights(order):
    n = len(order)
    weight = np.empty(n)
    weight[order] = (n - np.arange(n) - .5) / n
    return weight


def score_columns(predictions, observed, y, e, budgets, tie_seed=42):
    n = len(y)
    coefficients, metadata, policies = [], [], {}
    def add(coef, model, scope, metric, budget=None, contacts=None):
        coefficients.append(coef)
        metadata.append(dict(model=model, scope=scope, metric=metric, budget=budget, contacts=contacts))
    for model, scores in predictions.items():
        policies[model] = {}
        for budget in budgets:
            deployed = policy(scores, budget, positive=not model.startswith('response'), tie_seed=tie_seed)
            policies[model][budget] = deployed
            add(increment_coefficient(observed, deployed, e), model, 'combined', 'policy_increment', budget,
                int(np.count_nonzero(deployed)))
        for scope in ['combined'] + [f'action_{a}' for a in range(1, len(e))]:
            if scope == 'combined':
                order, best, _ = rank_and_action(scores, tie_seed)
            else:
                a = int(scope.split('_')[1])
                order, _, _ = rank_and_action(scores[:, [a - 1]], tie_seed)
                best = np.full(n, a)
            base = increment_coefficient(observed, best, e)
            weights = curve_weights(order)
            add(base * weights, model, scope, 'AUUC')
            add(base * (weights - .5), model, scope, 'Qini')
            for budget in budgets:
                k = int(n * budget)
                selected = np.zeros(n)
                selected[order[:k]] = n / k
                add(base * selected, model, scope, 'uplift_at_k', budget, k)
    # Exact expectation over uniform random contact lists (allocation noise is separate).
    for a in range(1, len(e)):
        base = increment_coefficient(observed, np.full(n, a), e)
        for budget in budgets:
            add(base * (int(n * budget) / n), f'random_action_{a}', 'combined',
                'policy_increment', budget, int(n * budget))
    add(np.zeros(n), 'no_contact', 'combined', 'policy_increment', 0., 0)
    coef = np.column_stack(coefficients)
    return coef * np.asarray(y)[:, None], metadata, policies


def bootstrap(scores, repeats, seed):
    """Exact ordinary row bootstrap, aggregating all-zero rows to reduce cost."""
    s = np.asarray(scores, float)
    if s.ndim == 1:
        s = s[:, None]
    n = len(s)
    use = np.any(s != 0, axis=1)
    nonzero = s[use]
    if not len(nonzero):
        return np.zeros((repeats, s.shape[1]))
    prob = np.r_[np.full(len(nonzero), 1 / n), 1 - len(nonzero) / n]
    result = np.empty((repeats, s.shape[1]))
    rng = np.random.default_rng(seed)
    for start in range(0, repeats, 64):
        count = rng.multinomial(n, prob, size=min(64, repeats - start))
        result[start:start + len(count)] = count[:, :-1] @ nonzero / n
    return result


def bernstein_interval(scores, width, alpha=.05):
    """Empirical Bernstein sensitivity bound for independent bounded scores.

    Ranking rules are frozen. Evaluation-rank-dependent thresholds mean this is
    a sensitivity analysis, not a universal finite-sample guarantee for top-k.
    """
    s = np.asarray(scores)
    n = len(s)
    radius = np.sqrt(2 * np.var(s, axis=0, ddof=1) * np.log(2 / alpha) / n)
    radius += 7 * np.asarray(width) * np.log(2 / alpha) / (3 * (n - 1))
    return s.mean(axis=0) - radius, s.mean(axis=0) + radius


def metric_bound(meta, e):
    span = 1 / e[0] + max(1 / np.asarray(e[1:]))
    if meta['metric'] == 'uplift_at_k':
        return span / meta['budget']
    if meta['metric'] == 'Qini':
        return span  # conservative for signed weights and variable actions
    if meta['model'] == 'no_contact':
        return 0.
    if meta['model'].startswith('random_action_'):
        return span * meta['budget']
    return span


def summarize(scores, metadata, samples, e, binary):
    lows, highs = np.quantile(samples, [.025, .975], axis=0)
    rows = []
    for j, meta in enumerate(metadata):
        s = scores[:, j]
        low, high = lows[j], highs[j]
        protected_low, protected_high = np.nan, np.nan
        if binary:
            bl, bh = bernstein_interval(s, metric_bound(meta, e))
            protected_low, protected_high = min(low, bl), max(high, bh)
        rows.append(dict(**meta, estimate=float(s.mean()), bootstrap_low=low, bootstrap_high=high,
                         sensitivity_low=protected_low, sensitivity_high=protected_high,
                         contributing_events=int(np.count_nonzero(s)), sparse=np.count_nonzero(s) < 10,
                         zero_width_bootstrap=bool(low == high), n_evaluation=len(s)))
    return rows


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    sorted_adjusted = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    result = np.empty_like(p)
    result[order] = sorted_adjusted
    return result


def paired_comparisons(scores, metadata, samples, e, binary):
    rows = []
    lookup = {(m['model'], m['budget']): j for j, m in enumerate(metadata)
              if m['metric'] == 'policy_increment' and m['model'] != 'no_contact'}
    budgets = sorted({key[1] for key in lookup})
    models = sorted({key[0] for key in lookup if not key[0].startswith('random')})
    for budget in budgets:
        for model in models:
            for reference in ['random_action_1', 'response_logistic']:
                if model == reference:
                    continue
                i, j = lookup[(model, budget)], lookup[(reference, budget)]
                d = scores[:, i] - scores[:, j]
                boot = samples[:, i] - samples[:, j]
                low, high = np.quantile(boot, [.025, .975])
                mean = d.mean()
                se = d.std(ddof=1) / np.sqrt(len(d))
                p = 2 * norm.sf(abs(mean / se)) if se > 0 else (1. if mean == 0 else np.nan)
                bl, bh = (np.nan, np.nan)
                if binary:
                    width = metric_bound(metadata[i], e) + metric_bound(metadata[j], e)
                    bl, bh = bernstein_interval(d, width)
                rows.append(dict(model=model, reference=reference, budget=budget, effect=mean,
                                 effect_per_10000=mean * 10000, bootstrap_low=low, bootstrap_high=high,
                                 sensitivity_low=min(low, bl) if binary else np.nan,
                                 sensitivity_high=max(high, bh) if binary else np.nan,
                                 wald_p=p, contributing_events=np.count_nonzero(d),
                                 standardized_score_effect=mean / d.std(ddof=1) if d.std(ddof=1) else 0))
    if rows:
        adjusted = holm([r['wald_p'] if np.isfinite(r['wald_p']) else 1 for r in rows])
        for row, p in zip(rows, adjusted):
            row['holm_p'] = p
            row['p_value_caveat'] = 'Asymptotic; unreliable with sparse events. Do not use alone for claims.'
    return rows
