"""Run additive, resumable revision experiments without touching old outputs.

Usage: python code/revision/run.py --dataset hillstrom --stage evaluation
       python code/revision/run.py --dataset hillstrom --stage stability --jobs 7
"""
import argparse
import gzip
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from common import ROOT, OUTPUT, config, freeze, save_csv, save_json, derived_seed, manifest, sha256
from data import load, split, capped_training
from models import fit_all
from metrics import score_columns, bootstrap, summarize, paired_comparisons, increment_coefficient
from stability import stability_rows, summarize_pairs, compare_null, ensemble_ablation


def observed_files_complete(dest, expected_rows):
    """Do not resume from an observed summary whose large export was interrupted."""
    required=['stability_pairs.csv.gz','selection_frequencies.csv.gz']
    if not all((dest/name).exists() for name in required):
        return False
    try:
        for name in required:
            with gzip.open(dest/name,'rb') as stream:
                rows=0
                while block:=stream.read(1024*1024):
                    rows+=block.count(b'\n')
            if name=='selection_frequencies.csv.gz' and rows!=expected_rows+1:
                return False
    except (OSError,EOFError):
        return False
    return True


def fit_refit(train, evaluation, dataset, outcome, seed):
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.choice(np.flatnonzero(train.action.to_numpy() == a),
                                        size=np.count_nonzero(train.action.to_numpy() == a), replace=True)
                              for a in sorted(train.action.unique())])
    with threadpool_limits(limits=1):
        return fit_all(train.iloc[indices], evaluation, dataset, outcome, seed)


def evaluate_one(frame, dataset, outcome, split_seed):
    cfg = config()
    dest = OUTPUT / dataset / outcome / f'split_{split_seed}'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'evaluation_complete.json').exists():
        print('Resume: evaluation exists', dest, flush=True)
        return
    dev, ev = split(frame, split_seed)
    fit = capped_training(frame, dev, split_seed)
    training, evaluation = frame.iloc[fit], frame.iloc[ev]
    seed = derived_seed(cfg['seed'], dataset, outcome, split_seed, 'fit')
    start = time.time()
    with threadpool_limits(limits=1):
        predictions = fit_all(training, evaluation, dataset, outcome, seed)
    e = np.array(cfg['propensities'][dataset])
    observed = evaluation.action.to_numpy(int)
    y = evaluation[outcome].to_numpy(float)
    scores, meta, policies = score_columns(predictions, observed, y, e, cfg['budgets'], cfg['tie_seed'])
    with threadpool_limits(limits=1):
        boot = bootstrap(scores, cfg['bootstrap_repeats'], derived_seed(seed, 'bootstrap'))
    save_csv(dest / 'metrics.csv', summarize(scores, meta, boot, e, outcome != 'spend'))
    save_csv(dest / 'paired_comparisons.csv', paired_comparisons(scores, meta, boot, e, outcome != 'spend'))
    np.savez_compressed(dest / 'predictions.npz', source_row=evaluation.source_row.to_numpy(),
                        action=observed, outcome=y, **predictions)
    np.savez_compressed(dest / 'evaluation_bootstrap.npz', means=boot)
    save_json(dest / 'metric_columns.json', meta)
    # Distinct random-list draws quantify allocation variation, not refitting uncertainty.
    rng = np.random.default_rng(derived_seed(seed, 'random_allocation'))
    random_rows = []
    for draw in range(100):
        order = rng.permutation(len(evaluation))
        for budget in cfg['budgets']:
            for a in range(1, len(e)):
                pi = np.zeros(len(evaluation), int)
                pi[order[:int(len(evaluation) * budget)]] = a
                value = (increment_coefficient(observed, pi, e) * y).mean()
                random_rows.append(dict(draw=draw, budget=budget, action=a, policy_increment=value))
    save_csv(dest / 'random_allocation.csv', random_rows)
    save_json(dest / 'evaluation_complete.json', dict(seed=seed, dataset=dataset, outcome=outcome,
              split_seed=split_seed, training_rows=len(training), development_rows=len(dev),
              evaluation_rows=len(evaluation), evaluation_events=int(np.count_nonzero(y)),
              protocol_sha256=sha256(ROOT / 'configs/revision.json'),
              code_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
              elapsed_seconds=round(time.time() - start, 3)))
    print('Evaluated', dataset, outcome, split_seed, round(time.time() - start, 1), 'seconds', flush=True)


def run_stability(frame, dataset, outcome, split_seed, jobs):
    cfg = config()
    dest = OUTPUT / dataset / outcome / f'split_{split_seed}'
    dest.mkdir(parents=True, exist_ok=True)
    dev, ev = split(frame, split_seed)
    fit = capped_training(frame, dev, split_seed)
    training, evaluation = frame.iloc[fit].copy(), frame.iloc[ev]
    observed_summary, null_summaries = None, []
    ablations = []
    for permutation in range(-1, cfg['treatment_permutations']):
        label = 'observed' if permutation < 0 else f'permutation_{permutation:02d}'
        summary_path = dest / f'stability_{label}.csv'
        ablation_path = dest / f'ensemble_{label}.csv'
        observed_ok=permutation>=0 or observed_files_complete(dest,len(evaluation)*9*len(cfg['budgets']))
        if not summary_path.exists() or not ablation_path.exists() or not observed_ok:
            start = time.time()
            sample = training.copy()
            if permutation >= 0:
                perm_seed = derived_seed(cfg['seed'], dataset, split_seed, 'permutation', permutation)
                sample['action'] = np.random.default_rng(perm_seed).permutation(sample.action.to_numpy())
            # Shared seeds across outcomes and observed/null designs isolate data effects.
            seeds = [derived_seed(cfg['seed'], dataset, split_seed, 'refit', r)
                     for r in range(cfg['training_refits'])]
            predictions = Parallel(n_jobs=jobs, backend='loky')(
                delayed(fit_refit)(sample, evaluation, dataset, outcome, seed) for seed in seeds)
            pairs = stability_rows(predictions, cfg['budgets'], len(cfg['propensities'][dataset]), cfg['tie_seed'])
            summary = summarize_pairs(pairs)
            summary['permutation'] = permutation
            summary.to_csv(summary_path, index=False, float_format='%.12g')
            ablation = ensemble_ablation(pairs)
            ablation['permutation'] = permutation
            ablation.to_csv(ablation_path, index=False, float_format='%.12g')
            if permutation < 0:
                pairs.to_csv(dest / 'stability_pairs.csv.gz', index=False, float_format='%.12g',
                             compression={'method': 'gzip', 'mtime': 0})
                # Per-customer frequencies support group failure analysis without storing all model objects.
                from metrics import policy
                selection_rows = []
                for model in predictions[0]:
                    for budget in cfg['budgets']:
                        pis = np.array([policy(p[model], budget, positive=not model.startswith('response'),
                                              tie_seed=cfg['tie_seed']) for p in predictions])
                        for i, row_id in enumerate(evaluation.source_row):
                            counts = np.bincount(pis[:, i], minlength=len(cfg['propensities'][dataset]))
                            selection_rows.append(dict(source_row=row_id, model=model, budget=budget,
                                 selection_frequency=1 - counts[0] / len(pis),
                                 action_1_frequency=counts[1] / len(pis),
                                 action_2_frequency=counts[2] / len(pis) if len(counts) > 2 else np.nan))
                temporary=dest/'selection_frequencies.csv.gz.part'
                pd.DataFrame(selection_rows).to_csv(temporary, index=False,
                     float_format='%.8g', compression={'method': 'gzip', 'mtime': 0})
                temporary.replace(dest/'selection_frequencies.csv.gz')
            del predictions
            print('Stability', dataset, outcome, split_seed, label, round(time.time() - start, 1), 'seconds', flush=True)
        summary = pd.read_csv(summary_path)
        ablations.append(pd.read_csv(ablation_path))
        if permutation < 0:
            observed_summary = summary
        else:
            null_summaries.append(summary)
    nulls = pd.concat(null_summaries, ignore_index=True)
    compare_null(observed_summary, nulls).to_csv(dest / 'stability_vs_null.csv', index=False, float_format='%.12g')
    abl = pd.concat(ablations, ignore_index=True)
    keys = ['reference', 'scope', 'budget', 'metric']
    out = []
    for _, row in abl[abl.permutation.eq(-1)].iterrows():
        use = abl.permutation.ge(0)
        for k in keys:
            use &= abl[k].eq(row[k])
        vals = abl.loc[use, 'mean_difference'].dropna().to_numpy()
        out.append(dict(**{k: row[k] for k in keys}, observed_difference=row.mean_difference,
                        null_mean=np.mean(vals) if len(vals) else np.nan,
                        null_low=np.quantile(vals, .025) if len(vals) else np.nan,
                        null_high=np.quantile(vals, .975) if len(vals) else np.nan))
    save_csv(dest / 'ensemble_ablation.csv', out)
    save_json(dest / 'stability_complete.json', dict(refits=cfg['training_refits'],
              permutations=cfg['treatment_permutations'], protocol_sha256=sha256(ROOT / 'configs/revision.json'),
              code_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['hillstrom', 'criteo'], required=True)
    parser.add_argument('--stage', choices=['evaluation', 'stability'], required=True)
    parser.add_argument('--outcome', choices=['visit', 'conversion', 'spend'])
    parser.add_argument('--split', type=int)
    parser.add_argument('--jobs', type=int, default=7)
    args = parser.parse_args()
    cfg = freeze()
    frame = load(args.dataset)
    outcomes = [args.outcome] if args.outcome else cfg[args.dataset + '_outcomes']
    for outcome in outcomes:
        splits = [args.split] if args.split is not None else cfg['split_seeds']
        if args.stage == 'stability' and outcome != cfg['primary_outcome'] and args.split is None:
            splits = splits[:1]
        for split_seed in splits:
            if args.stage == 'evaluation':
                evaluate_one(frame, args.dataset, outcome, split_seed)
            else:
                run_stability(frame, args.dataset, outcome, split_seed, args.jobs)
    manifest()


if __name__ == '__main__':
    main()
