"""Read saved revision outputs; produce failure diagnostics and evidence tables."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import OUTPUT, config, save_csv, derived_seed
from data import load, split, capped_training
from metrics import policy, increment_coefficient, bootstrap, bernstein_interval, rank_and_action


def group_masks(training, evaluation, dataset):
    groups = {'all': np.ones(len(evaluation), bool)}
    if dataset == 'hillstrom':
        for feature in ['zip_code','channel','newbie','mens','womens']:
            for value in sorted(training[feature].unique(), key=str):
                groups[f'{feature}={value}'] = evaluation[feature].eq(value).to_numpy()
        edges = np.r_[-np.inf, np.unique(np.quantile(training.history,[.25,.5,.75])), np.inf]
        bins = pd.cut(evaluation.history, edges, labels=False, include_lowest=True)
        for q in sorted(bins.dropna().unique()):
            groups[f'history_quartile={int(q)+1}'] = bins.eq(q).to_numpy()
    else:
        # Anonymized covariate groups are diagnostic, not named customer identities.
        for feature in ['f0','f1','f2']:
            edges=np.r_[-np.inf,np.unique(np.quantile(training[feature],[.25,.5,.75])),np.inf]
            bins=pd.cut(evaluation[feature],edges,labels=False,include_lowest=True)
            for q in sorted(bins.dropna().unique()):
                groups[f'{feature}_quartile={int(q)+1}']=bins.eq(q).to_numpy()
    return groups


def diagnostics(dataset, outcome):
    cfg=config()
    seed=cfg['split_seeds'][0]
    dest=OUTPUT/dataset/outcome/f'split_{seed}'
    z=np.load(dest/'predictions.npz')
    model_names=[k for k in z.files if k not in ['source_row','action','outcome']]
    pred={k:z[k] for k in model_names}
    frame=load(dataset)
    dev,ev=split(frame,seed)
    training=frame.iloc[capped_training(frame,dev,seed)]
    evaluation=frame.set_index('source_row').loc[z['source_row']].reset_index()
    groups=group_masks(training,evaluation,dataset)
    e=np.array(cfg['propensities'][dataset]); a=z['action']; y=z['outcome']
    disagreements=[]; subgroup=[];mechanism=[];ranking=[]
    model_diagnostics=[]
    for model,s in pred.items():
        best=s.max(axis=1)
        model_diagnostics.append(dict(dataset=dataset,outcome=outcome,model=model,
            fraction_all_action_scores_zero=np.mean(np.all(s==0,axis=1)),
            fraction_no_positive_score=np.mean(best<=0),unique_best_scores=len(np.unique(best)),
            best_score_sd=best.std(),
            caveat='Constant scores make rank correlation undefined; fixed tie-breaking can create perfect list overlap without treatment information.'))
    save_csv(dest/'model_diagnostics.csv',model_diagnostics)
    for budget in cfg['budgets']:
        pis={m:policy(s,budget,positive=not m.startswith('response'),tie_seed=cfg['tie_seed']) for m,s in pred.items()}
        decisions=np.stack(list(pis.values()))
        selected=decisions>0
        # Fraction of unordered model pairs with discordant decisions per person.
        nmodels=len(decisions)
        nselected=selected.sum(axis=0)
        audience_disagree=nselected*(nmodels-nselected)/(nmodels*(nmodels-1)/2)
        active_pairs=nselected*(nselected-1)/2
        same_pairs=sum((decisions==v).sum(axis=0)*((decisions==v).sum(axis=0)-1)/2 for v in range(1,len(e)))
        email_disagree=np.divide(active_pairs-same_pairs,active_pairs,out=np.full(len(y),np.nan),where=active_pairs>0)
        for group,mask in groups.items():
            if not mask.any():
                continue
            disagreements.append(dict(dataset=dataset,outcome=outcome,budget=budget,group=group,n=int(mask.sum()),
                 mean_pairwise_audience_disagreement=audience_disagree[mask].mean(),
                 any_model_selection_disagreement=np.mean((nselected[mask]>0)&(nselected[mask]<nmodels)),
                 mean_active_action_disagreement=np.nanmean(email_disagree[mask]) if len(e)>2 and np.isfinite(email_disagree[mask]).any() else np.nan))
            for model,pi in pis.items():
                # Separate active-action recommendations so a negative email-specific slice is visible.
                for action in range(1,len(e)):
                    use=mask&(pi==action)
                    if not use.any():
                        continue
                    scores=increment_coefficient(a[use],pi[use],e)*y[use]
                    samples=bootstrap(scores,cfg['bootstrap_repeats'],derived_seed(cfg['seed'],dataset,outcome,budget,group,model,action))
                    lo,hi=np.quantile(samples,[.025,.975])
                    bl,bh=bernstein_interval(scores,1/e[0]+1/e[action]) if outcome!='spend' and len(scores)>1 else (np.nan,np.nan)
                    subgroup.append(dict(dataset=dataset,outcome=outcome,budget=budget,group=group,model=model,
                         recommended_action=action,selected_n=len(scores),contributing_events=np.count_nonzero(scores),
                         observed_increment_per_selected=scores.mean(),bootstrap_low=lo,bootstrap_high=hi,
                         sensitivity_low=min(lo,bl) if np.isfinite(bl) else np.nan,
                         sensitivity_high=max(hi,bh) if np.isfinite(bh) else np.nan,
                         negative_observed=scores.mean()<0,sparse=np.count_nonzero(scores)<10))
    for response,uplift in [('response_logistic','t_logistic'),('response_tree','t_tree')]:
        order,choices,response_score=rank_and_action(pred[response],cfg['tie_seed'])
        _,_,uplift_score=rank_and_action(pred[uplift],cfg['tie_seed'])
        rho=spearmanr(response_score,uplift_score).statistic if np.std(response_score)>0 and np.std(uplift_score)>0 else np.nan
        ranking.append(dict(dataset=dataset,outcome=outcome,response=response,uplift=uplift,spearman=rho))
        for decile,indices in enumerate(np.array_split(order,10),start=1):
            s=increment_coefficient(a[indices],choices[indices],e)*y[indices]
            b=bootstrap(s,cfg['bootstrap_repeats'],derived_seed(cfg['seed'],dataset,outcome,response,decile))
            lo,hi=np.quantile(b,[.025,.975])
            mechanism.append(dict(dataset=dataset,outcome=outcome,model=response,decile=decile,n=len(indices),
                 mean_response_score=response_score[indices].mean(),mean_estimated_uplift=uplift_score[indices].mean(),
                 observed_uplift=s.mean(),bootstrap_low=lo,bootstrap_high=hi,contributing_events=np.count_nonzero(s)))
    save_csv(dest/'group_disagreement.csv',disagreements)
    save_csv(dest/'group_recommended_uplift.csv',subgroup)
    save_csv(dest/'response_deciles.csv',mechanism)
    save_csv(dest/'response_uplift_rank_agreement.csv',ranking)


def collect(require_complete=True):
    cfg=config(); missing=[]; metrics=[]; comparisons=[]; stability=[]; ablations=[]
    for dataset in ['hillstrom','criteo']:
        for outcome in cfg[dataset+'_outcomes']:
            for seed in cfg['split_seeds']:
                p=OUTPUT/dataset/outcome/f'split_{seed}'
                fields=dict(dataset=dataset,outcome=outcome,split_seed=seed)
                if (p/'evaluation_complete.json').exists():
                    metrics.append(pd.read_csv(p/'metrics.csv').assign(**fields))
                    comparisons.append(pd.read_csv(p/'paired_comparisons.csv').assign(**fields))
                else:
                    missing.append(str(p/'evaluation_complete.json'))
                if outcome==cfg['primary_outcome'] or seed==cfg['split_seeds'][0]:
                    if (p/'stability_complete.json').exists():
                        stability.append(pd.read_csv(p/'stability_vs_null.csv').assign(**fields))
                        ablations.append(pd.read_csv(p/'ensemble_ablation.csv').assign(**fields))
                    else:
                        missing.append(str(p/'stability_complete.json'))
    for name,frames in [('all_metrics',metrics),('all_paired_comparisons',comparisons),
                         ('all_stability_vs_null',stability),('all_ensemble_ablations',ablations)]:
        if frames:
            pd.concat(frames,ignore_index=True).to_csv(OUTPUT/(name+'.csv'),index=False,float_format='%.12g')
    if metrics:
        d=pd.concat(metrics,ignore_index=True)
        keys=['dataset','outcome','model','scope','metric','budget']
        summary=d.groupby(keys,dropna=False).estimate.agg(mean_across_splits='mean',split_sd='std',
                    minimum='min',maximum='max',splits='count').reset_index()
        summary.to_csv(OUTPUT/'split_sensitivity.csv',index=False,float_format='%.12g')
    if stability:
        d=pd.concat(stability,ignore_index=True)
        d[d.split_seed.eq(cfg['split_seeds'][0])].to_csv(OUTPUT/'outcome_stability_ablation.csv',index=False,float_format='%.12g')
    if missing and require_complete:
        raise RuntimeError('Unfinished protocol cells:\n'+'\n'.join(missing))
    return missing


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    if args.diagnostics:
        for dataset in ['hillstrom','criteo']:
            for outcome in config()[dataset+'_outcomes']:
                diagnostics(dataset,outcome)
                print('Diagnostics',dataset,outcome,flush=True)
    missing=collect(not args.allow_partial)
    print('Unfinished protocol cells:',len(missing),flush=True)
