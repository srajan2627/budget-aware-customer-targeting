"""Add explicitly two-sided binary sensitivity intervals without changing frozen fits.

Maurer--Pontil's one-sided radius uses log(2/delta). Allocating alpha/2 to
both tails gives log(4/alpha). Historical and initial revision tables are kept;
reviewed tables are the final sensitivity-interval entry point.
"""
import numpy as np
import pandas as pd
from common import OUTPUT, config, save_json, save_csv, derived_seed
from metrics import score_columns, bernstein_interval, metric_bound, increment_coefficient, policy
from analyze import group_masks
from data import load, split, capped_training
from power import wilson


def radius_interval(scores, width):
    return bernstein_interval(scores, width, alpha=config()['alpha']/2)


def main():
    cfg=config(); all_metrics=[];all_paired=[];groups=[]
    for dataset in ['hillstrom','criteo']:
        for outcome in cfg[dataset+'_outcomes']:
            for seed in cfg['split_seeds']:
                p=OUTPUT/dataset/outcome/f'split_{seed}'
                m=pd.read_csv(p/'metrics.csv');paired=pd.read_csv(p/'paired_comparisons.csv')
                m['sensitivity_method']='not_available_for_unbounded_spend'
                paired['sensitivity_method']='not_available_for_unbounded_spend'
                if outcome!='spend':
                    z=np.load(p/'predictions.npz')
                    predictions={k:z[k] for k in z.files if k not in ['source_row','action','outcome']}
                    e=np.array(cfg['propensities'][dataset])
                    scores,meta,_=score_columns(predictions,z['action'],z['outcome'],e,cfg['budgets'],cfg['tie_seed'])
                    bounds=radius_interval(scores,np.array([metric_bound(col,e) for col in meta]))
                    m['sensitivity_low'],m['sensitivity_high']=bounds
                    m['sensitivity_method']='two_sided_bernstein_log_4_over_alpha'
                    lookup={(col['model'],col['budget']):i for i,col in enumerate(meta) if col['metric']=='policy_increment'}
                    for i,row in paired.iterrows():
                        a,b=lookup[row.model,row.budget],lookup[row.reference,row.budget]
                        lo,hi=radius_interval(scores[:,a]-scores[:,b],metric_bound(meta[a],e)+metric_bound(meta[b],e))
                        paired.loc[i,['sensitivity_low','sensitivity_high']]=[lo,hi]
                    paired['sensitivity_method']='two_sided_bernstein_log_4_over_alpha'
                    assert np.all(m.sensitivity_low<=m.estimate+1e-12)
                    assert np.all(m.sensitivity_high>=m.estimate-1e-12)
                    if seed==cfg['split_seeds'][0]:
                        frame=load(dataset);dev,_=split(frame,seed)
                        training=frame.iloc[capped_training(frame,dev,seed)]
                        evaluation=frame.set_index('source_row').loc[z['source_row']].reset_index()
                        masks=group_masks(training,evaluation,dataset)
                        g=pd.read_csv(p/'group_recommended_uplift.csv')
                        pis={(model,b):policy(s,b,positive=not model.startswith('response'),tie_seed=cfg['tie_seed']) for model,s in predictions.items() for b in cfg['budgets']}
                        for i,row in g.iterrows():
                            pi=pis[row.model,row.budget];use=masks[row.group]&(pi==row.recommended_action)
                            s=increment_coefficient(z['action'][use],pi[use],e)*z['outcome'][use]
                            lo,hi=radius_interval(s,1/e[0]+1/e[int(row.recommended_action)]) if len(s)>1 else (np.nan,np.nan)
                            g.loc[i,['sensitivity_low','sensitivity_high']]=[lo,hi]
                        g['sensitivity_method']='two_sided_bernstein_log_4_over_alpha'
                        save_csv(p/'group_recommended_uplift_reviewed.csv',g)
                        groups.append(g)
                save_csv(p/'metrics_reviewed.csv',m)
                save_csv(p/'paired_comparisons_reviewed.csv',paired)
                fields=dict(dataset=dataset,outcome=outcome,split_seed=seed)
                all_metrics.append(m.assign(**fields));all_paired.append(paired.assign(**fields))
    save_csv(OUTPUT/'all_metrics_reviewed.csv',pd.concat(all_metrics))
    save_csv(OUTPUT/'all_paired_comparisons_reviewed.csv',pd.concat(all_paired))

    # Match the exact initial event draws of each binary simulation scenario.
    scenarios=pd.read_csv(OUTPUT/'simulation/scenarios.csv')
    coverage=[]
    for index,spec in scenarios[scenarios.kind.eq('binary')].iterrows():
        n=int(spec.n);k=int(n*spec.budget);trials=cfg['simulation_trials']
        seed=derived_seed(cfg['seed'],'interval_simulation',index)
        rng=np.random.default_rng(seed)
        counts=rng.multinomial(k,[spec.e1*(spec.p0+spec.effect),spec.e0*spec.p0,1-spec.e1*(spec.p0+spec.effect)-spec.e0*spec.p0],size=trials)
        mean=(counts[:,0]/spec.e1-counts[:,1]/spec.e0)/n
        second=(counts[:,0]/spec.e1**2+counts[:,1]/spec.e0**2)/n
        variance=(second-mean**2)*n/(n-1)
        radius=np.sqrt(2*variance*np.log(4/cfg['alpha'])/n)+7*(1/spec.e0+1/spec.e1)*np.log(4/cfg['alpha'])/(3*(n-1))
        low,high=mean-radius,mean+radius;truth=spec.effect*k/n
        covered=(low<=truth)&(high>=truth);detected=low>0
        cl,ch=wilson(covered.sum(),trials);dl,dh=wilson(detected.sum(),trials)
        coverage.append(dict(scenario=index,dataset=spec.dataset,outcome_type='binary',n=n,budget=spec.budget,
            control_rate=spec.p0,effect=spec.effect,e0=spec.e0,e1=spec.e1,method='two_sided_bernstein',
            trials=trials,bootstrap_repeats=0,coverage=covered.mean(),coverage_low=cl,coverage_high=ch,
            detection=detected.mean(),detection_low=dl,detection_high=dh,mean_width=np.mean(high-low),
            zero_width_rate=np.mean(low==high),bias=mean.mean()-truth,seed=seed))
    save_csv(OUTPUT/'simulation/coverage_two_sided.csv',coverage)
    original=pd.read_csv(OUTPUT/'simulation/coverage.csv')
    reviewed=pd.concat([original[original.method.eq('percentile_bootstrap')],pd.DataFrame(coverage)],ignore_index=True)
    save_csv(OUTPUT/'simulation/coverage_reviewed.csv',reviewed)
    save_json(OUTPUT/'interval_review.json',dict(
        reason='Use alpha/2 for each tail of the one-sided empirical Bernstein inequality, yielding log(4/alpha).',
        source='https://arxiv.org/abs/0907.3740',alpha=cfg['alpha'],
        final_sensitivity_method='two_sided_bernstein_log_4_over_alpha',
        original_outputs_preserved=True,point_estimates_and_bootstrap_intervals_unchanged=True,
        reviewed_metric_rows=sum(map(len,all_metrics)),binary_scenarios_rechecked=len(coverage),
        scope='Sensitivity analysis; evaluation-dependent ranks and approximate Criteo propensity still limit universal coverage claims.'))
    print('Reviewed two-sided intervals and 72 matched binary simulation scenarios.',flush=True)


if __name__=='__main__':
    main()
