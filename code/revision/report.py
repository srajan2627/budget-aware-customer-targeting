"""Build concise evidence-based figures and a manuscript-ready results draft."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, OUTPUT, config
from analyze import collect


def table(frame, digits=4):
    # No optional tabulate dependency needed to reproduce the report.
    def cell(x):
        if isinstance(x,(float,np.floating)):
            return '—' if not np.isfinite(x) else f'{x:.{digits}f}'
        return str(x).replace('|','/')
    lines=['| '+' | '.join(map(str,frame.columns))+' |', '| '+' | '.join(['---']*len(frame.columns))+' |']
    lines += ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def build():
    collect(require_complete=True)
    figures=OUTPUT/'figures';figures.mkdir(exist_ok=True)
    metrics=pd.read_csv(OUTPUT/'all_metrics_reviewed.csv')
    stability=pd.read_csv(OUTPUT/'all_stability_vs_null.csv')
    paired=pd.read_csv(OUTPUT/'all_paired_comparisons_reviewed.csv')
    ablation=pd.read_csv(OUTPUT/'all_ensemble_ablations.csv')
    coverage=pd.read_csv(OUTPUT/'simulation/coverage_reviewed.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    # Avoid treating overlapping splits as independent replications.
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,dataset in zip(axes,['hillstrom','criteo']):
        d=metrics[(metrics.dataset==dataset)&(metrics.outcome=='visit')&(metrics.metric=='policy_increment')&(metrics.budget==.1)]
        g=d.groupby('model').estimate.agg(['mean','min','max']).sort_values('mean')
        y=np.arange(len(g));x=10000*g['mean']
        ax.errorbar(x,y,xerr=np.stack([10000*(g['mean']-g['min']),10000*(g['max']-g['mean'])]),fmt='o',color='#146b73',capsize=3)
        ax.set_yticks(y,g.index);ax.axvline(0,color='#999',lw=.8)
        ax.set_title(dataset.capitalize()+' · 10% contact cap')
        ax.set_xlabel('Additional visits per 10,000 eligible customers\nMean and range across five splits (not a CI)')
    fig.savefig(figures/'visit_policy_split_sensitivity.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,dataset in zip(axes,['hillstrom','criteo']):
        d=stability[(stability.dataset==dataset)&(stability.outcome=='visit')&(stability.split_seed==42)&(stability.metric=='top_k_overlap')&(stability.budget==.05)].sort_values('mean')
        yy=np.arange(len(d))
        ax.hlines(yy,100*d.null_low,100*d.null_high,color='#acb7c0',linewidth=5,zorder=1,label='19-permutation reference range')
        ax.scatter(100*d.null_mean,yy,marker='|',s=120,color='#333',zorder=3,label='Null mean')
        ax.scatter(100*d['mean'],yy,color='#146b73',zorder=4,label='Observed mean')
        ax.set_yticks(yy,d.model);ax.set_xlim(0,103);ax.set_title(dataset.capitalize()+' · visits · 5% budget')
        ax.set_xlabel('Exact-k overlap (%) · split 42')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=8,loc='outside lower center',ncol=3)
    fig.savefig(figures/'stability_vs_permutation.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for name,color in [('t_logistic','#146b73'),('t_tree','#ca6d35'),('ensemble','#6853a0')]:
        d=stability[(stability.dataset=='hillstrom')&(stability.split_seed==42)&(stability.metric=='top_k_overlap')&(stability.model==name)&(stability.budget==.05)].set_index('outcome').reindex(['visit','conversion','spend'])
        ax.plot(d.index,100*d['mean'],marker='o',label=name+' observed',color=color)
        ax.plot(d.index,100*d['null_mean'],marker='x',ls='--',label=name+' null',color=color)
    ax.set_ylabel('Mean exact-k overlap (%)');ax.set_title('Hillstrom outcome ablation · 5% budget · split 42')
    ax.legend(fontsize=8,ncols=2);fig.savefig(figures/'outcome_stability.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    sets=[('Binary: bootstrap',coverage[(coverage.outcome_type=='binary')&(coverage.method=='percentile_bootstrap')]),
          ('Binary: two-sided sensitivity',coverage[(coverage.outcome_type=='binary')&(coverage.method=='two_sided_bernstein')]),
          ('Spend: bootstrap',coverage[coverage.outcome_type=='spend'])]
    for i,(name,d) in enumerate(sets):
        ax.scatter(np.full(len(d),i),100*d.coverage,alpha=.5,s=22)
    ax.axhline(95,color='#bb4422',ls='--',label='Nominal 95%');ax.set_xticks(range(3),[s[0] for s in sets])
    ax.set_ylabel('Empirical coverage (%)');ax.set_title('Known-truth interval checks · 2,000 trials per scenario');ax.legend()
    fig.savefig(figures/'interval_coverage.png');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for row,dataset in enumerate(['hillstrom','criteo']):
        for col,outcome in enumerate(['visit','conversion']):
            d=pd.read_csv(OUTPUT/dataset/outcome/'split_42/response_deciles.csv')
            d=d[d.model.eq('response_logistic')].sort_values('decile')
            ax=axes[row,col]
            ax.errorbar(d.decile,100*d.observed_uplift,
                yerr=np.stack([100*(d.observed_uplift-d.bootstrap_low),100*(d.bootstrap_high-d.observed_uplift)]),
                fmt='o-',color='#146b73',capsize=2)
            ax.axhline(0,color='#999',lw=.8);ax.set_xticks(range(1,11))
            ax.set_title(dataset.capitalize()+' · '+outcome)
            ax.set_xlabel('Response-score decile (1 = highest)')
            ax.set_ylabel('Observed uplift (percentage points)')
    fig.suptitle('Response-score diagnostic · split 42\nPointwise bootstrap ranges; sparse conversion ranges can collapse',fontsize=11)
    fig.savefig(figures/'response_score_diagnostic.png');plt.close(fig)

    primary=metrics[(metrics.outcome=='visit')&(metrics.metric=='policy_increment')&(metrics.budget==.1)]
    main_table=primary.groupby(['dataset','model']).estimate.agg(['mean','min','max']).reset_index()
    for c in ['mean','min','max']: main_table[c]*=10000
    main_table=main_table.rename(columns={'mean':'mean visits / 10k','min':'split minimum','max':'split maximum'})
    point_means=primary.groupby(['dataset','model']).estimate.mean()*10000
    primary_interpretation=(
        'At the 10% cap, the logistic T-learner averages '
        f"{point_means['hillstrom','t_logistic']:.1f} additional visits per 10,000 eligible Hillstrom customers, "
        f"versus {point_means['hillstrom','response_logistic']:.1f} for logistic response and "
        f"{point_means['hillstrom','random_action_1']:.1f} for random Men's Email. "
        'On Criteo, the corresponding values are '
        f"{point_means['criteo','t_logistic']:.1f}, {point_means['criteo','response_logistic']:.1f}, and "
        f"{point_means['criteo','random_action_1']:.1f}. "
        'These are average point estimates across overlapping splits. They do not establish a '
        'unique best model, and the earlier conversion-only response advantage should not be '
        'generalized to every outcome. The Criteo S-learner contacts nobody in all five primary '
        'fits, yielding zero policy increment rather than evidence of a successful policy. '
        'Criteo values are benchmark-scale IPW estimates under the approximate released-data '
        'allocation, not forecasts of the original advertisers\' campaign effects.'
    )
    paired_table=paired[(paired.outcome=='visit')&(paired.split_seed==42)&
        (paired.budget==.1)&(paired.reference=='response_logistic')][
        ['dataset','model','effect_per_10000','bootstrap_low','bootstrap_high']].copy()
    for col in ['bootstrap_low','bootstrap_high']:
        paired_table[col]*=10000
    paired_table=paired_table.rename(columns={'effect_per_10000':'difference / 10k',
        'bootstrap_low':'95% low / 10k','bootstrap_high':'95% high / 10k'})
    curve_rows=[]
    curve=metrics[(metrics.outcome=='visit')&(metrics.split_seed==42)&(metrics.model=='t_logistic')]
    for (dataset,scope),part in curve.groupby(['dataset','scope']):
        row={'dataset':dataset,'scope':scope}
        for metric in ['AUUC','Qini','uplift_at_k']:
            use=part[part.metric.eq(metric)]
            if metric=='uplift_at_k':use=use[use.budget.eq(.1)]
            r=use.iloc[0]
            row[metric if metric!='uplift_at_k' else 'uplift at 10%']=f'{r.estimate:.4f} [{r.bootstrap_low:.4f}, {r.bootstrap_high:.4f}]'
        curve_rows.append(row)
    base=stability[(stability.outcome=='visit')&(stability.split_seed==42)&(stability.metric=='top_k_overlap')&(stability.budget==.05)]
    st=base[['dataset','model','mean','null_mean','null_low','null_high']].copy()
    for c in ['mean','null_mean','null_low','null_high']: st[c]*=100
    st=st.rename(columns={'mean':'observed %','null_mean':'null mean %','null_low':'null 2.5%','null_high':'null 97.5%'})
    rank_table=stability[(stability.outcome=='visit')&(stability.split_seed==42)&
        (stability.metric=='spearman')&(stability.scope=='combined')][['dataset','model','mean','null_mean']]
    rank_table=rank_table.rename(columns={'mean':'rank rho','null_mean':'null rank rho'})
    st=st.merge(rank_table,on=['dataset','model'])
    emails=stability[(stability.dataset=='hillstrom')&(stability.outcome=='visit')&
        (stability.split_seed==42)&(stability.metric=='email_agreement')&(stability.budget==.05)][
        ['model','mean','null_mean','valid_pairs']].copy()
    emails['mean']*=100;emails['null_mean']*=100
    emails=emails.rename(columns={'mean':'email agreement %','null_mean':'null email agreement %'})
    power=pd.concat([pd.read_csv(OUTPUT/d/'minimum_detectable_uplift.csv') for d in ['hillstrom','criteo']])
    power=power[(power.split_seed==42)&(power.action==1)][['dataset','outcome','budget','control_mean','minimum_detectable_uplift','minimum_detectable_percentage_points']]
    power['MDE / control mean']=power.minimum_detectable_uplift/power.control_mean
    coverage_summary=coverage.groupby(['outcome_type','method']).agg(min_coverage=('coverage','min'),max_coverage=('coverage','max'),max_zero_width=('zero_width_rate','max')).reset_index()
    dense=coverage[(coverage.outcome_type=='binary')&(coverage.control_rate>=.04)&(coverage.method=='percentile_bootstrap')]
    mechanism=[]; failures=[]; disagreement=[];flat=[]
    for dataset in ['hillstrom','criteo']:
        for outcome in config()[dataset+'_outcomes']:
            p=OUTPUT/dataset/outcome/'split_42'
            mechanism.append(pd.read_csv(p/'response_uplift_rank_agreement.csv'))
            f=pd.read_csv(p/'group_recommended_uplift.csv')
            failures.append(f[f.negative_observed].sort_values('observed_increment_per_selected').head(3))
            g=pd.read_csv(p/'group_disagreement.csv')
            disagreement.append(g.sort_values('mean_pairwise_audience_disagreement',ascending=False).head(3))
            flat.append(pd.read_csv(p/'model_diagnostics.csv'))
    fail=pd.concat(failures)
    negsummary=pd.concat([pd.read_csv(OUTPUT/d/o/'split_42/group_recommended_uplift.csv') for d in ['hillstrom','criteo'] for o in config()[d+'_outcomes']])
    negsummary=negsummary.groupby(['dataset','outcome']).agg(negative_slices=('negative_observed','sum'),slices_tested=('negative_observed','size'),sparse_slices=('sparse','sum')).reset_index()
    flat_cases=pd.concat(flat)
    flat_cases=flat_cases[flat_cases.fraction_all_action_scores_zero.ge(.99)]
    sections=[
        '# Reliable Customer Targeting Under Limited Marketing Campaign Budgets\n\n## Revised empirical results — December 2026\n\nManav Mendonca and Srajan Jain · CIS 631 · Minnesota State University, Mankato\n\nThis results draft accompanies the revised protocol and executable evidence package. It describes completed runs, not the November revision plan. It does not replace the original reports.\n',
        '## Abstract\n\nWe evaluated budget-constrained targeting on Hillstrom and a frozen 250,000-row sample of corrected Criteo v2.1. Visits are primary, with conversion and spending as secondary outcomes where available. Nine policy variants, repeated splits, matched treatment-permutation references, and independent interval simulations distinguish audience stability, treatment choice, and evaluation uncertainty. Results depend on outcome, model, budget, and split; list consistency alone does not establish causal targeting value. Sparse-outcome inference remains a material limitation.\n',
        '## Contribution and literature positioning\n\nOur contribution is a comparative reliability audit of randomized benchmarks, including multiple treatments under one shared budget, that separates audience stability from treatment-choice stability and evaluation uncertainty from retraining instability. We do not introduce a new uplift estimator or claim to invent stability-aware selection. Fernández-Loría and Provost motivate testing whether response prediction can outperform noisier causal rankings; Pacella et al. and Yang et al. are adjacent work. Zhu et al. and Verbeken et al. motivate caution about interpreting ranking metrics. Full references and methodological differences appear in [the protocol](revision_protocol.md#related-work-and-contribution).\n',
        '## Design\n\nFive treatment-stratified splits use common training and evaluation customers for every model. Hillstrom uses 51,200 training and 12,800 evaluation rows. Criteo uses 51,200 training rows and 50,000 evaluation rows from the frozen sample. Models include response and T-learners, S-learner, weighted class transformation, cross-fitted DR-learner, an honest causal forest, and a fixed heterogeneous ensemble. Spending uses regression and transformed outcomes. The original seven Hillstrom inputs encode to eleven columns; history_segment and post-treatment variables are excluded. Criteo uses twelve supplied anonymized covariates and excludes exposure. See [the complete protocol](revision_protocol.md) for all formulas and caveats.\n',
        '## Primary outcome: policy value\n\nThe following values are incremental visits per 10,000 eligible customers at a 10% shared contact cap. Ranges describe variation across five overlapping splits, not confidence intervals. Paired comparisons and bootstrap intervals at all three budgets, for each active treatment and the combined policy, are retained in the CSV evidence.\n\n'+primary_interpretation+'\n\n'+table(main_table,2)+'\n\n![Visit policy split sensitivity](../../results/revision/figures/visit_policy_split_sensitivity.png)\n',
        '### Paired model differences\n\nOn the prespecified reference split 42, the following effects compare each model with logistic response at the 10% cap. Positive values favor the named model. These pointwise paired-bootstrap intervals retain the shared evaluation customers; they are not pooled intervals over five splits or multiplicity-adjusted intervals. An interval crossing zero does not establish a difference. All random-targeting contrasts, other budgets, split-specific effects, and Holm diagnostics remain in the evidence tables.\n\n'+table(paired_table,2)+'\n',
        '### Per-treatment and combined ranking metrics\n\nThe logistic T-learner on visits, split 42, illustrates the metric definitions below; every model and all budgets are in `all_metrics_reviewed.csv`. Entries are estimates with pointwise 95% bootstrap ranges in brackets. AUUC and Qini are unstandardized probability-scale areas; uplift at 10% is incremental visit probability per selected customer. Hillstrom actions 1 and 2 denote Men\'s and Women\'s Email; Criteo action 1 is treatment. The combined Hillstrom curve retains model-selected actions and differs from its single-treatment curves. Criteo has one active action, so its combined and action-1 curves coincide.\n\n'+table(pd.DataFrame(curve_rows),4)+'\n',
        '## Reliability against the correct reference\n\nAt a 5% budget on split 42, compare observed mean overlap with refits of treatment-shuffled training data. The null preserves prognostic X–Y structure, so a response model can remain stable without treatment signal. These ranges come from only nineteen permutations and are coarse descriptive references, not precise confidence intervals. Pairwise comparisons share refits.\n\n'+table(st,2)+'\n\nHillstrom candidate email-choice agreement among customers shared by both exact-k lists (5% budget, split 42) is shown separately below. This is conditional on inclusion in both candidate lists; it is not agreement on the final positive-cap lists.\n\n'+table(emails,2)+'\n\n![Permutation reference](../../results/revision/figures/stability_vs_permutation.png)\n\nCriteo has only one active treatment; reporting 100% active-treatment agreement there would be uninformative. Constant predictions and empty positive-cap policies are explicitly flagged. Full Spearman, Jaccard, positive-cap overlap, and Hillstrom email agreement results are in `all_stability_vs_null.csv`.\n',
        '## Ensemble and outcome ablations\n\nThe ensemble averages logistic T-learner, tree T-learner, and DR scores using fixed equal weights. Its comparisons with each constituent use matched refit pairs and matched permutation contrasts. An ensemble need not improve stability over every component. Outcome comparisons keep the split, sampling seeds, budgets, and measures fixed. Spending differs from binary outcomes in both rarity and magnitude variability, so its instability cannot be attributed to rarity alone.\n\n'+table(ablation[(ablation.split_seed==42)&(ablation.metric=='top_k_overlap')&(ablation.budget==.05)][['dataset','outcome','reference','observed_difference','null_mean']],4)+'\n\n![Outcome stability](../../results/revision/figures/outcome_stability.png)\n\nThese results extend the multi-treatment audience/action distinction and separated uncertainty analysis; they do not claim that stability-aware uplift evaluation itself is new relative to Pacella et al., or replace the structural-bias analysis of Yang et al.\n',
        '## Conditional minimum detectable uplift\n\nThese are normal-approximation planning values for 80% power at two-sided alpha .05, assuming homogeneous selected-population moments estimated from development controls. They are not observed power or guarantees for between-model comparisons. Binary uplift is an absolute probability change; percentage points are also shown. Spending is in the original monetary units per selected customer. The ratio to the control mean helps compare relative effect requirements across differently scaled outcomes.\n\n'+table(power,4)+'\n',
        '## Interval choice and simulation coverage\n\nWe retain ordinary paired percentile bootstrap intervals for visits as approximate fixed-score evaluation intervals. In the binary scenarios with control rates at least 4%, their empirical coverage ranged from '+f'{100*dense.coverage.min():.2f}% to {100*dense.coverage.max():.2f}%'+', so nominal 95% coverage is approximate even in this range. For sparse conversion, use the two-sided empirical-Bernstein interval as a sensitivity interval and avoid decisions based on a zero-width bootstrap. This sensitivity interval is very conservative in the tested scenarios. For unbounded, sparse spend, percentile ranges are descriptive: the simulation does not support a blanket 95% coverage claim, and no statistically conclusive spending improvement is asserted.\n\n'+table(coverage_summary,4)+'\n\n![Interval coverage](../../results/revision/figures/interval_coverage.png)\n\nThere are 84 additional scenarios with 2,000 trials each. These supplement, rather than overwrite, the historical 109 scenarios. Coverage concerns fixed policies under specified data-generating processes, not arbitrary adaptive selection or every model contrast.\n',
        '## Predictive-versus-causal mechanism\n\nResponse and T-learner policies share their underlying arm fits; differences therefore isolate the ranking rule. The table gives held-out response/uplift score rank agreement. The corresponding response-score decile files relate predicted response levels to observed held-out incremental outcomes. Interpret these alongside paired policy effects and the outcome stability ablation: compatibility with the bias–variance explanation is not identification of an individual treatment effect or proof of the mechanism.\n\n'+table(pd.concat(mechanism),4)+'\n\n![Response-score diagnostic](../../results/revision/figures/response_score_diagnostic.png)\n\nFor visits on split 42, the highest response-score decile has the largest observed uplift on each dataset, although the Hillstrom relationship is not monotonic. This is compatible with prognostic scores carrying useful treatment-benefit information. Hillstrom conversion does not show a clean increasing relationship, and sparse Criteo conversion deciles include collapsed bootstrap intervals. These mixed diagnostics support retaining response baselines, not a universal claim that predictive targeting is superior.\n',
        '## Failure analysis\n\nGroups use development-defined history quartiles and existing baseline categories, or anonymized Criteo feature quartiles. The counts below include overlapping exploratory groups; they are not counts of independently confirmed harmful segments. Negative observed uplift is reported with sample sizes, contributing events, and uncertainty.\n\n'+table(negsummary,0)+'\n\nExamples of the most negative estimates (small slices can be noisy):\n\n'+table(fail[['dataset','outcome','model','budget','group','recommended_action','selected_n','observed_increment_per_selected','bootstrap_low','bootstrap_high']],4)+'\n\nGroups with the most contact-selection disagreement:\n\n'+table(pd.concat(disagreement)[['dataset','outcome','budget','group','n','mean_pairwise_audience_disagreement','mean_active_action_disagreement']],4)+'\n',
        '### Why some apparently stable policies are uninformative\n\nThe following split-42 fits assigned zero treatment effect to almost every evaluation customer. A constant-effect score can produce perfect exact-k overlap simply because the tie order is fixed, while its positive-cap policy contacts nobody. This is a model failure case to disclose, not a successful targeting result. A pooled response tree may ignore treatment when treatment contributes little to its prediction objective.\n\n'+table(flat_cases[['dataset','outcome','model','fraction_all_action_scores_zero','unique_best_scores']],4)+'\n\nFor Hillstrom visits at the 20% cap, high disagreement occurs among customers with no prior Men’s-merchandise purchases, rural ZIP classifications, and prior Women’s-merchandise purchases. These are overlapping historical-purchase/context groups, not demographic identities. They differ in signals about prior engagement and merchandise mix; the observed pattern is compatible with models using those limited signals differently, but does not establish why a particular customer benefits. Criteo groups describe anonymous feature ranges, so an equally specific behavioral explanation is not supported.\n',
        '## Threats to validity\n\n**Internal:** prior EDA and repeated evaluation reuse, rare events, multiple comparisons, model misspecification, approximate propensity and interval calculations, and coarse permutation resolution. Holm adjustments are supplied for paired-score diagnostics, but sparse asymptotic p-values remain unreliable. Five overlapping splits do not yield five independent experiments.\n\n**External:** Hillstrom is one 2008 retailer campaign with few covariates. Criteo broadens selection-reliability evidence, but its anonymization, publisher subsampling, and binary treatment differ from the multi-email problem. Training uses a compute-bounded subset of Criteo, not the full release.\n\n**Construct:** offline uplift and reproducible lists are imperfect proxies for deployment value, especially with equal-cost assumptions, short outcome windows, no net-profit analysis, and no direct individual counterfactual labels. Fixed tie-breaking can make uninformative scores appear stable.\n',
        '## Ethics and scope\n\nBehavior-based targeting can manipulate susceptible customers or exclude groups from opportunities. No protected-class fairness claim is possible with these covariates. Merchandise-history indicators are not treated as gender. GenAI is excluded from this analysis and its effectiveness claims; historical prototype files are preserved only as historical artifacts. Segmentation remains supporting interpretation.\n',
        '## Reproducibility and evidence\n\nSee [README_REVISION.md](../../README_REVISION.md) for the clean-environment commands, dependencies, and evidence map. Source-row samples, split assignments, model predictions, bootstrap draws, null summaries, simulation scenarios, code/configuration hashes, and verification records accompany the results. `verification.json` checks that all original tracked files are byte-for-byte unchanged and reconstructs new metric estimates and interval endpoints from saved evidence.\n'
    ]
    (ROOT/'docs/research/revision_results.md').write_text('\n'.join(sections))
    brief=[
        '# Project revision: what changed and what it means',
        'This revision keeps every originally tracked file intact. It adds a separate analysis '
        'under `code/revision` and `results/revision`, with `README_REVISION.md` as the new entry point. '
        'The GitHub main branch has not been changed by this work.',
        '## What was added',
        '- Visits as the main outcome, with purchases and spending retained.\n'
        '- A corrected Criteo sample to check selection reliability on a second dataset.\n'
        '- Additional causal models, an ensemble, five data splits, and matched comparisons.\n'
        '- Treatment-label shuffling to distinguish meaningful stability from stability caused by '
        'ordinary customer patterns or fixed tie ordering.\n'
        '- Power tables, an additional 84 interval-simulation scenarios, failure-group analysis, '
        'updated literature, threats to validity, and ethics. GenAI is outside the revised research claims.',
        '## What the main results mean',
        primary_interpretation,
        '**A consistent list is not automatically a good list.** Some models remain highly stable '
        'after treatment labels are shuffled. The relevant question is whether the real model is '
        'both useful on held-out data and more stable than its matched no-treatment-signal reference.',
        '**An ensemble is not automatically the most stable model.** It can improve on a weaker '
        'component while remaining less stable than a stronger one. The saved comparisons measure '
        'this directly rather than assuming that averaging helps.',
        '**Rare purchases and spending still require caution.** The simulations show why an '
        'interval of zero width can be misleading. Visits use approximate bootstrap intervals; '
        'conversion also has a conservative sensitivity interval. Sparse spending does not support '
        'a blanket 95% coverage claim.',
        '## Scope and limits to explain',
        'Criteo tests contact selection with one treatment, not choosing between two emails. '
        'Its 250,000-row sample supplies 50,000 evaluation rows per split; training is capped at '
        '51,200. The nineteen permutations provide coarse reference ranges. The five splits overlap, '
        'so they are not five independent experiments. This is an exploratory reanalysis of data '
        'already examined during the project, not a new confirmatory trial.',
        '## Where to look',
        '- [Detailed results and figures](revision_results.md).\n'
        '- [Each professor request and its evidence](feedback_response.md).\n'
        '- [Exact methods, assumptions, and references](revision_protocol.md).\n'
        '- [Plain-English notebook](../../notebooks/Final_Revision_Walkthrough.ipynb).\n'
        '- [Reproduction and safe branch import](../../README_REVISION.md).',
        'Before submission, review the executed notebook and integrate the results draft into '
        'the required final-paper format. Publish the separate revision branch from your own '
        'authenticated GitHub environment; importing it does not require changing your existing main checkout.'
    ]
    (ROOT/'docs/research/revision_summary.md').write_text('\n\n'.join(brief)+'\n')
    print('Created revised results draft and five figures',flush=True)


if __name__=='__main__':
    build()
