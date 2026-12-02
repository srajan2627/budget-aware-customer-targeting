"""Verify unchanged historical files and the revision's saved numerical evidence."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, OUTPUT, config, sha256, save_json, manifest, derived_seed
from metrics import score_columns, bootstrap, bernstein_interval, metric_bound, paired_comparisons
from analyze import collect


def historical_preservation():
    base=config()['baseline_commit']
    files=subprocess.check_output(['git','ls-tree','-r','--name-only',base],cwd=ROOT,text=True).splitlines()
    changed=[]
    for path in files:
        original=subprocess.check_output(['git','show',f'{base}:{path}'],cwd=ROOT)
        current=ROOT/path
        if not current.exists() or current.read_bytes()!=original:
            changed.append(path)
    if changed:
        raise AssertionError('Historical files changed: '+str(changed))
    return dict(baseline_commit=base,original_files_checked=len(files),changed_original_files=changed)


def reproduce_reference():
    """Rebuild one full model/uncertainty run as a deterministic regression check."""
    from data import load, split, capped_training
    from models import fit_all
    from threadpoolctl import threadpool_limits
    cfg=config();dataset='hillstrom';outcome='visit';split_seed=cfg['split_seeds'][0]
    p=OUTPUT/dataset/outcome/f'split_{split_seed}'
    saved=np.load(p/'predictions.npz')
    frame=load(dataset);dev,ev=split(frame,split_seed)
    training=frame.iloc[capped_training(frame,dev,split_seed)]
    evaluation=frame.iloc[ev]
    seed=derived_seed(cfg['seed'],dataset,outcome,split_seed,'fit')
    with threadpool_limits(limits=1):
        predictions=fit_all(training,evaluation,dataset,outcome,seed)
        errors={name:float(np.max(np.abs(values-saved[name]))) for name,values in predictions.items()}
        scores,_,_=score_columns(predictions,saved['action'],saved['outcome'],
            np.array(cfg['propensities'][dataset]),cfg['budgets'],cfg['tie_seed'])
        rebuilt=bootstrap(scores,cfg['bootstrap_repeats'],derived_seed(seed,'bootstrap'))
    exact=all(error==0 for error in errors.values())
    exact_boot=np.array_equal(rebuilt,np.load(p/'evaluation_bootstrap.npz')['means'])
    # Exact matches are expected in this pinned runtime; tolerances accommodate
    # platform BLAS differences when the author verifies on another computer.
    for name,values in predictions.items():
        np.testing.assert_allclose(values,saved[name],rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(rebuilt,np.load(p/'evaluation_bootstrap.npz')['means'],rtol=1e-8,atol=1e-10)
    result=dict(dataset=dataset,outcome=outcome,split_seed=split_seed,
                model_maximum_absolute_errors=errors,predictions_exact_match=exact,
                bootstrap_exact_match=exact_boot,predictions_within_tolerance=True,
                bootstrap_within_tolerance=True)
    save_json(OUTPUT/'deterministic_reproduction.json',result)
    return result


def verify_numbers():
    cfg=config();checked=0;max_error=0.;runtimes=[];stability_cells=0;paired_rows=0
    for dataset in ['hillstrom','criteo']:
        assignments=pd.read_csv(OUTPUT/dataset/'split_assignments.csv.gz')
        for outcome in cfg[dataset+'_outcomes']:
            for seed in cfg['split_seeds']:
                p=OUTPUT/dataset/outcome/f'split_{seed}'
                z=np.load(p/'predictions.npz')
                assigned=assignments[assignments.split_seed.eq(seed)]
                assert assigned.source_row.is_unique
                expected=assigned.loc[assigned.role.eq('evaluation'),'source_row'].to_numpy()
                assert set(z['source_row'])==set(expected)
                assert not set(z['source_row']) & set(assigned.loc[assigned.role.eq('training'),'source_row'])
                predictions={k:z[k] for k in z.files if k not in ['source_row','action','outcome']}
                s,meta,_=score_columns(predictions,z['action'],z['outcome'],np.array(cfg['propensities'][dataset]),cfg['budgets'],cfg['tie_seed'])
                saved=pd.read_csv(p/'metrics.csv')
                np.testing.assert_allclose(s.mean(0),saved.estimate,rtol=2e-10,atol=2e-12)
                max_error=max(max_error,float(np.max(np.abs(s.mean(0)-saved.estimate))))
                b=np.load(p/'evaluation_bootstrap.npz')['means']
                np.testing.assert_allclose(np.quantile(b,.025,axis=0),saved.bootstrap_low,rtol=2e-10,atol=2e-12)
                np.testing.assert_allclose(np.quantile(b,.975,axis=0),saved.bootstrap_high,rtol=2e-10,atol=2e-12)
                comparisons=pd.DataFrame(paired_comparisons(s,meta,b,np.array(cfg['propensities'][dataset]),outcome!='spend'))
                saved_comparisons=pd.read_csv(p/'paired_comparisons_reviewed.csv')
                for column in ['effect','effect_per_10000','bootstrap_low','bootstrap_high','standardized_score_effect']:
                    np.testing.assert_allclose(comparisons[column],saved_comparisons[column],rtol=2e-10,atol=2e-12,equal_nan=True)
                paired_rows+=len(comparisons)
                if outcome!='spend':
                    e=np.array(cfg['propensities'][dataset]);reviewed=pd.read_csv(p/'metrics_reviewed.csv')
                    lo,hi=bernstein_interval(s,np.array([metric_bound(col,e) for col in meta]),alpha=cfg['alpha']/2)
                    np.testing.assert_allclose(lo,reviewed.sensitivity_low,rtol=2e-10,atol=2e-12)
                    np.testing.assert_allclose(hi,reviewed.sensitivity_high,rtol=2e-10,atol=2e-12)
                status=json.loads((p/'evaluation_complete.json').read_text())
                assert status['protocol_sha256']==sha256(ROOT/'configs/revision.json')
                for core in ['data.py','models.py','metrics.py','stability.py']:
                    assert status['code_sha256'][core]==sha256(ROOT/'code/revision'/core),core
                checked+=len(saved)
                runtimes.append(status['elapsed_seconds'])
                if outcome=='visit' or seed==cfg['split_seeds'][0]:
                    stability_status=json.loads((p/'stability_complete.json').read_text())
                    assert stability_status['protocol_sha256']==sha256(ROOT/'configs/revision.json')
                    assert stability_status['refits']==cfg['training_refits']
                    assert stability_status['permutations']==cfg['treatment_permutations']
                    for core in ['data.py','models.py','metrics.py','stability.py']:
                        assert stability_status['code_sha256'][core]==sha256(ROOT/'code/revision'/core)
                    reference=pd.read_csv(p/'stability_vs_null.csv')
                    assert set(reference.null_replicates.unique()).issubset(set(range(20)))
                    for i in range(cfg['treatment_permutations']):
                        assert (p/f'stability_permutation_{i:02d}.csv').exists()
                    pairs=pd.read_csv(p/'stability_pairs.csv.gz')
                    from run import observed_files_complete
                    assert observed_files_complete(p,len(z['source_row'])*len(predictions)*len(cfg['budgets']))
                    from stability import summarize_pairs,compare_null
                    obs=summarize_pairs(pairs)
                    null_frames=[]
                    keys=['model','scope','budget','metric']
                    expected_keys=set(obs[keys].itertuples(index=False,name=None))
                    for i in range(cfg['treatment_permutations']):
                        frame=pd.read_csv(p/f'stability_permutation_{i:02d}.csv')
                        assert len(frame)==len(obs)
                        assert set(frame[keys].itertuples(index=False,name=None))==expected_keys
                        assert frame.permutation.eq(i).all()
                        null_frames.append(frame)
                    nulls=pd.concat(null_frames)
                    rebuilt=compare_null(obs,nulls)
                    np.testing.assert_allclose(rebuilt['mean'],reference['mean'],rtol=2e-10,atol=2e-12,equal_nan=True)
                    np.testing.assert_allclose(rebuilt.null_mean,reference.null_mean,rtol=2e-10,atol=2e-12,equal_nan=True)
                    stability_cells+=1
    scenarios=pd.read_csv(OUTPUT/'simulation/scenarios.csv')
    coverage=pd.read_csv(OUTPUT/'simulation/coverage.csv')
    assert len(scenarios)==84
    assert len(coverage)==156  # two binary methods for 72 scenarios, one for 12 spend scenarios
    raw_metrics=pd.read_csv(OUTPUT/'all_metrics.csv')
    reviewed_metrics=pd.read_csv(OUTPUT/'all_metrics_reviewed.csv')
    assert len(reviewed_metrics)==len(raw_metrics)
    for column in ['estimate','bootstrap_low','bootstrap_high']:
        np.testing.assert_allclose(raw_metrics[column],reviewed_metrics[column],rtol=2e-10,atol=2e-12,equal_nan=True)
    reviewed_coverage=pd.read_csv(OUTPUT/'simulation/coverage_reviewed.csv')
    assert len(reviewed_coverage)==156
    assert (reviewed_coverage.method=='two_sided_bernstein').sum()==72
    assert set(reviewed_metrics.loc[reviewed_metrics.outcome.ne('spend'),'sensitivity_method'])=={'two_sided_bernstein_log_4_over_alpha'}
    reproduction=json.loads((OUTPUT/'deterministic_reproduction.json').read_text())
    assert reproduction['predictions_within_tolerance'] and reproduction['bootstrap_within_tolerance']
    return dict(metric_rows_recomputed=checked,paired_comparison_rows_recomputed=paired_rows,maximum_csv_rounding_error=max_error,
                evaluation_fit_seconds=sum(runtimes),evaluation_cells=len(runtimes),
                stability_cells=stability_cells,additional_simulation_scenarios=len(scenarios),
                split_assignments_checked=True,deterministic_reproduction_checked=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preservation-only',action='store_true')
    args=p.parse_args()
    result=historical_preservation()
    if not args.preservation_only:
        collect(require_complete=True)
        reproduce_reference()
        result.update(verify_numbers())
        result['complete_revision_matrix']=True
    save_json(OUTPUT/'verification.json',result)
    manifest()
    print(json.dumps(result,indent=2))
