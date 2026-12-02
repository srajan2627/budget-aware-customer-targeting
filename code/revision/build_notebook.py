"""Create an explanatory notebook that reads, rather than overwrites, evidence."""
import argparse
import nbformat as nbf
from common import ROOT, OUTPUT, save_json


def execute_in_process(notebook):
    """Execute these Python-only cells with IPython, without kernel sockets."""
    import base64
    import io
    import os
    from contextlib import redirect_stdout, redirect_stderr
    from IPython.core.interactiveshell import InteractiveShell
    shell=InteractiveShell.instance()
    previous_publish=shell.display_pub.publish
    previous_cwd=os.getcwd();os.chdir(ROOT)
    count=0
    try:
        for cell in notebook.cells:
            if cell.cell_type!='code':
                continue
            count+=1;outputs=[]
            class Stream(io.TextIOBase):
                def __init__(self,name):self.name=name
                def write(self,value):
                    if value:
                        if outputs and outputs[-1].output_type=='stream' and outputs[-1].name==self.name:
                            outputs[-1].text+=value
                        else:
                            outputs.append(nbf.v4.new_output('stream',name=self.name,text=value))
                    return len(value)
            def publish(data,metadata=None,**kwargs):
                data={key:base64.b64encode(value).decode() if isinstance(value,bytes) else value for key,value in data.items()}
                outputs.append(nbf.v4.new_output('display_data',data=data,metadata=metadata or {}))
            shell.display_pub.publish=publish
            with redirect_stdout(Stream('stdout')),redirect_stderr(Stream('stderr')):
                result=shell.run_cell(cell.source,store_history=False)
            error=result.error_before_exec or result.error_in_exec
            if error:
                raise RuntimeError(f'Notebook code cell {count} failed: {error}') from error
            cell.execution_count=count;cell.outputs=outputs
    finally:
        shell.display_pub.publish=previous_publish
        os.chdir(previous_cwd)
    return count


def build():
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(text))
    def code(text): cells.append(nbf.v4.new_code_cell(text))
    md('# Final revision walkthrough\n**Reliable Customer Targeting Under Limited Marketing Campaign Budgets**\n\nThis notebook explains the professor-feedback revision using saved evidence. It does not retrain or overwrite the historical project. The full experiment commands are in `README_REVISION.md`.\n\n**Question:** When we can contact only a small fraction of customers, do we choose people who benefit, and do we keep choosing the same people after retraining?')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/revision.json').exists())\nR = ROOT / 'results/revision'\ncfg = json.loads((R / 'frozen_protocol.json').read_text())\nprint('Primary outcome:', cfg['primary_outcome'])\nprint('Split seeds:', cfg['split_seeds'])\nprint('Contact budgets:', cfg['budgets'])")
    md('## 1. Outcomes and datasets\nVisits are now primary because they occur more frequently than purchases. Conversion and spending remain secondary. A visit is not a purchase or profit. Criteo is a separate treatment-versus-control benchmark; it does not have two email types.\n\nThis cell divides observed event counts by customer counts. Criteo counts describe the frozen 250,000-row sample, not the full release.')
    code("for dataset in ['hillstrom', 'criteo']:\n    d = pd.read_csv(R / dataset / 'data_summary.csv')\n    d['visit_rate'] = d.visits / d.n\n    d['conversion_rate'] = d.conversions / d.n\n    print(dataset)\n    display(d)")
    md('## 2. Inputs and models\nHillstrom uses recency, history, mens, womens, newbie, zip_code, and channel. Five numeric/binary columns plus six one-hot category columns give eleven encoded inputs. We exclude history_segment, treatment, and all outcomes. Merchandise flags describe previous purchases, not gender. Criteo uses f0–f11 and excludes post-treatment exposure.\n\n**Response models:** who is likely to respond after contact? **Uplift models:** whose response is expected to improve because of contact? The T-learner subtracts a control-arm prediction from an active-arm prediction. The S-learner uses one pooled model; DR uses cross-fitted outcome models and randomized assignment weights; the causal forest uses honest trees with a causal splitting criterion. Spending uses regression, not binary classifiers.')
    code("models = pd.read_csv(R / 'hillstrom/visit/split_42/model_diagnostics.csv')\ndisplay(models[['model', 'fraction_all_action_scores_zero', 'fraction_no_positive_score', 'unique_best_scores']])")
    md('## 3. Policy value across splits\nSelect visits at the 10% shared budget. Multiply the incremental outcome per eligible customer by 10,000 to express additional visits per 10,000 customers. Minimum and maximum describe the five overlapping splits; they are not a confidence interval. A larger point estimate does not prove superiority.')
    code("metrics = pd.read_csv(R / 'all_metrics_reviewed.csv')\nvisits = metrics.query(\"outcome == 'visit' and metric == 'policy_increment' and budget == 0.10\")\ndisplay((visits.groupby(['dataset', 'model']).estimate.agg(['mean', 'min', 'max']) * 10000).round(2))\ndisplay(Image(filename=str(R / 'figures/visit_policy_split_sensitivity.png')))")
    md('## 4. Paired comparisons\nModels are compared on the same evaluation customers and the same bootstrap draws. The difference is paired, which retains the correlation between models. Effect per 10,000 is directly interpretable. Holm adjustment accounts for the tested contrast family but does not repair sparse data. Bootstrap interval columns below remain in outcome units per eligible customer.')
    code("paired = pd.read_csv(R / 'all_paired_comparisons_reviewed.csv')\ndisplay(paired.query(\"outcome == 'visit' and split_seed == 42 and budget == 0.10 and reference == 'random_action_1'\")[[\n    'dataset', 'model', 'effect_per_10000', 'bootstrap_low', 'bootstrap_high', 'holm_p', 'contributing_events'\n]].round(5))")
    md('## 5. Stability versus the treatment-permutation reference\nShuffling treatment labels removes treatment signal while preserving the customer-feature/outcome relationship. A response model can therefore remain very stable under this null. Compare observed overlap with the matched null mean, not only with independent random lists.\n\nNineteen permutations give coarse reference ranges. The 190 pairs from twenty refits share models and are not independent observations. Criteo has no choice between active treatments, so email agreement is omitted.')
    code("stability = pd.read_csv(R / 'all_stability_vs_null.csv')\ndisplay(stability.query(\"outcome == 'visit' and split_seed == 42 and metric == 'top_k_overlap' and budget == 0.05\")[[\n    'dataset', 'model', 'mean', 'null_mean', 'null_low', 'null_high', 'null_replicates'\n]].round(4))\ndisplay(Image(filename=str(R / 'figures/stability_vs_permutation.png')))")
    md('## 6. Rank correlation\nOverlap measures agreement only among the top selected customers. Spearman correlation measures the ordering of all customers. A fairly stable overall ordering can still move many people across a tight cutoff. Constant scores have undefined correlation, not perfect correlation.')
    code("display(stability.query(\"outcome == 'visit' and split_seed == 42 and metric == 'spearman' and scope == 'combined'\")[[\n    'dataset', 'model', 'mean', 'null_mean', 'valid_pairs'\n]].round(4))")
    md('## 7. Ensemble and outcome ablations\nThe ensemble averages the logistic T-learner, tree T-learner, and DR-learner scores with fixed equal weights. Positive differences mean it was more stable than the named constituent. It need not beat every component.\n\nThe outcome comparison holds the split, budget, and resample seeds fixed. Spending varies in magnitude as well as event frequency, so not every difference can be attributed to rarity.')
    code("ensemble = pd.read_csv(R / 'all_ensemble_ablations.csv')\ndisplay(ensemble.query(\"outcome == 'visit' and split_seed == 42 and metric == 'top_k_overlap' and budget == 0.05\")[[\n    'dataset', 'reference', 'observed_difference', 'null_mean', 'null_low', 'null_high'\n]].round(4))\ndisplay(stability.query(\"dataset == 'hillstrom' and split_seed == 42 and metric == 'top_k_overlap' and budget == 0.05\").pivot(index='model', columns='outcome', values='mean').round(4))\ndisplay(Image(filename=str(R / 'figures/outcome_stability.png')))")
    md('## 8. Minimum detectable uplift\nThis planning calculation asks how large an improvement would need to be for 80% detection power under specified assumptions. It is not the improvement achieved by a model. It uses development-control moments, a homogeneous selected population, a normal approximation, and a two-sided 5% test. Binary effects are absolute probability differences; spending is in monetary units.')
    code("for dataset in ['hillstrom', 'criteo']:\n    power = pd.read_csv(R / dataset / 'minimum_detectable_uplift.csv')\n    display(power.query('split_seed == 42 and action == 1')[[\n        'dataset', 'outcome', 'budget', 'control_mean', 'minimum_detectable_uplift', 'minimum_detectable_percentage_points'\n    ]].round(5))")
    md('## 9. Interval simulations\nSimulation provides known truth, letting us check how often the interval includes it. In sparse slices, a zero-width bootstrap interval does not mean we know the effect exactly. The additional 84 scenarios examine binary outcomes and zero-inflated spending. The two-sided binary sensitivity interval is conservative; spending ranges do not justify a blanket 95% coverage claim.')
    code("coverage = pd.read_csv(R / 'simulation/coverage_reviewed.csv')\ndisplay(coverage.groupby(['outcome_type', 'method']).agg(\n    minimum_coverage=('coverage', 'min'), maximum_coverage=('coverage', 'max'),\n    maximum_zero_width=('zero_width_rate', 'max')).round(4))\ndisplay(Image(filename=str(R / 'figures/interval_coverage.png')))")
    md('## 10. Failure groups\nGroups use baseline attributes and development-defined history cutoffs. These are overlapping exploratory slices. Negative observed uplift is retained with sample sizes and uncertainty; a negative point estimate alone does not prove harm. The first table shows where models disagree most about contact selection.')
    code("base = R / 'hillstrom/visit/split_42'\ngroups = pd.read_csv(base / 'group_disagreement.csv')\ndisplay(groups.sort_values('mean_pairwise_audience_disagreement', ascending=False).head(10))\nfailure = pd.read_csv(base / 'group_recommended_uplift.csv')\ndisplay(failure[failure.negative_observed].sort_values('observed_increment_per_selected').head(10)[[\n    'model', 'budget', 'group', 'recommended_action', 'selected_n', 'contributing_events',\n    'observed_increment_per_selected', 'bootstrap_low', 'bootstrap_high'\n]])")
    md('## 11. Predictive versus causal targeting\nFernández-Loría and Provost describe a bias–variance tradeoff: response scores may be useful when they contain treatment-benefit information and effect estimates are noisy. We examine shared-fit response/T-learner comparisons, outcome ablations, and response-score deciles. These diagnostics can be consistent with the explanation; they do not identify individual causal truth.')
    code("deciles = pd.read_csv(R / 'hillstrom/visit/split_42/response_deciles.csv')\ndisplay(deciles[deciles.model.eq('response_logistic')].round(5))")
    md('## 12. Preservation and reproducibility\nThe verification compares every originally tracked file with the November 17 commit and reconstructs new point estimates and bootstrap endpoints from saved evidence. Historical results remain intact. GenAI is excluded from the revised research claims, and segmentation remains supporting interpretation.')
    code("verification = json.loads((R / 'verification.json').read_text())\ndisplay(verification)\nassert verification['changed_original_files'] == []\nassert verification.get('complete_revision_matrix') is True\nprint('Original work preserved; revised experiment matrix verified.')")
    md('## What to defend in the presentation\n- Incremental benefit and stable selection are separate requirements.\n- A permutation reference reveals stability that can exist without treatment signal.\n- More visits improve the amount of observed data but do not guarantee a decisive winner.\n- Criteo tests selection reliability, not multi-email choice.\n- Explain the compute limits, coarse null reference, prior EDA, overlapping splits, and sparse spending.\n- Behavioral targeting can manipulate or exclude groups; this study does not establish protected-class fairness.\n\nRead `revision_protocol.md` for exact model definitions, formulas, inference assumptions, and citations.')
    nb=nbf.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'}})
    path=ROOT/'notebooks/Final_Revision_Walkthrough.ipynb'
    path.parent.mkdir(exist_ok=True)
    nbf.write(nb,path)
    print('Created',path,'with',len(cells),'cells')
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--ipc',action='store_true',help='Use local IPC for a runtime without TCP kernel sockets.')
    parser.add_argument('--in-process',action='store_true',help='Execute the Python-only cells with IPython without a kernel socket.')
    args=parser.parse_args()
    path=build()
    if args.execute or args.in_process:
        from nbclient import NotebookClient
        from traitlets.config import Config
        execution_config=Config()
        if args.ipc:
            execution_config.KernelManager.transport='ipc'
        notebook=nbf.read(path,as_version=4)
        if args.in_process:
            count=execute_in_process(notebook)
            method='IPython in-process; kernel socket binding unavailable in this runtime'
        else:
            NotebookClient(notebook,timeout=120,kernel_name='python3',config=execution_config,
                resources={'metadata':{'path':str(ROOT)}}).execute()
            count=sum(cell.cell_type=='code' for cell in notebook.cells)
            method='Jupyter kernel through nbclient'
        notebook.metadata['revision_execution']={'method':method,'executed_code_cells':count}
        nbf.validate(notebook)
        nbf.write(notebook,path)
        save_json(OUTPUT/'notebook_execution.json',dict(method=method,executed_code_cells=count,errors=0))
        print('Executed all notebook cells successfully')
