"""Conditional detection limits and independent, known-truth interval checks."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from common import OUTPUT, config, save_csv, derived_seed
from data import load, split, capped_training


def approximate_power(delta, mean0, variance0, k, e0, e1):
    # Fixed selected population; homogeneous additive mean effect. This is an
    # IPW score calculation, not power for an adaptively selected model winner.
    v0 = (variance0 + mean0**2) * (1/e0 + 1/e1)
    v1 = (variance0 + (mean0 + delta)**2) / e1 + (variance0 + mean0**2) / e0 - delta**2
    threshold = norm.ppf(.975) * np.sqrt(v0 / k)
    sd1 = np.sqrt(max(v1, 1e-15) / k)
    return norm.cdf((delta - threshold) / sd1) + norm.cdf((-delta - threshold) / sd1)


def detection_limits(dataset):
    cfg = config()
    d = load(dataset)
    rows = []
    for seed in cfg['split_seeds']:
        dev, ev = split(d, seed)
        fit = capped_training(d, dev, seed)
        control = d.iloc[fit].loc[lambda x: x.action.eq(0)]
        e = cfg['propensities'][dataset]
        for outcome in cfg[dataset + '_outcomes']:
            y = control[outcome].to_numpy(float)
            mu, var = y.mean(), y.var(ddof=1)
            for budget in cfg['budgets']:
                k = int(len(ev) * budget)
                for a in range(1, len(e)):
                    def power(delta):
                        if outcome != 'spend':
                            # Bernoulli variance changes with the alternative rate.
                            p1 = mu + delta
                            vnull = mu / e[a] + mu / e[0]
                            valt = p1 / e[a] + mu / e[0] - delta**2
                            threshold = norm.ppf(.975) * np.sqrt(vnull / k)
                            sd = np.sqrt(max(valt, 1e-15) / k)
                            return norm.cdf((delta-threshold)/sd) + norm.cdf((-delta-threshold)/sd)
                        return approximate_power(delta, mu, var, k, e[0], e[a])
                    upper = 1-mu if outcome != 'spend' else max(100., 100*mu)
                    delta = brentq(lambda v: power(v)-.8, 0., upper) if power(upper) >= .8 else np.nan
                    rows.append(dict(dataset=dataset, outcome=outcome, split_seed=seed, budget=budget,
                         action=a, evaluation_rows=len(ev), selected_rows=k, control_mean=mu,
                         control_variance=var, minimum_detectable_uplift=delta,
                         minimum_detectable_percentage_points=100*delta if outcome!='spend' else np.nan,
                         expected_selected_control_events=k*e[0]*np.count_nonzero(y)/len(y),
                         method='Normal approximation, two-sided alpha .05, target power .80',
                         limitation='Conditional on homogeneous selected-population moments estimated from development controls; not an empirical model-comparison power claim.'))
    save_csv(OUTPUT / dataset / 'minimum_detectable_uplift.csv', rows)


def wilson(successes, n, alpha=.05):
    p = successes/n
    z = norm.ppf(1-alpha/2)
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-half, center+half


def simulate_binary(n, budget, p0, effect, e0, e1, trials, repeats, seed):
    rng = np.random.default_rng(seed)
    k = int(n*budget)
    events = rng.multinomial(k, [e1*(p0+effect), e0*p0, 1-e1*(p0+effect)-e0*p0], size=trials)
    estimates = (events[:,0]/e1-events[:,1]/e0)/n
    second = (events[:,0]/e1**2+events[:,1]/e0**2)/n
    variance = (second-estimates**2)*n/(n-1)
    radius = np.sqrt(2*variance*np.log(40)/n) + 7*(1/e0+1/e1)*np.log(40)/(3*(n-1))
    lower, upper = np.empty(trials), np.empty(trials)
    # Aggregate bootstrap is exactly the row bootstrap of these IPW scores.
    for j, (plus, minus, _) in enumerate(events):
        counts = rng.multinomial(n, [plus/n, minus/n, 1-(plus+minus)/n], size=repeats)
        values = (counts[:,0]/e1-counts[:,1]/e0)/n
        lower[j], upper[j] = np.quantile(values, [.025,.975])
    truth = effect*k/n
    rows = []
    for method, lo, hi in [('percentile_bootstrap',lower,upper),
                            ('bootstrap_bernstein_envelope', np.minimum(lower, estimates-radius), np.maximum(upper, estimates+radius))]:
        covered = (lo<=truth)&(hi>=truth)
        detected = lo>0
        cl, ch = wilson(covered.sum(),trials)
        dl, dh = wilson(detected.sum(),trials)
        rows.append(dict(n=n,budget=budget,control_rate=p0,effect=effect,e0=e0,e1=e1,method=method,
                         trials=trials,bootstrap_repeats=repeats,coverage=covered.mean(),coverage_low=cl,coverage_high=ch,
                         detection=detected.mean(),detection_low=dl,detection_high=dh,
                         zero_width_rate=np.mean(lo==hi),mean_width=np.mean(hi-lo),bias=estimates.mean()-truth,
                         seed=seed,outcome_type='binary',dgp='Homogeneous selected population, fixed exact-k policy, iid randomized assignments'))
    return rows


def simulate_spend(n,budget,p0,effect,cv,trials,repeats,seed):
    rng = np.random.default_rng(seed)
    k = int(n*budget)
    p1 = p0 + effect/100.
    events = rng.multinomial(k,[p1/3,p0/3,1-p1/3-p0/3],size=trials)
    lo,hi,est = np.empty(trials),np.empty(trials),np.empty(trials)
    for j,(plus,minus,_) in enumerate(events):
        scores = np.r_[3*rng.gamma(1/cv**2,100*cv**2,size=plus),
                       -3*rng.gamma(1/cv**2,100*cv**2,size=minus)]
        est[j] = scores.sum()/n
        if not len(scores):
            lo[j]=hi[j]=0
        else:
            prob = np.r_[np.full(len(scores),1/n),1-len(scores)/n]
            counts = rng.multinomial(n,prob,size=repeats)
            values = counts[:,:-1] @ scores / n
            lo[j],hi[j]=np.quantile(values,[.025,.975])
    truth=effect*k/n
    cover=(lo<=truth)&(hi>=truth)
    cl,ch=wilson(cover.sum(),trials)
    return dict(n=n,budget=budget,control_rate=p0,effect=effect,positive_spend_mean=100.,positive_spend_cv=cv,
                method='percentile_bootstrap',outcome_type='spend',trials=trials,bootstrap_repeats=repeats,
                coverage=cover.mean(),coverage_low=cl,coverage_high=ch,zero_width_rate=np.mean(lo==hi),
                mean_width=np.mean(hi-lo),bias=est.mean()-truth,detection=np.mean(lo>0),seed=seed,
                dgp='Zero-inflated Gamma spending; effect raises purchase probability, fixed positive-spend distribution')


def simulations():
    cfg=config()
    folder=OUTPUT/'simulation'
    folder.mkdir(parents=True,exist_ok=True)
    scenarios=[]
    for dataset,n,e0,e1 in [('hillstrom',12800,1/3,1/3),('criteo',50000,.15,.85)]:
        for b in cfg['budgets']:
            for p in [.001,.005,.04,.10]:
                for effect in [0.,.005,.02]:
                    scenarios.append(dict(kind='binary',dataset=dataset,n=n,budget=b,p0=p,effect=effect,e0=e0,e1=e1))
    for b in [.05,.2]:
        for effect in [0.,.2,1.]:
            for cv in [1.,3.]:
                scenarios.append(dict(kind='spend',dataset='hillstrom',n=12800,budget=b,p0=.005,effect=effect,cv=cv))
    save_csv(folder/'scenarios.csv',scenarios)
    for i,spec in enumerate(scenarios):
        path=folder/f'scenario_{i:03d}.csv'
        if path.exists():
            continue
        seed=derived_seed(cfg['seed'],'interval_simulation',i)
        args={k:v for k,v in spec.items() if k not in ['kind','dataset']}
        args.update(trials=cfg['simulation_trials'],repeats=cfg['bootstrap_repeats'],seed=seed)
        if spec['kind']=='binary':
            rows=simulate_binary(**args)
        else:
            rows=[simulate_spend(**args)]
        save_csv(path,[dict(scenario=i,dataset=spec['dataset'],**r) for r in rows])
        print('Interval simulation',i+1,'/',len(scenarios),flush=True)
    pd.concat([pd.read_csv(folder/f'scenario_{i:03d}.csv') for i in range(len(scenarios))],ignore_index=True).to_csv(folder/'coverage.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['hillstrom','criteo'])
    p.add_argument('--simulate',action='store_true')
    args=p.parse_args()
    if args.dataset:
        detection_limits(args.dataset)
    if args.simulate:
        simulations()
