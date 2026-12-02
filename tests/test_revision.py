"""Numerical checks of causal estimands and edge cases in the additive revision."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/revision'))
from metrics import (policy, increment_coefficient, curve_weights, bootstrap,
                     bernstein_interval, holm, score_columns)
from models import transformed_target, dr_target, preprocessor, fit_all
from stability import stability_rows, summarize_pairs, compare_null


class RevisionTests(unittest.TestCase):
    def test_one_shared_budget_and_negative_score_filter(self):
        s = np.array([[.1, .2], [.4, .1], [-.1, -.2], [.3, .7]])
        pi = policy(s, .5)
        self.assertEqual(np.count_nonzero(pi), 2)
        self.assertEqual(pi.tolist(), [0, 1, 0, 2])
        self.assertEqual(np.count_nonzero(policy(s, 1)), 3)

    def test_binary_and_three_action_ipw_known_effects(self):
        # Exact allocation: action means .1, .3, .2; send action 1 to everyone.
        a = np.repeat([0, 1, 2], 100)
        y = np.r_[np.r_[np.ones(10), np.zeros(90)],
                  np.r_[np.ones(30), np.zeros(70)],
                  np.r_[np.ones(20), np.zeros(80)]]
        self.assertAlmostEqual(np.mean(increment_coefficient(a, np.ones(300), [1/3]*3) * y), .2)
        a = np.r_[np.zeros(100), np.ones(400)].astype(int)
        y = np.r_[np.ones(10), np.zeros(90), np.ones(120), np.zeros(280)]
        self.assertAlmostEqual(np.mean(increment_coefficient(a, np.ones(500), [.2,.8]) * y), .2)

    def test_transformed_target_handles_unequal_assignment_and_spend(self):
        a = np.r_[np.zeros(100), np.ones(400)]
        y = np.where(a == 0, 2., 5.)
        self.assertAlmostEqual(transformed_target(a, y, .8).mean(), 3.)

    def test_dr_correct_propensity_recovers_effect_with_wrong_regression(self):
        a = np.repeat(np.arange(3), 100)
        y = np.choose(a, [1., 3., 4.])
        mu = np.zeros((300, 3)) + 7
        np.testing.assert_allclose(dr_target(a, y, mu, np.full(3, 1/3)).mean(0), [2, 3])

    def test_auc_matches_explicit_trapezoidal_integration(self):
        score = np.array([3., -2., 4., 1.])
        order = np.array([2, 0, 3, 1])
        gain = np.r_[0., np.cumsum(score[order]) / 4]
        self.assertAlmostEqual(np.mean(curve_weights(order) * score), np.trapezoid(gain, np.arange(5)/4))

    def test_zero_event_bootstrap_is_flagged_by_nonzero_sensitivity_interval(self):
        s = np.zeros(1000)
        self.assertTrue(np.all(bootstrap(s, 100, 4) == 0))
        lo, hi = bernstein_interval(s, 6)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_bootstrap_pairing_and_zero_row_aggregation(self):
        s = np.r_[np.zeros(90), np.ones(10)]
        b = bootstrap(np.column_stack([s, 2*s]), 2000, 42)
        np.testing.assert_array_equal(b[:, 1], 2*b[:, 0])
        self.assertAlmostEqual(b[:, 0].mean(), .1, delta=.003)
        self.assertAlmostEqual(b[:, 0].var(), .1*.9/100, delta=.0001)

    def test_holm_correction_is_monotone_and_valid(self):
        np.testing.assert_allclose(holm([.01,.04,.03]), [.03,.06,.06])

    def test_stability_distinguishes_audience_and_email_choice(self):
        a = np.array([[.8,.1],[.7,.1],[.2,.1],[.1,.1]])
        b = a[:, ::-1]
        pairs = stability_rows([{'m':a},{'m':b}], [.5], 3)
        self.assertEqual(pairs.loc[pairs.metric.eq('top_k_overlap'), 'value'].iloc[0], 1.)
        self.assertEqual(pairs.loc[pairs.metric.eq('email_agreement'), 'value'].iloc[0], 0.)

    def test_binary_stability_does_not_claim_email_agreement(self):
        a = np.arange(10).reshape(-1,1)
        rows = stability_rows([{'m':a},{'m':a}], [.2], 2)
        self.assertNotIn('email_agreement', rows.metric.tolist())

    def test_null_reference_and_constant_rank(self):
        a = np.ones((10,1))
        obs = summarize_pairs(stability_rows([{'m':a},{'m':a}], [.2], 2))
        result = compare_null(obs, pd.concat([obs,obs]))
        self.assertTrue(result.loc[result.metric.eq('spearman'), 'mean'].isna().all())
        self.assertEqual(result.loc[result.metric.eq('top_k_overlap'), 'permutation_upper_tail'].iloc[0], 1.)

    def test_criteo_exposure_cannot_enter_features(self):
        d = pd.DataFrame({f'f{i}': [i, i+1, i+2] for i in range(12)})
        d['exposure'], d['visit'], d['treatment'] = 9, 9, 9
        p = preprocessor('criteo')
        self.assertEqual(p.fit_transform(d).shape, (3,12))
        d[['exposure','visit','treatment']] = -999
        np.testing.assert_array_equal(p.transform(d), p.transform(d.drop(columns=['exposure','visit','treatment'])))

    def test_combined_policy_metrics_support_two_actions_and_continuous_outcome(self):
        pred = {'t_tree':np.array([[1.],[2.],[-1.],[3.]])}
        s, meta, policies = score_columns(pred, np.array([0,1,0,1]), np.array([1.,4.,2.,6.]),
                                         np.array([.5,.5]), [.5])
        self.assertTrue(np.isfinite(s).all())
        self.assertEqual(np.count_nonzero(policies['t_tree'][.5]),2)

    def test_learners_recover_opposite_effects_in_unequal_randomized_trial(self):
        # Known truth, independent training/evaluation customers, 85/15 allocation.
        rng=np.random.default_rng(913)
        n=12000
        x=rng.integers(0,2,n)
        a=rng.binomial(1,.85,n)
        probability=np.where(a==0,.10,np.where(x==1,.35,.02))
        d=pd.DataFrame({f'f{i}':rng.normal(size=n) for i in range(12)})
        d['f0']=x
        d['action']=a
        d['visit']=rng.binomial(1,probability)
        d['source_row']=np.arange(n)
        evaluation=d.iloc[:1000].copy()
        evaluation['source_row']+=n
        estimates=fit_all(d.iloc[1000:],evaluation,'criteo','visit',913)
        for name in ['t_logistic','t_tree','s_learner','class_transformation','dr_learner','causal_forest','ensemble']:
            with self.subTest(model=name):
                positive=estimates[name][evaluation.f0.eq(1),0].mean()
                negative=estimates[name][evaluation.f0.eq(0),0].mean()
                self.assertGreater(positive,.12)
                self.assertLess(negative,.03)
                self.assertGreater(positive-negative,.15)


if __name__ == '__main__':
    unittest.main()
