"""Independent checks for joint horizon inference and matched samples."""
import unittest
import numpy as np
import pandas as pd
from statistical_methods import ols,wald,circular_indices
from joint_horizon_study import bootstrap_wald_statistics,prepare_joint_frame


class JointHorizonTests(unittest.TestCase):
    def test_joint_wald_excludes_intercept(self):
        from scipy.stats import chi2
        rng=np.random.default_rng(82)
        x=rng.normal(size=(100,3));y=5.+x@np.array([.03,.01,-.02])+rng.normal(size=100)*.05
        fit=ols(y,x,12)
        w,pv,df=wald(fit,[1,2,3])
        expected=fit['beta'][1:]@np.linalg.solve(fit['cov'][1:,1:],fit['beta'][1:])
        self.assertAlmostEqual(w,expected,places=10)
        self.assertAlmostEqual(pv,chi2.sf(expected,3),places=12)
        self.assertEqual(df,3)

    def test_studentized_multivariate_bootstrap_matches_statsmodels(self):
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_hac
        rng=np.random.default_rng(53)
        x=rng.normal(size=(100,3));x[:,1]+=.8*x[:,0]
        y=.01+x@np.array([.03,.01,-.02])+rng.normal(size=100)*.05
        design=sm.add_constant(x)
        observed=sm.OLS(y,design).fit().params[1:]
        ix=circular_indices(100,reps=31,block=24,seed=72)
        actual=bootstrap_wald_statistics(x,y,ix,observed,chunk=7)
        expected=[]
        for select in ix:
            fit=sm.OLS(y[select],design[select]).fit()
            cov=cov_hac(fit,nlags=12,use_correction=False)[1:,1:]
            diff=fit.params[1:]-observed
            expected.append([diff@np.linalg.solve(cov,diff),diff[-1]**2/cov[-1,-1]])
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-10)

    def test_twelve_month_complete_outcomes_and_future_invariance(self):
        dates=pd.date_range('2008-01-31',periods=228,freq='ME')
        raw=pd.DataFrame({'signal_date':dates,'price':100*np.exp(np.arange(len(dates))*.002),
                          'rf':.002,'momentum':.1,'policy':.02},index=dates)
        prior=pd.DataFrame({'iv_log':-1.5,'rv_log':-1.7,'gvz_date':dates-pd.Timedelta(days=1),
                            'rv_date':dates-pd.Timedelta(days=1)},index=dates)
        a=prepare_joint_frame(raw,prior)
        self.assertEqual(a.index[-1].to_period('M'),pd.Period('2024-10','M'))
        self.assertTrue((pd.to_datetime(a.end12)<=pd.Timestamp('2025-10-31')).all())
        changed=raw.copy();changed.loc['2025-11-01':,'price']*=10
        pd.testing.assert_frame_equal(a,prepare_joint_frame(changed,prior))

    def test_nonoverlap_joint_phases_and_family_size(self):
        count=0
        for h in [3,6,12]:
            for phase in range(h):
                signals=np.arange(phase,195,h)
                self.assertTrue((signals[1:]>=signals[:-1]+h).all())
                count+=4
        self.assertEqual(count,84)


if __name__=='__main__':unittest.main()
