"""Independent checks of compounded targets and overlapping-return inference."""
import unittest
import numpy as np
import pandas as pd
from horizon_study import forward_targets, matched_frame, boot_slopes
from statistical_methods import circular_indices


class HorizonTests(unittest.TestCase):
    def test_gold_and_cash_are_compounded_separately(self):
        dates=pd.date_range('2020-01-31',periods=4,freq='ME')
        raw=pd.DataFrame({'price':[100.,110.,99.,108.9],'rf':[.01,.02,.03,.04],
                          'signal_date':dates},index=dates)
        target=forward_targets(raw,[1,3])
        expected=108.9/100-1-((1.02*1.03*1.04)-1)
        self.assertAlmostEqual(target.y3.iloc[0],expected,places=13)
        self.assertAlmostEqual(target.y1.iloc[0],.08,places=13)
        wrong=(1+.10-.02)*(1-.10-.03)*(1+.10-.04)-1
        self.assertNotAlmostEqual(target.y3.iloc[0],wrong,places=8)
        self.assertTrue(target.y3.iloc[1:].isna().all())

    def test_values_after_cutoff_do_not_change_matched_sample(self):
        dates=pd.date_range('1990-01-31',periods=240,freq='ME')
        raw=pd.DataFrame({'price':100*np.exp(np.arange(240)*.001),'rf':.002,
                          'signal_date':dates},index=dates)
        for i,name in enumerate(['momentum','volatility','policy','reserves','inflation']):
            raw[name]=np.sin(np.arange(240)/(i+3))
        a=matched_frame(raw,'1994-02','2005-12')
        changed=raw.copy()
        changed.loc[changed.index>'2005-12-31','price']*=100
        changed.loc[changed.index>'2005-12-31','rf']=.5
        b=matched_frame(changed,'1994-02','2005-12')
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.index[-1].to_period('M'),pd.Period('2005-06','M'))

    def test_studentized_bootstrap_matches_statsmodels(self):
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_hac
        rng=np.random.default_rng(32)
        x=rng.normal(size=100)
        y=.02+.01*x+rng.normal(size=100)*.03
        fit=sm.OLS(y,sm.add_constant(x)).fit()
        beta=fit.params[1]
        se=np.sqrt(cov_hac(fit,nlags=12,use_correction=False)[1,1])
        index=circular_indices(len(x),reps=31,block=24,seed=8)
        actual=boot_slopes(x,y,index,beta,se)
        ts=[]
        for ix in index:
            model=sm.OLS(y[ix],sm.add_constant(x[ix])).fit()
            std=np.sqrt(cov_hac(model,nlags=12,use_correction=False)[1,1])
            ts.append((model.params[1]-beta)/std)
        expected=(1+np.count_nonzero(np.abs(ts)>=abs(beta/se)))/32
        self.assertAlmostEqual(actual['p_boot'],expected,places=12)
        self.assertAlmostEqual(actual['ci95_boot_low'],beta-np.quantile(ts,.975)*se,places=12)
        self.assertAlmostEqual(actual['ci95_boot_high'],beta-np.quantile(ts,.025)*se,places=12)

    def test_every_phase_has_disjoint_forward_intervals(self):
        dates=pd.period_range('1994-02',periods=375,freq='M')
        for h in [1,3,6]:
            for phase in range(h):
                signal=dates[phase::h]
                end=signal+h
                self.assertTrue((signal[1:].asi8>=end[:-1].asi8).all())


if __name__=='__main__':unittest.main()
