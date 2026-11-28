"""Independent tests of the implied volatility extension."""
import unittest
import numpy as np
import pandas as pd
from acquire_gvz import parse_gvz_html
from implied_volatility_study import lag_gvz, prepare_frame, bootstrap_partial
from statistical_methods import circular_indices


class ImpliedVolatilityTests(unittest.TestCase):
    def test_complete_fred_table_parser_and_conflicts(self):
        html='<table><tr><th>DATE</th><th>VALUE</th></tr><tr><td>2019-05-28</td><td>10.23</td></tr></table>'
        html+='<!-- #2019-05-29|  8.89 #2019-05-30|  9.30 #2019-05-31| . -->'
        result=parse_gvz_html(html)
        self.assertEqual(len(result),4)
        np.testing.assert_allclose(result.gvz.iloc[:3],[10.23,8.89,9.30])
        self.assertTrue(pd.isna(result.gvz.iloc[3]))
        with self.assertRaises(ValueError):
            parse_gvz_html(html+'<!-- #2019-05-28|11.00 -->')

    def test_only_strictly_prior_nonstale_quotes_are_used(self):
        dates=pd.to_datetime(['2020-01-31','2020-02-28','2020-03-31'])
        raw=pd.DataFrame({'signal_date':dates},index=dates)
        gvz=pd.Series([12.,99.,15.],index=pd.to_datetime(['2020-01-30','2020-01-31','2020-02-20']))
        result=lag_gvz(raw,gvz)
        self.assertEqual(result.gvz.iloc[0],12.)
        self.assertTrue(result.gvz.iloc[1:].isna().all())

    def test_conditional_bootstrap_matches_statsmodels(self):
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_hac
        rng=np.random.default_rng(63)
        x=rng.normal(size=100);rv=.8*x+rng.normal(size=100)*.4
        y=.02+.01*x+.02*rv+rng.normal(size=100)*.03
        design=sm.add_constant(np.column_stack([x,rv]))
        fit=sm.OLS(y,design).fit();beta=fit.params[1]
        se=np.sqrt(cov_hac(fit,nlags=12,use_correction=False)[1,1])
        index=circular_indices(len(x),reps=31,block=24,seed=19)
        actual=bootstrap_partial(x,rv,y,index,beta,se)
        statistics=[]
        for ix in index:
            model=sm.OLS(y[ix],design[ix]).fit()
            standard=np.sqrt(cov_hac(model,nlags=12,use_correction=False)[1,1])
            statistics.append((model.params[1]-beta)/standard)
        expected=(1+np.count_nonzero(np.abs(statistics)>=abs(beta/se)))/32
        self.assertAlmostEqual(actual['p_boot'],expected,places=12)
        self.assertAlmostEqual(actual['ci95_boot_low'],beta-np.quantile(statistics,.975)*se,places=12)
        self.assertAlmostEqual(actual['ci95_boot_high'],beta-np.quantile(statistics,.025)*se,places=12)

    def test_live_launch_cutoff_and_future_invariance(self):
        dates=pd.date_range('2008-01-31',periods=228,freq='ME')
        raw=pd.DataFrame({'signal_date':dates,'price':100*np.exp(np.arange(228)*.001),'rf':.002},index=dates)
        daily=pd.date_range('2008-01-01','2026-12-31',freq='B')
        gvz=pd.Series(20.+np.sin(np.arange(len(daily))/20),index=daily)
        rv=pd.Series(.16,index=daily)
        a=prepare_frame(raw,gvz,rv)
        self.assertEqual(a.index[0].to_period('M'),pd.Period('2008-08','M'))
        self.assertEqual(a.index[-1].to_period('M'),pd.Period('2025-04','M'))
        self.assertTrue((a.gvz_date>=pd.Timestamp('2008-08-01')).all())
        changed=raw.copy();changed.loc[changed.index>'2025-10-31','price']*=100
        future=gvz.copy();future.loc['2025-11-01':]*=4
        pd.testing.assert_frame_equal(a,prepare_frame(changed,future,rv))


if __name__=='__main__':unittest.main()
