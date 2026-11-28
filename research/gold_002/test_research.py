"""Independent numerical checks and information-boundary tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from statistical_methods import ols,holm,equivalence
from data_audit import cpi_inputs,reserve_inputs,make_frame,legacy

class ResearchTests(unittest.TestCase):
    def test_forecasts_are_invariant_to_future_outcomes(self):
        from forecast_study import expanding_forecasts
        from individual_study import sample_frames
        f=sample_frames()['gld'].iloc[:124].copy()
        base,_=expanding_forecasts(f)
        changed=f.copy()
        changed.loc[changed.index[121]:,'target']+=5
        other,_=expanding_forecasts(changed)
        fields=['historical_mean','equal_combination','joint_ols','ridge','training_selected','ridge_lambda']
        np.testing.assert_allclose(base.iloc[:2][fields].to_numpy(dtype=float),other.iloc[:2][fields].to_numpy(dtype=float))
        self.assertTrue((pd.to_datetime(base.last_training_outcome)<=pd.to_datetime(base.signal_date)).all())

    def test_ridge_matches_independent_closed_form(self):
        from forecast_study import predict_ridge
        rng=np.random.default_rng(17)
        x=rng.normal(size=(100,5));y=rng.normal(size=100);new=rng.normal(size=5)
        z=(x-x.mean(0))/x.std(0,ddof=1)
        design=np.column_stack([np.ones(100),z])
        penalty=np.diag([0,10,10,10,10,10])
        beta=np.linalg.solve(design.T@design+penalty,design.T@y)
        expected=np.r_[1,(new-x.mean(0))/x.std(0,ddof=1)]@beta
        self.assertAlmostEqual(predict_ridge(x,y,new,10),expected,places=12)

    def test_hac_matches_independent_library(self):
        import statsmodels.api as sm
        rng=np.random.default_rng(7)
        x=rng.normal(size=(180,3));u=rng.normal(size=180)*(1+abs(x[:,0]))
        y=.2+x@np.array([.1,.3,-.5])+u
        ours=ols(y,x,6)
        other=sm.OLS(y,sm.add_constant(x)).fit(cov_type='HAC',cov_kwds={'maxlags':6,'use_correction':False})
        np.testing.assert_allclose(ours['beta'],other.params,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(ours['cov'],other.cov_params(),rtol=1e-9,atol=1e-12)

    def test_holm_matches_independent_library(self):
        from statsmodels.stats.multitest import multipletests
        p=np.array([.001,.02,.07,.5,.05])
        np.testing.assert_allclose(holm(p),multipletests(p,method='holm')[1])

    def test_equivalence_is_not_non_significance(self):
        self.assertGreater(equivalence(0,.01,.001)['p_tost'],.05)
        self.assertLess(equivalence(0,.0001,.001)['p_tost'],.05)
        self.assertGreater(equivalence(.003,.0001,.001)['p_tost'],.05)

    def test_cpi_delayed_release_and_missing_month(self):
        c=cpi_inputs()
        self.assertEqual(c.loc[pd.Period('1995-12'),'release'],pd.Timestamp('1996-02-01'))
        self.assertTrue(pd.isna(c.loc[pd.Period('2025-10'),'cpi']))
        self.assertTrue(pd.isna(c.loc[pd.Period('2025-10'),'release']))

    def test_reserve_sample_never_fills_future(self):
        r=reserve_inputs()
        self.assertEqual(str(r.index.max()),'2025-06')
        self.assertNotIn(pd.Period('2025-07'),r.index)
        self.assertAlmostEqual(r.tonnes.iloc[-1]/r.million_fine_troy_ounces.iloc[-1],31.1034768)

    def test_feature_prefix_invariance(self):
        inputs,_=legacy.load_inputs()
        price=inputs['gold']
        full=make_frame(price,inputs)
        shortened=make_frame(price.loc[:'2018-12-31'],{**inputs,'dgs2':inputs['dgs2'].loc[:'2018-12-31'],'dff':inputs['dff'].loc[:'2018-12-31']})
        fields=['momentum','volatility','policy','reserves','inflation','M','F']
        np.testing.assert_allclose(full.loc[shortened.index,fields].to_numpy(dtype=float),shortened[fields].to_numpy(dtype=float),equal_nan=True)

if __name__=='__main__':unittest.main(verbosity=2)
