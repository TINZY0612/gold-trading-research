"""Information boundaries and independent episode accounting checks."""
import unittest
import numpy as np
import pandas as pd
from monitoring_study import daily_signals, monitor_dates, state_changes, episodes, weights, legacy


class MonitoringTests(unittest.TestCase):
    def test_future_prices_and_rates_do_not_change_prior_signals(self):
        dates = pd.bdate_range('2000-01-03', periods=1100)
        price = pd.Series(100*np.exp(np.arange(len(dates))*.0004+.02*np.sin(np.arange(len(dates))/13)), index=dates)
        inputs = dict(dgs2=pd.Series(3., index=dates), dff=pd.Series(4., index=dates))
        first = daily_signals(price, inputs)
        cutoff = dates[850]
        changed = price.copy()
        changed.loc[changed.index > cutoff] *= 20
        rates = {k:v.copy() for k,v in inputs.items()}
        for x in rates.values():
            x.loc[x.index > cutoff] += 10
        second = daily_signals(changed, rates)
        pd.testing.assert_frame_equal(first.loc[:cutoff], second.loc[:cutoff])

    def test_quarterly_calendar_and_common_initialisation(self):
        index = pd.bdate_range('2019-12-31', '2020-12-31')
        frame = pd.DataFrame(index=index)
        dates = monitor_dates(frame, 'quarterly', index[0], index[-1])
        self.assertEqual(dates[0], index[0])
        self.assertEqual(list(dates[1:].month), [3,6,9])
        self.assertTrue(all(dates[1:] > index[0]))
        semiannual = monitor_dates(frame, 'semiannual', index[0], index[-1])
        self.assertEqual(list(semiannual[1:].month), [6])

    def test_individual_sign_changes_survive_unchanged_average(self):
        dates = pd.bdate_range('2020-01-01', periods=3)
        frame = pd.DataFrame({'I6':[1,0,0], 'I12':[0,1,1], 'F':[0,0,0]}, index=dates)
        self.assertEqual(state_changes(frame, dates, 'momentum_vol').tolist(), [True,True,False])

    def test_episode_compounding_includes_cash_and_boundary_costs(self):
        dates = pd.bdate_range('2019-12-31', '2020-05-29')
        price = pd.Series(100*np.exp(np.arange(len(dates))*.001), index=dates)
        active = (dates < pd.Timestamp('2020-03-01')).astype(int)
        frame = pd.DataFrame({'I6':active, 'I12':active, 'F':0, 'vol':.20}, index=dates)
        frame['M'] = (frame.I6+frame.I12)/2
        monitored = monitor_dates(frame, 'monthly', dates[0], dates[-1])
        selected = monitored[state_changes(frame, monitored, 'momentum_vol').to_numpy()]
        rf = pd.Series(.001, index=pd.period_range('2019-12','2020-05',freq='M'))
        run = legacy.simulate(price, rf, weights(frame.loc[selected], 'momentum_vol'),
                              pd.Series(selected,index=selected), '2020-01-01','2020-05-31',cost_bps=20)
        e = episodes(run, frame, monitored, 'momentum_vol', rf)
        self.assertEqual(len(e), 2)
        self.assertEqual(e.initial_target.eq(0).sum(), 1)
        self.assertAlmostEqual(np.prod(1+e.net_return), run.daily.nav.iloc[-1], places=12)
        self.assertEqual(e.sessions.sum(), len(run.daily)-1)
        change = run.trades.loc[run.trades.signal_date.notna()].iloc[1]
        self.assertAlmostEqual(e.net_return.iloc[0], change.nav_before-1, places=12)
        self.assertAlmostEqual(e.net_return.iloc[1], run.daily.nav.iloc[-1]/change.nav_before-1, places=12)


if __name__ == '__main__':
    unittest.main()
