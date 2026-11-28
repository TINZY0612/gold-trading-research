"""Checks for tenor quote timing, dated outcomes and cash accounting."""
import unittest
import numpy as np
import pandas as pd
from tenor_horizon_study import daily_cash_index,dated_target,prepare_frame


def fixture():
    dates=pd.bdate_range('2007-01-01','2026-12-31')
    price=pd.Series(100*np.exp(np.arange(len(dates))*.0001),index=dates)
    raw=pd.DataFrame({'price':price.resample('ME').last(),
                      'signal_date':pd.Series(dates,index=dates).resample('ME').last()})
    raw['rf']=.002
    tenors=pd.DataFrame({'iv3':.15+np.arange(len(dates))*.000001,
                         'iv6':.16+np.arange(len(dates))*.000001},index=dates)
    return price,raw,tenors


class TenorHorizonTests(unittest.TestCase):
    def test_daily_cash_reconciles_every_full_month(self):
        dates=pd.bdate_range('2020-01-01','2020-08-31')
        price=pd.Series(100.,index=dates)
        rf=pd.Series([-.001,.001,.002,.003,0.,.005,.004,.003],index=pd.period_range('2020-01',periods=8,freq='M'))
        cash=daily_cash_index(price,rf).resample('ME').last()
        np.testing.assert_allclose(cash.pct_change().iloc[1:],rf.iloc[1:],atol=1e-14)

    def test_weekend_endpoints_and_unobserved_future_are_rejected(self):
        dates=pd.to_datetime(['2025-10-29','2025-10-30','2025-10-31'])
        price=pd.Series([100.,105.,110.],index=dates)
        cash=pd.Series([1.,1.001,1.002],index=dates)
        # A one-day gap must not allow an unobserved November target.
        self.assertIsNone(dated_target(price,cash,dates[0],pd.Timestamp('2025-11-01')))
        week=pd.to_datetime(['2021-02-25','2021-02-26'])
        p=pd.Series([100.,110.],index=week);c=pd.Series([1.,1.01],index=week)
        result=dated_target(p,c,week[0],pd.Timestamp('2021-02-28'))
        self.assertEqual(result['end'],week[1])
        self.assertEqual(result['endpoint_gap_days'],2)
        self.assertAlmostEqual(result['excess'],.09,places=12)

    def test_strict_prior_and_excluded_quotes(self):
        price,raw,tenors=fixture()
        signal=pd.Timestamp('2021-12-31')
        tenors.loc[signal,['iv3','iv6']]=9.
        tenors.loc['2021-12-30',['iv3','iv6']]=np.nan
        frame=prepare_frame(raw,price,tenors)
        row=frame.loc['2021-12-31']
        self.assertEqual(row.quote_date,pd.Timestamp('2021-12-29'))
        self.assertLess(row.iv3,1)
        self.assertTrue((frame.quote_date<frame.signal_date).all())

    def test_calendar_month_endpoint_differs_from_month_end_and_no_future_leak(self):
        price,raw,tenors=fixture()
        a=prepare_frame(raw,price,tenors)
        row=a.loc['2021-01-31']
        self.assertEqual(row.signal_date,pd.Timestamp('2021-01-29'))
        self.assertEqual(row.scheduled_calendar_date_3,pd.Timestamp('2021-04-29'))
        self.assertEqual(row.end_month_end_3,pd.Timestamp('2021-04-30'))
        self.assertNotAlmostEqual(row.excess_calendar_date_3,row.excess_month_end_3,places=10)
        changed=price.copy();changed.loc['2025-11-01':]*=10
        future=raw.copy();future.loc['2025-11-01':,'price']*=10
        pd.testing.assert_frame_equal(a,prepare_frame(future,changed,tenors))


if __name__=='__main__':unittest.main()
