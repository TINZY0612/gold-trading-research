"""Independent reconciliation of saved monitoring ledgers and episode exports."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'analysis'


def main():
    summary = pd.read_csv(OUT/'monitoring_summary.csv')
    episodes = pd.read_csv(OUT/'signal_episodes.csv')
    stats = pd.read_csv(OUT/'episode_statistics.csv')
    intervals = pd.read_csv(OUT/'monitoring_intervals.csv')
    plan = json.loads((ROOT/'monitoring_addendum.json').read_text())
    receipt = json.loads((OUT/'monitoring_receipt.json').read_text())
    assert len(summary) == 318 and len(stats) == 96 and len(intervals) == 16
    assert len(episodes) == 5728
    keys = ['sample','frequency','mode','strategy']
    assert not summary[keys+['cost_bps']].duplicated().any()
    for _, group in summary.groupby(keys, sort=False):
        ordered = group.set_index('cost_bps').loc[[0,5,20]]
        assert np.all(np.diff(ordered.final_wealth) <= 1e-11)
    rf, _ = legacy.load_rf()
    ledgers = 0
    for _, row in summary.loc[(summary.cost_bps == 5)&(summary.strategy != 'buy_hold')].iterrows():
        name = '_'.join(str(row[k]) for k in keys)
        ledger = pd.read_csv(OUT/f'monitoring_ledger_{name}.csv', index_col=0, parse_dates=True)
        nav = ledger.nav.resample('ME').last()
        monthly = nav.pct_change().iloc[1:]
        monthly.iloc[0] = nav.iloc[1]-1
        excess = monthly.to_numpy()-rf.reindex(monthly.index.to_period('M')).to_numpy()
        np.testing.assert_allclose(row.sharpe, np.sqrt(12)*excess.mean()/excess.std(ddof=1), atol=1e-10)
        np.testing.assert_allclose(row.cagr, np.expm1(np.log1p(monthly).mean()*12), atol=1e-11)
        np.testing.assert_allclose(row.final_wealth, ledger.nav.iloc[-1], atol=1e-11)
        trades = pd.read_csv(OUT/f'monitoring_trades_{name}.csv')
        actual = trades.loc[trades.signal_date.notna()]
        assert (pd.to_datetime(actual.execution_date) > pd.to_datetime(actual.signal_date)).all()
        np.testing.assert_allclose(trades.nav_before*(1-trades.cost), trades.nav_after, atol=1e-10)
        if row.strategy != 'vol_only':
            group = episodes
            aggregate = stats
            for key in keys:
                group = group.loc[group[key] == row[key]]
                aggregate = aggregate.loc[aggregate[key] == row[key]]
            group = group.sort_values('episode')
            assert len(aggregate) == 1
            np.testing.assert_allclose((1+group.net_return).prod(), row.final_wealth, atol=1e-10)
            assert group.sessions.sum() == len(ledger)-1
            assert group.start.iloc[1:].tolist() == group.end.iloc[:-1].tolist()
            complete_active = group.loc[~group.first_truncated & ~group.final_forced & (group.initial_target > 0)]
            a = aggregate.iloc[0]
            assert a.completed_active_episodes == len(complete_active)
            np.testing.assert_allclose(a.completed_active_mean_return, complete_active.net_return.mean(), atol=1e-12)
            np.testing.assert_allclose(a.completed_active_excess_win_rate, (complete_active.excess_return > 0).mean(), atol=1e-12)
        ledgers += 1
    assert ledgers == 104
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest() == plan['original_protocol_sha256']
    assert hashlib.sha256((ROOT/'monitoring_study.py').read_bytes()).hexdigest() == receipt['code_sha256']
    assert hashlib.sha256((ROOT/'monitoring_addendum.json').read_bytes()).hexdigest() == receipt['addendum_sha256']
    result = dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  all_checks_passed=True, ledger_count=ledgers, monitoring_cases=len(summary),
                  episode_rows=len(episodes), aggregate_episode_groups=len(stats),
                  cost_ordering_verified=True, original_protocol_unchanged=True,
                  independent_monthly_sharpe_reconciliation=True,
                  all_episode_compounding_and_durations_reconciled=True,
                  all_sixteen_descriptive_sharpe_intervals_include_zero=bool(((intervals.delta_sharpe_ci95_low<=0)&(intervals.delta_sharpe_ci95_high>=0)).all()))
    (OUT/'monitoring_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
