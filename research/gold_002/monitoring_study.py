"""Retrospective monitoring and signal episode extension requested after version 1.

The original protocol, estimates and return paths remain unchanged. This module
uses calendar lookbacks consistently across the new monitoring frequencies.
"""
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
from data_audit import legacy, licensed_series, RAW
from trading_study import performance_intervals

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
RULES = ['momentum_constant', 'policy_constant', 'blend_constant',
         'vol_only', 'momentum_vol', 'policy_vol', 'video_rule']
FREQUENCIES = ['daily', 'monthly', 'quarterly', 'semiannual']
LABELS = dict(daily='Daily', monthly='Monthly', quarterly='Quarterly', semiannual='Six monthly')


def daily_signals(price, inputs):
    """Every value uses observations at or before its date, never a future price."""
    index = price.index
    treasury = pd.read_csv(RAW/'fed_treasury_daily.csv', skiprows=5, index_col=0, parse_dates=True)
    y3 = pd.to_numeric(treasury['RIFLGFCM03_N.B'], errors='coerce').dropna()/100
    prior = index-pd.offsets.BDay(1)
    quotes = y3.reindex(prior, method='ffill').to_numpy()
    days = index.to_series().diff().dt.days.fillna(0).to_numpy()
    carry = pd.Series(np.power(1+quotes, days/365.25), index=index).cumprod()
    frame = pd.DataFrame(index=index)
    for h in (6, 12):
        anchors = index-pd.DateOffset(months=h)
        positions = index.get_indexer(anchors, method='ffill')
        valid = positions >= 0
        r = np.full(len(index), np.nan)
        p = positions[valid]
        r[valid] = (price.to_numpy()[valid]/price.to_numpy()[p]-1
                    -(carry.to_numpy()[valid]/carry.to_numpy()[p]-1))
        frame[f'momentum_{h}'] = r
        frame[f'I{h}'] = (frame[f'momentum_{h}'] > 0).astype(int)
    frame['M'] = (frame.I6+frame.I12)/2
    spread = (inputs['dgs2']-inputs['dff'].reindex(inputs['dgs2'].index, method='ffill')).rolling(20, min_periods=20).mean()/100
    frame['policy'] = -spread.reindex(prior, method='ffill').to_numpy()
    frame['F'] = (frame.policy > 0).astype(int)
    frame['vol'] = price.pct_change().ewm(com=60, adjust=False, min_periods=63).std(bias=False)*np.sqrt(252)
    return frame.dropna(subset=['momentum_6', 'momentum_12', 'policy', 'vol'])


def monitor_dates(frame, frequency, base, end):
    available = frame.loc[base:end].index
    assert base in available
    if frequency == 'daily':
        chosen = available
    else:
        month_ends = frame.index.to_series().groupby(frame.index.to_period('M')).last()
        chosen = pd.DatetimeIndex(month_ends.to_numpy())
        if frequency == 'quarterly':
            chosen = chosen[chosen.month.isin([3, 6, 9, 12])]
        elif frequency == 'semiannual':
            chosen = chosen[chosen.month.isin([6, 12])]
        chosen = chosen[(chosen > base) & (chosen < end)]
        chosen = pd.DatetimeIndex([base]).append(chosen)
    return chosen[(chosen >= base) & (chosen < end)]


def state_columns(rule):
    if rule.startswith('momentum'):
        return ['I6', 'I12']
    if rule.startswith('policy'):
        return ['F']
    if rule.startswith('blend') or rule == 'video_rule':
        return ['I6', 'I12', 'F']
    return []


def state_changes(frame, dates, rule):
    columns = state_columns(rule)
    if not columns:
        return pd.Series(False, index=dates)
    x = frame.loc[dates, columns]
    return x.ne(x.shift()).any(axis=1)


def weights(frame, rule, budget=.16):
    v = budget/frame.vol
    values = dict(momentum_constant=frame.M, policy_constant=frame.F,
                  blend_constant=(frame.M+frame.F)/2, vol_only=v,
                  momentum_vol=frame.M*v, policy_vol=frame.F*v,
                  video_rule=(frame.M+frame.F)/2*v)
    return values[rule].clip(0, 1)


def daily_metrics(run, rf):
    returns = run.daily.nav.pct_change().iloc[1:]
    periods = returns.index.to_period('M')
    counts = pd.Series(periods).value_counts()
    cash = np.power(1+rf.reindex(periods).to_numpy(), 1/counts.reindex(periods).to_numpy())-1
    excess = returns.to_numpy()-cash
    sd = excess.std(ddof=1)
    return dict(daily_sharpe=float(np.sqrt(252)*excess.mean()/sd) if sd > 1e-12 else np.nan,
                daily_annual_vol=float(returns.std(ddof=1)*np.sqrt(252)), daily_sessions=len(returns))


def episodes(run, frame, monitored, rule, rf):
    """Non-overlapping NAV episodes, including cash and forced endpoint states.

    A change boundary is marked just before its rebalance. The new transaction
    cost belongs to the new episode. The first episode includes initial cash
    accrual before entry, and the final episode includes liquidation costs.
    """
    changes = state_changes(frame, monitored, rule)
    signal_dates = monitored[changes.to_numpy()]
    dates = run.daily.index
    events = []
    for signal in signal_dates:
        position = dates.searchsorted(signal, side='right')
        if position < len(dates):
            events.append((dates[position], signal))
    assert events
    trades = run.trades.loc[run.trades.signal_date.notna()].set_index('execution_date')
    events = [x for x in events if x[0] < dates[-1]]
    boundaries = [dates[0]]+[x[0] for x in events[1:]]+[dates[-1]]
    signals = [events[0][1]]+[x[1] for x in events[1:]]
    values = [1.]+[float(trades.loc[t, 'nav_before']) for t in boundaries[1:-1]]+[float(run.daily.nav.iloc[-1])]
    returns_index = dates[1:]
    periods = returns_index.to_period('M')
    counts = pd.Series(periods).value_counts()
    cash = pd.Series(np.power(1+rf.reindex(periods).to_numpy(), 1/counts.reindex(periods).to_numpy()), index=returns_index)
    records = []
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        r = values[i+1]/values[i]-1
        c = float(cash.loc[(cash.index > start) & (cash.index <= end)].prod()-1)
        state = frame.loc[signals[i], state_columns(rule)]
        records.append(dict(episode=i+1, signal_date=str(signals[i].date()),
                            start=str(start.date()), end=str(end.date()),
                            calendar_days=(end-start).days,
                            sessions=int(((dates > start) & (dates <= end)).sum()),
                            state='|'.join(f'{k}={int(v)}' for k, v in state.items()),
                            net_return=r, cash_return=c, excess_return=r-c,
                            initial_target=float(weights(frame.loc[[signals[i]]], rule).iloc[0]),
                            first_truncated=i == 0, final_forced=i == len(boundaries)-2))
    result = pd.DataFrame(records)
    assert np.isclose(np.prod(1+result.net_return), run.daily.nav.iloc[-1], atol=1e-11)
    assert result.sessions.sum() == len(run.daily)-1
    return result


def main():
    plan = json.loads((ROOT/'monitoring_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest() == plan['original_protocol_sha256']
    inputs, _ = legacy.load_inputs()
    spot = licensed_series('gold_spot_daily', 'BID')
    spot = spot.loc[spot.index.weekday < 5]
    summary, episode_rows, intervals = [], [], []
    checks = []
    for sample in ['spot_release_verified', 'gld']:
        fc = pd.read_csv(OUT/f'forecasts_{sample}.csv')
        start = pd.Period(fc.target_month.iloc[0], freq='M').to_timestamp()
        end = pd.Period(fc.target_month.iloc[-1], freq='M').to_timestamp('M')
        price = (inputs['gld'] if sample == 'gld' else spot).loc[:end]
        base = price.index[price.index < start][-1]
        signal_frame = daily_signals(price, inputs)
        signal_frame.to_csv(OUT/f'monitoring_signals_{sample}.csv', index_label='date')
        baseline = {}
        for cost in [0, 5, 20]:
            run = legacy.simulate(price, inputs['rf'], pd.Series([1.], index=[base]),
                                  pd.Series([base], index=[base]), start, end, cost_bps=cost, buy_hold=True)
            baseline[cost] = run
            summary.append(dict(sample=sample, frequency='benchmark', mode='buy_hold', strategy='buy_hold',
                                cost_bps=cost, risk_budget=.16, **run.metrics, **daily_metrics(run, inputs['rf'])))
        for frequency in FREQUENCIES:
            monitored = monitor_dates(signal_frame, frequency, base, price.index[-1])
            for mode in ['scheduled', 'state_change']:
                for rule in RULES:
                    if mode == 'state_change' and rule == 'vol_only':
                        continue
                    changed = state_changes(signal_frame, monitored, rule)
                    dates = monitored if mode == 'scheduled' else monitored[changed.to_numpy()]
                    target = weights(signal_frame.loc[dates], rule)
                    for cost in [0, 5, 20]:
                        run = legacy.simulate(price, inputs['rf'], target,
                                              pd.Series(dates, index=dates), start, end, cost_bps=cost)
                        summary.append(dict(sample=sample, frequency=frequency, mode=mode, strategy=rule,
                                            cost_bps=cost, risk_budget=.16, monitoring_observations=len(monitored),
                                            rebalance_instructions=len(run.trades)-1,
                                            **run.metrics, **daily_metrics(run, inputs['rf'])))
                        if cost == 5:
                            name=f'{sample}_{frequency}_{mode}_{rule}'
                            run.daily.to_csv(OUT/f'monitoring_ledger_{name}.csv', index_label='date')
                            run.trades.to_csv(OUT/f'monitoring_trades_{name}.csv', index=False)
                            real = run.trades.loc[run.trades.signal_date.notna()]
                            assert (real.execution_date > real.signal_date).all()
                            rebuilt = run.daily.nav.resample('ME').last().pct_change().iloc[1:]
                            rebuilt.iloc[0] = run.daily.nav.resample('ME').last().iloc[1]-1
                            assert np.allclose(rebuilt.to_numpy(), run.monthly.to_numpy(), atol=1e-12)
                            if state_columns(rule):
                                ep = episodes(run, signal_frame, monitored, rule, inputs['rf'])
                                for key, value in dict(sample=sample, frequency=frequency, mode=mode, strategy=rule).items():
                                    ep[key] = value
                                episode_rows.extend(ep.to_dict('records'))
                                summary[-1].update(episodes=len(ep), median_episode_days=float(ep.calendar_days.median()),
                                                   mean_episode_return=float(ep.net_return.mean()),
                                                   median_episode_return=float(ep.net_return.median()),
                                                   episode_win_rate=float((ep.net_return > 0).mean()))
                            checks.append(name)
                            if rule == 'video_rule':
                                intervals.append(dict(sample=sample, frequency=frequency, mode=mode,
                                                      **performance_intervals(run.monthly, baseline[cost].monthly, inputs['rf'])))
                print('Monitoring completed', sample, frequency, mode, flush=True)
    result = pd.DataFrame(summary)
    assert len(result) == 318
    result.to_csv(OUT/'monitoring_summary.csv', index=False)
    episode_frame = pd.DataFrame(episode_rows)
    episode_frame.to_csv(OUT/'signal_episodes.csv', index=False)
    episode_statistics(episode_frame).to_csv(OUT/'episode_statistics.csv', index=False)
    pd.DataFrame(intervals).to_csv(OUT/'monitoring_intervals.csv', index=False)
    receipt = dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                   classification=plan['classification'], monitoring_cases=len(result),
                   baseline_ledgers_reconciled=len(checks), episode_rows=len(episode_rows),
                   original_protocol_unchanged=True, all_execution_dates_after_signals=True,
                   episode_products_reconcile=True, monthly_nav_reconciles=True,
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   addendum_sha256=hashlib.sha256((ROOT/'monitoring_addendum.json').read_bytes()).hexdigest())
    (OUT/'monitoring_receipt.json').write_text(json.dumps(receipt, indent=2))
    make_figures(result)
    print(json.dumps(receipt, indent=2), flush=True)


def episode_statistics(frame):
    records = []
    for keys, group in frame.groupby(['sample', 'frequency', 'mode', 'strategy'], sort=False):
        completed = group.loc[~group.first_truncated & ~group.final_forced]
        active = completed.loc[completed.initial_target > 0]
        row = dict(zip(['sample', 'frequency', 'mode', 'strategy'], keys))
        row.update(all_episodes=len(group), completed_episodes=len(completed),
                   completed_active_episodes=len(active),
                   completed_active_median_days=float(active.calendar_days.median()),
                   completed_active_mean_return=float(active.net_return.mean()),
                   completed_active_median_return=float(active.net_return.median()),
                   completed_active_excess_win_rate=float((active.excess_return > 0).mean()),
                   all_episode_compound_return=float((1+group.net_return).prod()-1))
        records.append(row)
    return pd.DataFrame(records)


def make_figures(summary):
    os.environ['MPLCONFIGDIR'] = str(ROOT/'mpl_config')
    sys.path.insert(0, str(ROOT.parent/'gold_001/.deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.grid':True, 'grid.alpha':.17})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    for ax, sample, title in zip(axes, ['spot_release_verified', 'gld'], ['Spot March 2004 to October 2025', 'GLD January 2015 to October 2025']):
        for mode, color in [('scheduled', '#245c9a'), ('state_change', '#8b496e')]:
            z = summary[(summary['sample']==sample)&(summary.strategy=='video_rule')&(summary['mode']==mode)&(summary.cost_bps==5)].set_index('frequency').loc[FREQUENCIES]
            ax.plot(range(4), z.sharpe, marker='o', color=color, label=mode.replace('_',' ').title())
        hold = summary[(summary['sample']==sample)&(summary.strategy=='buy_hold')&(summary.cost_bps==5)].iloc[0].sharpe
        ax.axhline(hold, color='#9d7720', ls='--', label='Buy and hold')
        ax.set_xticks(range(4), ['Daily', 'Monthly', 'Quarterly', 'Six monthly'])
        ax.set_title(title)
        ax.set_ylabel('Calendar month excess Sharpe annualised')
        ax.legend(fontsize=8)
    for suffix in ['png', 'svg']:
        fig.savefig(ROOT/'figures'/f'figure_09_monitoring.{suffix}', dpi=250, bbox_inches='tight')
    plt.close(fig)
    manifest = ROOT/'figures/figure_manifest.json'
    data = json.loads(manifest.read_text())
    data = [r for r in data if r.get('name')!='figure_09_monitoring']
    data.append(dict(name='figure_09_monitoring', sources=['analysis/monitoring_summary.csv', 'monitoring_addendum.json'],
                     description='All declared monitoring frequencies for the retrospective momentum policy extension'))
    manifest.write_text(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
