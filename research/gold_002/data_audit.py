"""Assemble source dates and descriptive checks before return hypothesis tests."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
OUT = ROOT / 'audit'
sys.path.insert(0, str(ROOT.parent / 'gold_001'))
import backtest as legacy
legacy.RAW = RAW
legacy.ASOF = pd.Timestamp('2026-11-21')
END = pd.Timestamp('2026-09-30')
FAMILIES = ['momentum', 'volatility', 'policy', 'reserves', 'inflation']

def licensed_series(name, column):
    doc = json.loads((RAW / 'licensed' / (name+'.json')).read_text(encoding='utf-8'))
    f = pd.DataFrame(doc['data'])
    s = pd.Series(pd.to_numeric(f[column], errors='coerce').to_numpy(), index=pd.to_datetime(f.Date))
    s = s.dropna().sort_index()
    assert not s.index.duplicated().any() and s.gt(0).all()
    return s

def cpi_inputs():
    values = {}
    for path in sorted(RAW.glob('bls_cpi_api_*.json')):
        j = json.loads(path.read_text(encoding='utf-8'))
        assert j['status'] == 'REQUEST_SUCCEEDED'
        assert j['Results']['series'][0]['seriesID'] == 'CUUR0000SA0'
        for row in j['Results']['series'][0]['data']:
            if row['period'] == 'M13':
                continue
            key = pd.Period(row['year']+'-'+row['period'][1:], freq='M')
            value = pd.to_numeric(row['value'], errors='coerce')
            if key in values:
                assert np.isclose(values[key], value, equal_nan=True)
            values[key] = value
    cpi = pd.Series(values).sort_index()
    cpi = cpi.reindex(pd.period_range(cpi.index.min(), cpi.index.max(), freq='M'))
    calendar = json.loads((RAW/'cpi_release_calendar.json').read_text(encoding='utf-8'))
    releases = {}
    for year, days in calendar['years'].items():
        for month, day in enumerate(days, 1):
            if day is None:
                continue
            p = pd.Period(f'{year}-{month:02d}', freq='M')
            next_month = (p+1).to_timestamp()
            releases[p] = next_month.replace(day=day)
    for key, date in calendar['exceptions'].items():
        releases[pd.Period(key, freq='M')] = pd.to_datetime(date, format='%Y%m%d')
    assert len(releases) == calendar['observed_reference_months'] == 393
    assert releases[pd.Period('1995-12')] == pd.Timestamp('1996-02-01')
    assert pd.Period('2025-10') not in releases
    for p in cpi.index[cpi.index < pd.Period('1994-01')]:
        # Conservative two-month information lag, not an observed release date.
        releases[p] = (p+2).to_timestamp()
    annual = cpi/cpi.shift(12)-1
    acceleration = annual-annual.shift(6)
    f = pd.DataFrame(dict(cpi=cpi, annual_inflation=annual, inflation=acceleration,
                          release=pd.Series(releases), reference_end=cpi.index.to_timestamp('M')))
    f['release_verified'] = f.index >= pd.Period('1994-01')
    return f

def reserve_inputs():
    j = json.loads((RAW/'imf_world_gold_monthly.json').read_text(encoding='utf-8'))
    d = j['series']['docs'][0]
    assert d['dimensions'] == {'FREQ':'M','INDICATOR':'RAFAGOLDV_OZT','REF_AREA':'W0'}
    s = pd.Series(pd.to_numeric(d['value'], errors='coerce'), index=pd.PeriodIndex(d['period'], freq='M'))
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq='M'))
    assert s.loc['1975-01':].notna().all()
    return pd.DataFrame(dict(million_fine_troy_ounces=s, tonnes=s*31.1034768,
                             reserves=s/s.shift(12)-1, reference_end=s.index.to_timestamp('M')))

def make_frame(price, inputs):
    price = price.loc[:END]
    month_price = price.resample('ME').last()
    signal_dates = price.index.to_series().resample('ME').last()
    periods = month_price.index.to_period('M')
    f = pd.DataFrame(dict(price=month_price, signal_date=signal_dates))
    f['gold_return'] = month_price.pct_change()
    f['rf'] = inputs['rf'].reindex(periods).to_numpy()
    f['target'] = (f.gold_return-f.rf).shift(-1)
    f['target_observed'] = f.signal_date.shift(-1)
    f['target_month'] = (periods+1).astype(str)
    treasury = pd.read_csv(RAW/'fed_treasury_daily.csv', skiprows=5, index_col=0, parse_dates=True)
    y3 = pd.to_numeric(treasury['RIFLGFCM03_N.B'], errors='coerce').dropna()/100
    cut = price.index-pd.offsets.BDay(1)
    quoted = y3.reindex(cut, method='ffill').to_numpy()
    days = price.index.to_series().diff().dt.days.to_numpy()
    daily_carry = pd.Series(np.power(1+quoted, np.nan_to_num(days)/365.25)-1, index=price.index)
    monthly_carry = (1+daily_carry).resample('ME').prod()-1
    f['cash_carry_proxy'] = monthly_carry
    scores = []
    for h in (6,12):
        carry = (1+monthly_carry).rolling(h).apply(np.prod,raw=True)-1
        excess = month_price.pct_change(h)-carry
        f[f'momentum_{h}'] = excess
        scores.append((excess>0).astype(float).where(excess.notna()))
    f['momentum'] = (f.momentum_6+f.momentum_12)/2
    f['M'] = (scores[0]+scores[1])/2
    vol = price.pct_change().ewm(com=60, adjust=False, min_periods=63).std(bias=False)*np.sqrt(252)
    f['vol'] = vol.reindex(pd.DatetimeIndex(signal_dates)).to_numpy()
    f['volatility'] = np.log(f.vol)
    y2 = inputs['dgs2']
    spread = (y2-inputs['dff'].reindex(y2.index,method='ffill')).rolling(20,min_periods=20).mean()/100
    rate_cutoff = pd.DatetimeIndex(signal_dates)-pd.offsets.BDay(1)
    f['rate_cutoff'] = rate_cutoff
    f['policy'] = -spread.reindex(rate_cutoff,method='ffill').to_numpy()
    f['F'] = (f.policy>0).astype(float).where(f.policy.notna())
    r = reserve_inputs()
    references = periods-3
    f['reserve_reference'] = references.astype(str)
    f['reserves'] = r.reserves.reindex(references).to_numpy()
    f['reserve_assumed_available'] = (references+3).to_timestamp()
    c = cpi_inputs()
    eligible = c.dropna(subset=['inflation','release']).sort_values('release')
    for col in ['inflation','cpi_reference','cpi_release','cpi_release_verified']:
        f[col] = np.nan if col=='inflation' else pd.Series(index=f.index,dtype=object)
    for index, signal in signal_dates.items():
        available = eligible.loc[eligible.release<=signal]
        if len(available):
            last = available.iloc[-1]
            f.loc[index,'inflation'] = last.inflation
            f.loc[index,'cpi_reference'] = str(available.index[-1])
            f.loc[index,'cpi_release'] = str(last.release.date())
            f.loc[index,'cpi_release_verified'] = bool(last.release_verified)
    rv = price.pct_change().pow(2).resample('ME').mean()*252
    f['future_variance_proxy'] = rv.shift(-1)
    f['sessions_next_month'] = price.resample('ME').count().shift(-1)
    return f

def main():
    OUT.mkdir(exist_ok=True)
    inputs, inherited_audit = legacy.load_inputs()
    gold = licensed_series('gold_spot_daily','BID')
    gold = gold.loc[gold.index.weekday<5]
    sources = dict(spot=gold, spot_public=inputs['gold'], gld=inputs['gld'])
    frames = {}
    for name, price in sources.items():
        signal_price = price
        if name=='gld':
            anchor = price.index[0]
            signal_price = pd.concat([gold.loc[gold.index<anchor]*price.iloc[0]/gold.asof(anchor),price])
        frame = make_frame(signal_price,inputs)
        frames[name] = frame
        frame.to_csv(OUT/f'features_{name}.csv',index_label='signal_month')
    reserve = reserve_inputs()
    cpi = cpi_inputs()
    reserve.to_csv(OUT/'reserve_observations.csv',index_label='reference_month')
    cpi.to_csv(OUT/'cpi_observations.csv',index_label='reference_month')
    a = pd.concat([gold.rename('workspace'),inputs['gold'].rename('public')],axis=1).dropna().loc[:END]
    returns = a.resample('ME').last().pct_change().dropna()
    g = licensed_series('gld_daily','TRDPRC_1')
    gcheck = pd.concat([g.rename('workspace'),inputs['gld'].rename('public')],axis=1).dropna().loc[:END]
    checks = {}
    for name,f in frames.items():
        start = '2004-12-31' if name=='gld' else '1976-12-31'
        common = f.loc[start:].dropna(subset=FAMILIES+['target'])
        assert np.isfinite(common[FAMILIES+['target']].to_numpy()).all()
        assert (pd.to_datetime(common.cpi_release)<=common.signal_date).all()
        assert (common.reserve_assumed_available<=common.signal_date).all()
        assert (common.rate_cutoff<common.signal_date).all()
        checks[name] = dict(first_signal=str(common.index.min().date()),last_signal=str(common.index.max().date()),
                            first_target=common.target_month.iloc[0],last_target=common.target_month.iloc[-1],months=len(common))
    report = dict(phase='DATA AUDIT',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        outcome='Inputs assembled with explicit vintage limitations. No predictive hypothesis tests run by this script.',
        common_samples=checks,primary_gold=dict(source='Refinitiv XAU= daily BID',first=str(gold.index.min().date()),
            last=str(gold.index.max().date()),rows=len(gold),nonpositive=int(gold.le(0).sum()),
            largest_calendar_gap_days=int(gold.index.to_series().diff().dt.days.max())),
        crosschecks=dict(spot_monthly_return_correlation=float(returns.workspace.corr(returns.public)),
            spot_monthly_difference_std=float((returns.workspace-returns.public).std()),
            gld_overlap=len(gcheck),gld_fraction_equal=float(np.isclose(gcheck.workspace,gcheck.public,rtol=1e-6).mean()),
            gld_workspace_start=str(g.index.min().date()),gld_public_start=str(inputs['gld'].index.min().date())),
        reserves=dict(series='IMF/IFS/M.W0.RAFAGOLDV_OZT via DBnomics',units='Millions fine troy ounces',
            tonnes_conversion=31.1034768,last_reference=str(reserve.index.max()),
            consecutive_months_from_1975=int(reserve.loc['1975-01':].tonnes.notna().sum()),
            snapshot_indexed_at='2025-08-26',is_wgc_purchase_estimate=False),
        cpi=dict(series='CUUR0000SA0',first=str(cpi.index.min()),last=str(cpi.index.max()),
            missing_values=cpi.loc[cpi.cpi.isna()].index.astype(str).tolist(),verified_release_count=393,
            pre1994_rule='Reference month plus two months, first calendar day. Conservative assumed lag, not verified historical publication date.'),
        implemented_lag_checks='PASS',inherited_audit=inherited_audit,
        limitations=[
            'No historical vintage archive for IMF reserves. A three-month reference lag does not remove revisions, backfilled reports or aggregation changes.',
            'Current BLS unadjusted CPI values are used. Corrections such as January through August 2000 are not reconstructed as original vintages.',
            'Pre-1994 CPI publication dates are assumed conservatively. Results including that interval are a long-history robustness exercise, not a fully point-in-time test.',
            'Global reported reserve quantities are not purchases and do not measure unreported demand. IMF aggregate coverage differs from WGC estimates.',
            'Cash hurdle uses prior published 3-month constant maturity yields accrued over calendar days. It is a cash carry proxy, not a Treasury total-return index.',
            'Realized French RF is used for return accounting and excess-return targets, not to form the primary momentum signal.',
            'Refinitiv BID is an indicative spot quote, not the denied LBMA PM benchmark or an executable historical fill.',
            'GLD uses public adjusted prices for full inception coverage. Refinitiv GLD.P history begins in March 2005.',
            'All history has been available to the researcher. Chronological forecast evaluation is retrospective.',
            'The five-family common sample ends in 2025 because the reserve snapshot ends in June 2025. No forward-filled reserve values extend the study into 2026.'
        ])
    (OUT/'data_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.rglob('*') if p.is_file()}
    (OUT/'input_hashes.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('inherited_audit','limitations')},indent=2))

if __name__=='__main__':
    main()
