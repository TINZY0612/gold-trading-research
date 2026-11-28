"""Audit tenor source identities and quotes before return hypothesis tests."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw/tenor_implied'


def main():
    history=pd.DataFrame(json.loads((RAW/'tenor_history.json').read_text())['data'])
    history['Date']=pd.to_datetime(history.Date)
    history=history.set_index('Date').sort_index()
    assert not history.index.duplicated().any()
    identities=[]
    for name,ric,h in [('tenor_identity_three','XAU3MO=R',3),('tenor_identity','XAU6MO=R',6)]:
        rows=json.loads((RAW/(name+'.json')).read_text())['data']
        row=next(r for r in rows if r['RIC']==ric)
        assert f'{h} Month ATM Option' in row['DocumentTitle'] and 'Gold/US Dollar' in row['DocumentTitle']
        identities.append(dict(ric=ric,tenor_months=h,description=row['DocumentTitle']))
    invalid=(history<1).any(axis=1)|(history>100).any(axis=1)|history.isna().any(axis=1)
    flagged=history.index[invalid]
    assert flagged.tolist()==pd.to_datetime(['2021-12-27','2021-12-28','2021-12-29']).tolist()
    normalized=history.rename(columns={'XAU3MO=R':'iv3_percent','XAU6MO=R':'iv6_percent'})
    normalized['source_valid']=~invalid
    for h in [3,6]:normalized[f'iv{h}']=normalized[f'iv{h}_percent'].where(~invalid)/100
    normalized.to_csv(RAW/'tenor_normalized.csv',index_label='date')
    early=json.loads((RAW/'tenor_early_coverage.json').read_text())['data']
    assert len(early)==0
    dates=pd.bdate_range(history.index.min(),history.index.max())
    result=dict(audited_utc=dt.datetime.now(dt.timezone.utc).isoformat(),identities=identities,
                source='LSEG Workspace Desktop API',field='MID_PRICE',units='Annualised volatility percent, divided by 100 before logarithms',
                rows=len(history),first_quote=str(history.index.min().date()),last_quote=str(history.index.max().date()),
                provider_business_date_gaps=[str(d.date()) for d in dates.difference(history.index)],
                earlier_1990_to_2007_07_26_query_returned_no_rows=True,
                excluded_source_dates=[str(d.date()) for d in flagged],
                exclusion_reason='Both tenors and their bid/ask fields show an approximately hundredfold scale discontinuity on three adjacent dates. Values outside 1 to 100 annual percent are excluded before fitting. No rescaling or interpolation is applied.',
                historical_vintage_limit='Current provider history is not an archive proving that each value was originally published on that date.',
                raw_data_redistribution='Keep raw licensed histories and quote audits local',
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob('*.json')},
                normalized_sha256=hashlib.sha256((RAW/'tenor_normalized.csv').read_bytes()).hexdigest())
    receipt=ROOT/'audit/tenor_source_audit.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        before={k:v for k,v in old.items() if k!='audited_utc'}
        after={k:v for k,v in result.items() if k!='audited_utc'}
        if before!=after:raise RuntimeError('Source audit differs from frozen receipt. Preserve the earlier record and review changed inputs before inference.')
        print('Existing source audit reconciled and preserved')
    else:receipt.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['rows','first_quote','last_quote','excluded_source_dates','provider_business_date_gaps']},indent=2))
    print('Source audit complete. No return regressions run.')


if __name__=='__main__':main()
