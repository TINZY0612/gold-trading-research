"""Archive official FRED GVZ data without redistributing the raw series.

The FRED table contains a visible first portion and a complementary embedded
remainder. Both portions are needed. TLS verification is never disabled.
"""
from pathlib import Path
import datetime as dt
import hashlib
import io
import json
import re
import urllib.request
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'raw/implied_volatility'


def parse_gvz_html(source):
    tables=pd.read_html(io.StringIO(source))
    visible=[t for t in tables if list(t.columns)==['DATE','VALUE']]
    if len(visible)!=1:raise ValueError('Expected one FRED observation table')
    first=visible[0].copy();first.columns=['date','gvz']
    rest=pd.DataFrame(re.findall(r'#(\d{4}-\d{2}-\d{2})\|[ \t]*([^\s<]+)',source),columns=['date','gvz'])
    both=pd.concat([first,rest],ignore_index=True)
    both['date']=pd.to_datetime(both.date)
    both['gvz']=pd.to_numeric(both.gvz,errors='coerce')
    for _,group in both.loc[both.date.duplicated(keep=False)].groupby('date'):
        values=group.gvz.dropna()
        if len(values) and not np.allclose(values,values.iloc[0]):raise ValueError('Conflicting duplicate GVZ date')
    return both.sort_values('date').drop_duplicates('date').reset_index(drop=True)


def main():
    DEST.mkdir(exist_ok=True)
    url='https://fred.stlouisfed.org/data/GVZCLS'
    path=DEST/'gvz_fred_table.html'
    if not path.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(request,timeout=40) as response:data=response.read()
        path.write_bytes(data)
        record=dict(name=path.name,url=url,retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),tls_certificate_verified=True)
        (DEST/'download_manifest.json').write_text(json.dumps([record],indent=2))
    result=parse_gvz_html(path.read_text(encoding='utf-8'))
    output=DEST/'gvz_normalized.csv';result.to_csv(output,index=False)
    print('GVZ observations',len(result),'from',result.date.min().date(),'to',result.date.max().date())
    plan=ROOT/'implied_volatility_addendum.json'
    if plan.exists():
        original=json.loads(plan.read_text())['source_files_sha256']['gvz_normalized.csv']
        print('Frozen snapshot match:',hashlib.sha256(output.read_bytes()).hexdigest()==original)


if __name__=='__main__':main()
