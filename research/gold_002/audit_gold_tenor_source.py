"""Verify gold tenor identities, early coverage and suspicious source quotes."""
from pathlib import Path
import datetime as dt
import hashlib
import json
from workspace_access import open_workspace

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'raw/tenor_implied'


def main():
    ld=None;key='';records=[]
    try:
        ld,session,key=open_workspace()
        print('Workspace session:',str(session.open_state),flush=True)
        jobs=[
          ('tenor_identity','search',dict(query='XAU6MO=R',top=10,select='RIC,DocumentTitle')),
          ('tenor_identity_three','search',dict(query='XAU3MO=R',top=10,select='RIC,DocumentTitle')),
          ('tenor_early_coverage','get_history',dict(universe=['XAU3MO=R','XAU6MO=R'],fields=['MID_PRICE'],interval='1D',start='1990-01-01',end='2007-07-26')),
          ('tenor_december2021_audit','get_history',dict(universe=['XAU3MO=R','XAU6MO=R'],fields=['MID_PRICE','BID','ASK'],interval='1D',start='2021-12-20',end='2022-01-05')),
        ]
        for name,method,request in jobs:
            try:
                f=(ld.discovery.search(**request) if method=='search' else getattr(ld,method)(**request)).reset_index()
                if getattr(f.columns,'nlevels',1)>1:
                    f.columns=['|'.join(str(part) for part in column if str(part)) for column in f.columns]
                path=DEST/(name+'.json');path.write_text(f.to_json(orient='table',date_format='iso',index=False),encoding='utf-8')
                records.append(dict(name=name,request=request,rows=len(f),columns=list(f.columns),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
                print(json.dumps(records[-1]),flush=True)
                if method=='search':print(f.to_json(orient='records'),flush=True)
            except Exception as exc:
                records.append(dict(name=name,request=request,error=str(exc).replace(key,'[redacted]')))
                print(json.dumps(records[-1]),flush=True)
    except Exception as exc:
        records.append(dict(connection_error=type(exc).__name__,detail=str(exc).replace(key,'[redacted]') if key else 'Workspace session setup failed'))
        print(json.dumps(records[-1]),flush=True)
    finally:
        if ld is not None:ld.close_session()
        (DEST/'audit_download_manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
