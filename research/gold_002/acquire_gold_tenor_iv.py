"""Probe authorised Workspace gold tenor IV, keeping a separate source receipt.

The existing helper obtains the user's previously authorised key in memory.
Neither keys nor raw licensed data belong in the publication candidate.
"""
from pathlib import Path
import datetime as dt
import hashlib
import json
from workspace_access import open_workspace

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'raw/tenor_implied';DEST.mkdir(exist_ok=True)


def main():
    ld=None;key='';records=[]
    try:
        ld,session,key=open_workspace()
        print('Workspace desktop session state:',str(session.open_state),flush=True)
        if str(session.open_state).lower().endswith('closed'):
            raise RuntimeError('Workspace desktop API session is closed')
        requests=[('tenor_metadata','get_data',dict(universe=['XAU3MO=R','XAU6MO=R'],fields=['DSPLY_NAME','MID_PRICE','HST_CLOSE'])),
                  ('tenor_history','get_history',dict(universe=['XAU3MO=R','XAU6MO=R'],fields=['MID_PRICE'],interval='1D',start='2004-01-01',end='2025-10-31'))]
        for name,method,request in requests:
            try:
                f=getattr(ld,method)(**request).reset_index()
                path=DEST/(name+'.json')
                path.write_text(f.to_json(orient='table',date_format='iso',index=False),encoding='utf-8')
                records.append(dict(name=name,request=request,rows=len(f),columns=[str(c) for c in f.columns],
                                    retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),redistribution='Licensed raw observations stay local'))
                print(json.dumps(records[-1]),flush=True)
            except Exception as exc:
                records.append(dict(name=name,request=request,error=str(exc).replace(key,'[redacted]')))
                print(json.dumps(records[-1]),flush=True)
    except Exception as exc:
        # Suppress exception text if session setup failed before the key was returned.
        records.append(dict(connection_error=type(exc).__name__,detail=str(exc).replace(key,'[redacted]') if key else 'Workspace session could not be opened'))
        print(json.dumps(records[-1]),flush=True)
    finally:
        if ld is not None:ld.close_session()
        (DEST/'download_manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
