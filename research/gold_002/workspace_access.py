"""Direct Workspace retrieval. No credentials are written to disk."""
from pathlib import Path
import datetime as dt
import getpass
import hashlib
import json
import logging
import os
import sys

ROOT=Path(__file__).resolve().parent

def open_workspace():
    import lseg.data as ld
    logging.getLogger('lseg').setLevel(logging.CRITICAL)
    config=ld.get_config()
    config['logs.transports.console.enabled']=False
    config['logs.transports.file.enabled']=False
    key=os.environ.get('LSEG_APP_KEY') or getpass.getpass('Workspace App Key: ')
    session=ld.open_session(name='desktop.workspace',app_key=key)
    return ld,session,key


def main():
    records=[]
    ld=None
    try:
        ld,session,key=open_workspace()
        output=ROOT/'raw/licensed';output.mkdir(parents=True,exist_ok=True)
        for original in json.loads(Path(sys.argv[1]).read_text()):
            request=dict(original);name=request.pop('output_name');action=request.pop('action','get_history')
            try:
                frame=ld.discovery.search(**request) if action=='search' else getattr(ld,action)(**request)
                frame=frame.reset_index();path=output/(name+'.json')
                path.write_text(frame.to_json(orient='table',date_format='iso',index=False),encoding='utf-8')
                records.append(dict(name='licensed/'+path.name,source='Refinitiv Workspace Desktop API',request=request,action=action,
                  retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(),rows=len(frame),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  redistribution='Do not include raw licensed data in public repository'))
                print(name,'rows',len(frame),flush=True)
            except Exception as exc:print(name,'ERROR',str(exc).replace(key,'[redacted]')[:1000],flush=True)
    finally:
        if ld is not None:ld.close_session()
    manifest=ROOT/'source_manifest.json'
    old=json.loads(manifest.read_text())
    manifest.write_text(json.dumps(old+records,indent=2))

if __name__=='__main__':main()
