"""Fetch public inputs and report differences from the frozen study hashes."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT=Path(__file__).resolve().parent
REQUIRED=['goldprice_history.csv','gold_lbma_mirror.csv','fed_treasury_daily.csv','dbnomics_dgs2.json','dbnomics_dff.json',
          'fama_french_monthly.zip','gld_yahoo_explicit_daily.json','ief_yahoo_explicit_daily.json',
          'imf_world_gold_monthly.json']+[f'bls_cpi_api_{y}.json' for y in (1970,1980,1990,2000,2010,2020)]

def main():
    sources=json.loads((ROOT/'source_manifest.json').read_text())
    raw=ROOT/'raw';raw.mkdir(exist_ok=True)
    for name in REQUIRED:
        rows=[r for r in sources if r.get('name')==name and r.get('sha256')]
        if not rows:raise RuntimeError('No successful original source record for '+name)
        record=rows[0];path=raw/name
        try:
            if not path.exists():
                req=urllib.request.Request(record['url'],headers={'User-Agent':'GoldResearch/1.0 academic research'})
                with urllib.request.urlopen(req,timeout=40) as response:path.write_bytes(response.read())
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            print(name,'MATCH' if digest==record['sha256'] else 'CURRENT VERSION DIFFERS FROM FROZEN STUDY')
        except Exception as exc:print(name,type(exc).__name__,str(exc)[:200])

if __name__=='__main__':main()
