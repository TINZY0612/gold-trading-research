"""Verify hashes, file classes, CSV syntax and Python syntax without market data."""
from pathlib import Path
import ast
import csv
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'release_manifest.json').read_text())
for row in manifest['files']:
    path=ROOT/row['path']
    assert path.is_file(),row['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],row['path']
    assert 'raw' not in path.relative_to(ROOT).parts,row['path']
    if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8-sig'),filename=row['path'])
    if path.suffix=='.csv':
        with path.open(newline='',encoding='utf-8') as f:
            rows=csv.reader(f);header=next(rows)
            assert len(header)>0
            assert all(len(row)==len(header) for row in rows),row['path']
assert (ROOT/'reports/Gold_Trading_Strategies.pdf').read_bytes().startswith(b'%PDF-')
print('PASS:',len(manifest['files']),'release files. Market data and regression reruns are not required for this check.')
