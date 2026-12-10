"""Check only V5 distribution files; unrelated historical root files are allowed."""
from pathlib import Path
import hashlib,csv
R=Path(__file__).resolve().parent
rows=list(csv.DictReader((R/'V5_SHA256.csv').open(encoding='utf-8')))
for r in rows:
 p=R/r['filename']; assert p.is_file(),f'Missing {p.name}'
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 if h.hexdigest()!=r['sha256'] or p.stat().st_size!=int(r['bytes']):raise SystemExit(f'FAIL {p.name}')
print(f'PASS: {len(rows)} V5 file checksums and sizes')
