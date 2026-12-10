from pathlib import Path
import csv,hashlib
R=Path(__file__).resolve().parent
for manifest in ['V5_SHA256.csv','V6_SHA256.csv','V7_SHA256.csv','V8_SHA256.csv']:
 with (R/manifest).open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
 for row in rows:
  p=R/row['filename'];assert p.is_file(),f'missing {p.name}'
  assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],f'checksum mismatch {p.name}'
 print(f'{manifest}: {len(rows)}/{len(rows)} verified')
