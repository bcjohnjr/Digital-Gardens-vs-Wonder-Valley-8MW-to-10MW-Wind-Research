from pathlib import Path
import csv,hashlib,subprocess,sys
R=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(R/'V8_verify.py')],check=True)
with (R/'V81_SHA256.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
for row in rows:
 p=R/row['filename'];assert p.is_file(),f'missing {p.name}'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],f'checksum mismatch {p.name}'
print(f'V81_SHA256.csv: {len(rows)}/{len(rows)} verified')
