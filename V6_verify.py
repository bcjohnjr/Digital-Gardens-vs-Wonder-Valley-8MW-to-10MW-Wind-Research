from pathlib import Path
import hashlib,csv
from V6_community_model import verify_base
R=Path(__file__).resolve().parent
verify_base()
with (R/'V6_SHA256.csv').open(newline='') as f:
 rows=list(csv.DictReader(f))
for r in rows:
 assert hashlib.sha256((R/r['filename']).read_bytes()).hexdigest()==r['sha256'],r['filename']
print(f'Verified {len(rows)} V6 files and 13 immutable V5 dependencies.')
