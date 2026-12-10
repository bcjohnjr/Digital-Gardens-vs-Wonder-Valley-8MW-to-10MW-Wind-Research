"""Run V5 in a flat directory; no downloads, no Git history or legacy tree required."""
from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parent
for name in ['V5_commercial_model.py','V5_capacity.py','V5_test_model.py','V5_replay_hourly.py','V5_replay_historical_and_map.py','V5_reconcile.py','V5_comparator_sensitivity.py','V5_rebuild_figures.py','V5_map.py','V5_validate.py']:
 print('RUN',name,flush=True);subprocess.run([sys.executable,str(R/name)],cwd=R,check=True)
print('V5 full flat replay PASSED',flush=True)
