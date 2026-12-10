from pathlib import Path
import sys,subprocess
R=Path(__file__).resolve().parent
for p in ['V81_model.py','V81_abatement.py','V81_figures.py','V81_test.py','V81_methane.py','V81_onsite_algae.py']:
 subprocess.run([sys.executable,str(R/p)],check=True)
