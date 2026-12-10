from pathlib import Path
import sys,subprocess
R=Path(__file__).resolve().parent
for p in ['V8_model.py','V8_abatement.py','V8_figures.py','V8_test.py']:
 subprocess.run([sys.executable,str(R/p)],check=True)
