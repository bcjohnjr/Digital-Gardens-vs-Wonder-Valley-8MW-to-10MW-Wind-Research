from pathlib import Path
import sys,subprocess
R=Path(__file__).resolve().parent
for p in ['V7_model.py','V7_figures.py','V7_test.py']:subprocess.run([sys.executable,str(R/p)],check=True)
