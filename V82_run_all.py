from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parent
for script in ['V81_run_all.py','V82_figures.py']:
 subprocess.run([sys.executable,str(R/script)],check=True)
