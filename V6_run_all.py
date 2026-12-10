from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parent
for name in ['V6_community_model.py','V6_optional_credits.py','V6_figures.py','V6_test.py']:
 subprocess.run([sys.executable,str(R/name)],cwd=R,check=True)
