"""Regenerate simulation, figures and offline dashboard, then verify."""
import subprocess
import sys
from pathlib import Path

for args in (['sweep.py'], ['holdout.py'], ['report.py'], ['-m','unittest','-v']):
    subprocess.run([sys.executable,*args],cwd=Path(__file__).parent,check=True)
