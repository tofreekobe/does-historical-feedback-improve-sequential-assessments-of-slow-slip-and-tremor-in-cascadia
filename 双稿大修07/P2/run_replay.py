"""Regenerate the matched archive analyses and Fig. 8 in the sibling release structure."""
import os
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}
    for script in ("paired_replay.py","price_sensitivity.py","plot_branch.py","verify_replay.py"):
        subprocess.run([sys.executable,"-B",str(here/script)],check=True,env=env)
