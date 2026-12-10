"""Replay all three target policies from pinned input tables in an isolated study copy."""
import os,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
extension=P.parent/'新年份'/'archive_2026.csv'
gnss=P.parent/'新年份'/'gnss_2026.csv'
def go(*args):
    print('+',*args,flush=True)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
    subprocess.run([sys.executable,'-B','-W','ignore::DeprecationWarning',*map(str,args)],cwd=P,env=env,check=True)
if __name__=='__main__':
    go('prepare.py')
    go('weekly_extension.py',gnss)
    go('prepare.py','--extension',extension)
    for extra in (False,True):
        ptr=['--extension',extension] if extra else []
        switch=['--extension'] if extra else []
        go('phase.py','prepare',*ptr)
        go('policy.py',*switch);go('budgeted.py',*switch);go('phase.py','decide',*ptr)
        go('score.py',*switch);go('phase.py','score',*ptr)
        go('audit.py',*switch);go('phase_audit.py',*switch)
        go('pairs.py',*ptr);go('figures.py',*switch)
    go('versions.py');go('quality.py')
    print('Full two-release replay and identical-decision checks passed.')

