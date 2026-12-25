"""Run the supplied software tests in isolated subprocesses."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
env=os.environ.copy()
env['PYTHONPATH']=os.pathsep.join(str(ROOT/'src'/p) for p in ('strict_nested_v3','reference_implementation'))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): env[key]='1'
for p in ('reference_implementation/test_v2.py','strict_nested_v3/test_strict_nested.py'):
    subprocess.run([sys.executable,str(ROOT/'src'/p)],env=env,check=True)
