"""side.py -- births in the plastics of B and D: how often do both A and C get a good track with the trigger, against births in A and C."""
import sys,os; from cnt import *; sys.argv=['x']; sys.path.insert(0,CR); os.chdir(CR); import simobs as M; H='/media/ucla/work/ntof_pass2/holistic5/ref5c/sim/'
M.files=lambda c,p:[H+'ion_side_51'] if p=='iso' else []
try: j=M.build(classes=('pl',)); print('A-C ordered pairs from B, D plastics',len(j),'per 1e6 births',len(j)/.8)
except Exception as e: print('none',repr(e))
I=pd.read_parquet(H+'../ion.parquet'); print('from A, C plastics per 1e6 births',(I.cls=='pl').sum()/3.6)
