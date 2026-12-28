"""mkv.py -- points as f/mkv.py at the final place (dx=-22.9, dz=2.2 from the pipe axis = 23 mm; y=-28), disc and plate+ring apart -> h/sim/{D,P,S}.csv"""
import subprocess,sys,numpy as np
F='/media/ucla/work/ntof_pass2/holistic3/fastdata/'
for m,o in(('fast','h/sim/F.csv'),('slow','h/sim/S.csv')): subprocess.run([sys.executable,F+'f/mkv.py',F+o,'-22.9','2.2','-28',m]+(['1'] if m=='slow' else []),check=True)
L=open(F+'h/sim/F.csv').read().split('\n'); h,R=L[0],[r for r in L[1:] if r]; X=np.array([[float(v) for v in r.split(',')[1:]] for r in R]); q=np.hypot(X[:,0]+4.5+22.9,X[:,2]+1.8-2.2); d=q<30.21; print('disc share',d.mean())
open(F+'h/sim/D.csv','w').write('\n'.join([h]+[r for r,k in zip(R,d) if k])+'\n'); open(F+'h/sim/P.csv','w').write('\n'.join([h]+[r for r,k in zip(R,d) if not k])+'\n')
