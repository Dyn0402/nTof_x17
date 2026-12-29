"""load.py -- all beam triggers (ctl 0) of the 94 runs, 1.5 < E < 20 MeV, t > 8 ms, in one structured array -> w/ev.npy ; beam-off triggers -> w/off.npy ; per run charge and windows -> w/runs.csv"""
import numpy as np,glob,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/halflife/r2'); from base import RUN,BAD
S='/media/dylan/data/x17/holistic2/lifetime/ev/'; A=[]; O=[]; Tof=0; R=[]
dt=[('t','f4'),('E','f4'),('W','f4'),('i','i1'),('g','i1'),('c','i1'),('odd','i1'),('r','i2')]
for r in RUN:
    z=np.load(f'{S}{r}.npz'); T=z['T']; q=z['q']/7e12; w=np.searchsorted(z['bn'],T['b']); k=(T['ctl']==0)&(T['t']>8)&(T['t']<79.5)&(T['E']>1.5)&(T['E']<20)&(q[w]>.1); T=T[k]; o=np.zeros(k.sum(),dt)
    o['t']=T['t'];o['E']=T['E'];o['W']=T['W'];o['i']=T['a']*2+T['bar'];o['g']=T['g'];o['c']=q[w[k]]>.86;o['odd']=r%2;o['r']=r-224500; A.append(o); b=q>.1; R.append(dict(run=r,n0=(b&(q<=.86)).sum(),n1=(q>.86).sum(),q0=q[b&(q<=.86)].sum(),q1=q[q>.86].sum()))
A=np.concatenate(A); np.save('w/ev.npy',A); pd.DataFrame(R).to_csv('w/runs.csv',index=False); print(len(A),A.nbytes/1e9)
print(((A['E']>3.3)&(A['E']<7.5)&(A['t']>=20)&(A['t']<79)).sum())
