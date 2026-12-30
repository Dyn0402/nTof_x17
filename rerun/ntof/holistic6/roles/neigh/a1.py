"""a1.py -- the existing 12B two-electron samples, build by build: ordered neighbour pairs per million decays, share with vertex < 20 / 20-60 mm, birth process, energies."""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
from simlib import *; X3='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
R=[];JJ=[]
for b in [X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+runs('b12_*'):
    d,n=read([b]); j=twoarm(d); op=(j.arm1+j.arm2==1)|(j.arm1+j.arm2==5); q=j[~op].reset_index(drop=True); q['src']=os.path.basename(b); JJ.append(q)
    R.append(dict(run=os.path.basename(b),n=n,trk_trg=(d.tr&d.trk).sum()/n*1e3,nb=len(q),nbw=q.h.sum()*1e6/n,err=np.sqrt((q.h**2).sum())*1e6/n,opp=op.sum()))
R=pd.DataFrame(R); print(R.round(2).to_string()); q=pd.concat(JJ,ignore_index=True); print(len(q)); print(q.groupby(['op1','op2']).h.sum()); print(q[['ke1','ke2']].describe()); os.chdir(HERE); q.to_parquet('a1.parquet')
