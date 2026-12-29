"""width.py -- task 2: angle between the two tracks of crossing electrons (A-C, wall time and arrival time in order), early (8-26 ms) against late (26-76 ms), same selection, in rings of the distance of the vertex from the capsule axis out to 200 mm. The rings > 20 mm only (the region < 20 mm at 129-164.5 deg is known already, printed last).
Compared: share of pairs below 164.5 deg (129.1-164.5 of 129.1-180), s68 and median of the kink 180-open, projected angle differences in the two views (x, y separately: offset and s68). Background (displaced time x 16/450) printed, not subtracted: it is < 5 %. Permutation p of the kink distributions (Anderson-Darling)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/pairs2'); import os; H=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2')
import numpy as np,pandas as pd,warnings; from lib import load; from scipy.stats import anderson_ksamp,ks_2samp,fisher_exact; warnings.filterwarnings('ignore')
d=load(); os.chdir(H); d=d[(d.pair=='AC')&(d.w>=0)&(d.doca<20)&(d.vy.abs()<45)]; q=d[d.inn].drop_duplicates(['run','sub','pid']); off=d[d.off]
s=lambda a:q[a+'2']/q['d_z2']+0-q[a+'1']/q['d_z1']           # straight line: d_x/d_z equal on both sides
q=q.assign(late_=q.w==2,kx=s('d_x'),ky=s('d_y'),kink=180-q.open); s68=lambda v:np.percentile(np.abs(v-np.median(v)),68)
RG=[(20,60),(20,30),(30,45),(45,60),(60,100),(100,150),(150,200),(20,200)]; O=[]
def bs(v,f,n=400,r=np.random.default_rng(1)): v=np.asarray(v); return np.std([f(v[r.integers(0,len(v),len(v))]) for _ in range(n)])
for a,b in RG+[(0,20)]:
    z=q[(q.vax>=a)&(q.vax<b)&(q.kink<50.9)]; e,l=z[~z.late_],z[z.late_]; r=dict(ring=f'{a}-{b}',n_early=len(e),n_late=len(l),bg_early=((off.vax>=a)&(off.vax<b)&(off.w<2)&(off.open>129.1)).sum()*16/450,bg_late=((off.vax>=a)&(off.vax<b)&(off.w==2)&(off.open>129.1)).sum()*16/450)
    for n,u in (('early',e),('late',l)): p=(u.kink>15.5).mean(); r[f'below_{n}']=p; r[f'eb_{n}']=np.sqrt(p*(1-p)/len(u)); r[f'med_{n}']=u.kink.median(); r[f'em_{n}']=bs(u.kink,np.median)
    for v in ('kx','ky'):
        for n,u in (('early',e),('late',l)): r[f'{v}_s68_{n}']=1e3*s68(u[v]); r[f'e{v}_{n}']=1e3*bs(u[v],s68); r[f'{v}_off_{n}']=1e3*u[v].median()
    r['p_fisher']=fisher_exact([[(e.kink>15.5).sum(),(e.kink<=15.5).sum()],[(l.kink>15.5).sum(),(l.kink<=15.5).sum()]])[1]; r['p_AD']=anderson_ksamp([e.kink.to_numpy(),l.kink.to_numpy()]).pvalue; r['p_KS']=ks_2samp(e.kink,l.kink).pvalue; O.append(r)
O=pd.DataFrame(O); O.to_csv('width.csv',index=False); pd.set_option('display.width',230); print(O.round(3).T.to_string()); q.to_parquet('ac_q.parquet')
