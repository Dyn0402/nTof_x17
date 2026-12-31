"""b12.py [prod dir] -- 12B atoms per 7e12 protons from the carbon-weighted neutron track length of ROOM1231 (_car.csv), folded with the EAR1 activation cross section (TALYS shape, scale of fold_own.py), flux factor inside ana.npulse. By volume, 3He and B4C. -> b12.csv"""
import sys,os,glob,io,contextlib,numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/room10/'; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic3/fastdata',ME]
with contextlib.redirect_stdout(io.StringIO()): import beamden as B
import ana10 as A
R=B.R; sc=float(R[R['shape']=='TALYS-1.6'].scale.iloc[0]); sig=lambda E:sc*B.S['TALYS-1.6'](E)*1e-3    # b, E in MeV
from collections import defaultdict
O=[]
for s in('3He','B4C','none'):
    d,sub,pre=A.SETS['new',s]; J={t:j for t,j in A.jobs(sub).items() if t.startswith(pre) and j['hi']>1.1e6 and os.path.exists(d+t+'_car.csv')}; n=defaultdict(int); T=[]
    for j in J.values(): n[j['lo']]+=j['n']
    for t,j in J.items():
        q=pd.read_csv(d+t+'_car.csv'); w=A.ana.npulse(j['lo'],j['hi'])/n[j['lo']]; E=10**((q.eb+.5)/20); q['y']=q.atoms_per_b*sig(E)*w; T.append(q.assign(job=t).groupby(['job','name']).y.sum().reset_index())
    if T:
        T=pd.concat(T); nj=len(J); g=T.groupby('name').y.agg(['sum',lambda y:(y**2).sum()**.5]); g.columns=['atoms','err_max']; g['set']=s; O.append(g.reset_index()); print(s,'jobs',nj,'decades',sorted(n)); print(g.sort_values('atoms',ascending=False).head(14).round(1).to_string())
if O: pd.concat(O).to_csv(ME+'b12.csv',index=False)
