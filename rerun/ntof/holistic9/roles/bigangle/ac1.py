"""ac1.py -- A-C lines: does the measured mean slope follow the chord between the two places? crossers in time, beam-off muons, simulation (true slopes)."""
import pandas as pd,numpy as np
d=pd.read_parquet('in.parquet'); d=d[(d.pair=='AC')&d.good&d.tok&d.near].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); o=pd.read_parquet('../../holistic4/pairs2/cache/pairs_off.parquet'); o=o[(o.pair=='AC')&(o.doca<20)]; s=pd.read_parquet('../../holistic5/cross/cache/sim.parquet'); print(s.columns.tolist()[:40])
def f(z,sim=False):
    p='g' if sim else 'p0_'; q='p' if sim else 'd_'; r=[]
    for i in '12': r+=[z[f'{p}x{i}'].to_numpy(float),z[f'{p}z{i}'].to_numpy(float),z[f'{p}y{i}'].to_numpy(float),z[f'{q}x{i}'].to_numpy(float)/z[f'{q}z{i}'].to_numpy(float),z[f'{q}y{i}'].to_numpy(float)/z[f'{q}z{i}'].to_numpy(float)]
    x1,z1,y1,m1,n1,x2,z2,y2,m2,n2=r; return (x1-x2)/(z1-z2),m1,m2,(y1-y2)/(z1-z2),n1,n2
rng=np.random.default_rng(1)
from importlib import util
import sys,os; H=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); import simlib as S; os.chdir(H)
s=s[s.arm1.isin([2,3])&s.arm2.isin([2,3])]; w=s['w0'].to_numpy(); s=s.sample(60000,replace=True,weights=w/w.sum(),random_state=1)
for nm,z,sm in (('crossers all vax<350',d[d.vax<350],0),('  vax<60',d[d.vax<60],0),('muons',o,0),('sim',s,1)):
    c,a,b,cy,n1,n2=f(z,sm)
    if sm:
        g=lambda t,ke:t+rng.standard_t(5,size=len(t))/1.12*.08*(ke+.511)/(ke*(ke+1.022)); e1=S.err(np.stack([a,n1],1),'A',rng,'cos',0.); e2=S.err(np.stack([b,n2],1),'C',rng,'cos',0.); a=g(a,s.ke1.to_numpy())+e1[:,0]; b=g(b,s.ke2.to_numpy())+e2[:,0]; n1=g(n1,s.ke1.to_numpy())+e1[:,1]; n2=g(n2,s.ke2.to_numpy())+e2[:,1]
    k=(np.abs(a)<.5)&(np.abs(b)<.5)&(np.abs(n1)<.5)&(np.abs(n2)<.5)
    for ax,C,M,K in (('x',c,(a+b)/2,a-b),('y',cy,(n1+n2)/2,n1-n2)):
        out=[]
        for lo,hi in ((0,.1),(.1,.2),(.2,.3),(.3,.42),(.42,.7)):
            m=k&(np.abs(C)>=lo)&(np.abs(C)<hi)&(np.abs(M-C)<.3); v=(M[m]-C[m])*np.sign(C[m]); out.append('%+.3f+-%.3f(%d)'%(np.median(v),1.25*v.std()/max(m.sum(),1)**.5,m.sum()) if m.sum()>10 else '-')
        print(nm,ax,'median pull (mean slope - chord)*sign:',' '.join(out))
