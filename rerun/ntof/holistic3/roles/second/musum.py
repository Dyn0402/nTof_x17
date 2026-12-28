"""musum.py -- muon control in two classes: pairs closer / farther than 120 mm, and lines that meet (miss < 20 mm) in or behind the chamber (depth 120-1000 mm), where the material of our own set-up is"""
from lib2 import *; O=pd.read_csv(S+'norm.csv').set_index(['arm','half']); M=pd.read_parquet(S+'pairs_off.parquet'); M=M[M.kept]; P=pd.read_parquet(S+'mu_pairs.parquet'); R=[]
for nm,f in {'all':lambda p:p.sep>=0,'24-120 mm':lambda p:p.sep.between(24,120),'> 120 mm':lambda p:p.sep>120,'meet at depth 120-1000 mm':lambda p:(p.miss<20)&p.z.between(120,1000),'meet at 120-1000, 24-120 mm':lambda p:(p.miss<20)&p.z.between(120,1000)&p.sep.between(24,120),'24-120 mm, slopes differ > .1':lambda p:p.sep.between(24,120)&(p.dtan>.1)}.items():
    Y=[]
    for a in 'AC':
        d=M[M.arm==a]; N=1e5*len(d)/O.per1e5[a,'off']; k=f(d).sum(); q=P[P.arm==a]; q=q[f(q)]; y,ey,m,em=1e5*k/N,1e5*k**.5/N,q.w.sum(),(q.w**2).sum()**.5; r=y/m; er=r*np.hypot(ey/y,em/m); Y.append((r,er)); R.append(dict(cls=nm,arm=a,data=y,err=ey,sim=m,sim_err=em,ratio=r,r_err=er)); print(f'{nm:32s} {a} data {y:6.0f} +- {ey:3.0f} sim {m:6.0f} +- {em:3.0f} ratio {r:.2f} +- {er:.2f}')
    w=[1/e**2 for _,e in Y]; print(' '*34,'both %.2f +- %.2f'%(sum(v*x for v,(x,_) in zip(w,Y))/sum(w),sum(w)**-.5))
pd.DataFrame(R).to_csv(S+'mu_summary.csv',index=False)
