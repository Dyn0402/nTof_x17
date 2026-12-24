"""fold_bench.py -- real/digitised two-track recovery, same overlay rule, folded over the separation of the triggered G4 pairs; plus scale/shift rows."""
import glob,numpy as np,pandas as pd,re
O='/media/ucla/work/ntof_pass2/pair5/team/reco/out/'; B=[0,12,24,40,80,1e3]
def eff(f,c='n2'):
    o=pd.read_parquet(f); q=o[o.n.notna()].copy(); q['d']=q[['dx','dy']].max(axis=1); q['n2']=q.n>=2; q['m']=q.fa.astype(bool)&q.fb.astype(bool)&(q.n>=2); q['b']=np.digitize(q.d,B)-1
    q['mb']=q.fb.astype(bool); q['ma']=q.fa.astype(bool); g=q.groupby('b')[c]; k,n=g.sum().reindex(range(5),fill_value=0).astype(float),g.size().reindex(range(5),fill_value=0); p=(k+.5)/(n+1); return p.values,np.sqrt(p*(1-p)/(n+1)).values,int(n.sum())
for a in 'AC':
    d=pd.read_parquet(O+f'steps_pairs_{a}.parquet'); d=d[d.trig&d.d.notna()].d; w=np.histogram(d,B)[0]/len(d); print(a,'pair separation shares',w.round(3)); r={}
    for f in sorted(glob.glob(O+f'bench_{a}_*.parquet')):
        lab=re.search(r'bench_._(.*).parquet',f).group(1); p,e,n=eff(f); pm,em,_=eff(f,'m'); v,s=(w*p).sum(),np.sqrt((w**2*e**2).sum()); far=slice(3,5); vf=np.average(p[far],weights=w[far]); sf=np.sqrt((w[far]**2*e[far]**2).sum())/w[far].sum(); r[lab]=(v,s,vf,sf)
        pb,eb,_=eff(f,'mb'); pa,_,_=eff(f,'ma')
        print(f'  {lab:14s} n={n:3d} per bin {p.round(2)}  folded {v:.3f}+-{s:.3f}  >40mm {vf:.3f}+-{sf:.3f}; matched folded {(w*pm).sum():.3f}; >40: a {np.average(pa[far],weights=w[far]):.2f} b {np.average(pb[far],weights=w[far]):.2f}')
    for s in ('s1_d0','s0.5_d0','s0.25_d0'):
        x,y=r.get('real_'+s),r.get('digi_'+s)
        if x and y: 
            for i,l in ((0,'folded'),(2,'>40 mm')): print(f'  real/digi {s} {l}: {x[i]/y[i]:.2f}+-{x[i]/y[i]*np.hypot(x[i+1]/x[i],y[i+1]/y[i]):.2f}')
