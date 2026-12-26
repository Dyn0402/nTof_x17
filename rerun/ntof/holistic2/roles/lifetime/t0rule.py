"""t0rule.py -- start time from the pre-registered rule on even runs, checked on odd runs -> t0.csv (blinded)"""
from main12b import *
rows=[]
for nm,rr in(('even',ev),('odd',od),('all',ALL)):
    S=[(t,L_(float(t),runs=rr)) for t in(18,20,22,25,28,32)]; pick=None
    for i,(t,o) in enumerate(S):
        ok=all(abs(o2['tau']-o['tau'])<max(o2['err']**2-o['err']**2,0)**.5 for _,o2 in S[i+1:]); rows.append(dict(runs=nm,t0=t,tau=bl(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf'],passes=ok)); pick=pick or (t if ok else None)
    print(nm,'rule gives',pick)
R=pd.DataFrame(rows); R.to_csv('t0.csv',index=False); print(R.round(3).to_string())
