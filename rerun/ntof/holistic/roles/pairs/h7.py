"""h7.py -- late pairs = accidentals + simulated capsule 12B + inward electrons taken from beam-off cosmics, scaled by the ratio of the single tracks that miss the source by > 60 mm.  No free parameter."""
from lib import *; from a5 import simp,dat,mix,BIN; import a5
sB=load(['dca_source_mm','x_local'],arms='AC',lo=25); sC=load(['dca_source_mm','x_local'],arms='AC',cosmic=True); B=pd.read_parquet('cache/pairs_beam.parquet'); C=pd.read_parquet('cache/pairs_cosmic.parquet'); out=[]
FAR=60; REAL={'A':.96,'C':.84}
for a in 'AC':
    g=lambda d:d[d.arm==a].groupby('ev').dca_source_mm.agg(['size','min']); b,c=g(sB),g(sC); NB,NC=len(b),len(c); fb,fc=(b['min']>FAR).mean(),(c['min']>FAR).mean(); sim=.003 if a=='A' else .002
    fin=(fb-sim)/fc; pb=(b['size'][b['min']>FAR]>=2).mean(); pc=(c['size'][c['min']>FAR]>=2).mean(); nb=((b['min']>FAR)&(b['size']>=2)).sum()
    print(f'{a}: far events beam {100*fb:.2f} %, cosmics {100*fc:.1f} % -> inward (cosmic-like) share of tracked events {100*fin:.1f} %;  P(second | all tracks far): beam {100*pb:.2f} +- {100*nb**.5/(b["min"]>FAR).sum():.2f} %, cosmics {100*pc:.2f} %')
    d=dat(B[(B.arm==a)&(B.ms>=25)]); cc=dat(C[C.arm==a]); m=mix(a); y=simp(a)
    for v in ('dca1','dca2','sep','open','tv2','dt'):
        e=BIN[v]; h=np.histogram(d[v],e)[0]; D=h/NB*1e5; A=np.histogram(m[v],e)[0]/len(m)*a5.ACC[a]; S=np.histogram(y[v],e,weights=y.w)[0]*REAL[a]; W=np.histogram(cc[v],e)[0]/NC*1e5*fin; T=A+S+W; eS=np.sqrt(np.histogram(y[v],e,weights=y.w**2)[0]); er=np.sqrt(h)/NB*1e5
        if v in('dca1','sep','dca2'): print(v); print(pd.DataFrame(dict(lo=e[:-1],data=D,err=er,acc=A,sim=S,inward=W,sum=T,diff=D-T)).round(1).T.to_string(header=False))
        for i in range(len(D)): out.append(dict(arm=a,var=v,lo=e[i],hi=e[i+1],data=D[i],err=er[i],acc=A[i],sim12B=S[i],simerr=eS[i],inward=W[i]))
    T=len(d)/NB*1e5; print(f'   TOTAL per 1e5: data {T:.0f} +- {len(d)**.5/NB*1e5:.0f}; accidentals {a5.ACC[a]:.0f}, capsule 12B {y.w.sum()*REAL[a]:.0f}, inward {len(cc)/NC*1e5*fin:.0f}; sum {a5.ACC[a]+y.w.sum()*REAL[a]+len(cc)/NC*1e5*fin:.0f}')
pd.DataFrame(out).to_csv('h7_bins.csv',index=False)
