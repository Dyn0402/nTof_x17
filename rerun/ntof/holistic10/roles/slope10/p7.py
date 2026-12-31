"""narrow sample: positions of off / good tracks against Geant4 and against a flat source; stability of the off share; slope against position"""
from p1 import *; s=s[(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)].copy(); nA=dict(A=1,C=-1,D=1,B=-1); g=pd.read_parquet('g4s.parquet'); g=g[(g.c1.abs()<20)&(g.h1.abs()<60)&g.arm2.isin(list('ACD'))&(g.cl2.abs()<.45)&(g.ch2.abs()<.45)].copy()
for d in (s,g): d['r']=d[['ru2','rh2']].abs().max(axis=1); d['cu']=d.cl2*d.arm1.map(nA); d['tu']=d.tl2*d.arm1.map(nA); d['cls']=np.where(d.r>.2,'off','rest')
s['w']=1.; B=np.linspace(-.45,.45,7)
for c in ('cu','ch2'):
    h={(n,k):np.histogram(d[c][d.cls==k],B,weights=d.w[d.cls==k])[0] for n,d in (('data',s),('G4',g)) for k in ('off','rest')}; print(c,{k:(v if k[0]=='data' else (v/v.sum()*h[('data',k[1])].sum()).round(1)).tolist() for k,v in h.items()})
    o=h[('data','off')]; x=lambda t:((o-t/t.sum()*o.sum())**2/(t/t.sum()*o.sum())).sum(); cc=np.r_[(B[1:]+B[:-1])/2]; print('   off tracks: chi2/5 against Geant4 off %.1f, against the rest in data (two-sample) %.1f, against an even illumination %.1f'%(x(h[('G4','off')]),chi2_contingency(np.stack([o,h[('data','rest')]]))[0],x(np.ones(6))))
for c,t in (('cu','tu'),('ch2','th2')):
    for n,d in (('data',s),('G4',g)): q=d[d.r>.3]; b=pd.cut(q[c],[-.45,-.15,.15,.45]); print('mean slope of tracks off by > .3 by place',c,n,[round(float(np.average(y[t],weights=y.w)),2) for _,y in q.groupby(b,observed=True)],'n',q.groupby(b,observed=True).size().tolist())
G=g.w[g.r>.2].sum()/g.w.sum(); print('off share data %.2f Geant4 %.2f'%((s.r>.2).mean(),G))
for c in ('mv2','q_rel2','ms','ch2','dl','x_n_strips2','y_n_strips2','cu'): b=pd.qcut(s[c].astype(float),3,labels=['lo','mi','hi']); t=pd.crosstab(b,s.r>.2); print('  ',c,(t[True]/t.sum(axis=1)).round(2).tolist(),'p %.2f'%chi2_contingency(t)[1])
