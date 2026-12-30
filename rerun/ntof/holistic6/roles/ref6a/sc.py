"""sc.py -- scale of the crossing term from the pairs at 150-350 mm (vertex), by D / no D, time, trigger side; then the four rings with it."""
import pandas as pd,numpy as np; g=np.random.default_rng(4); d=pd.read_parquet('dcls.parquet'); R=pd.read_parquet('cls_mod.parquet'); C=pd.read_parquet('bd.parquet'); f=d[d.vax>=150]; c=C[C.vax>=150]; r=R[R.vax>=150]; NX=np.array([61.9,213.8,275.9]); off=(25+41+28)*.06
print('mean time 26-76 ms',f.ms[f.s==2].mean().round(1),'+-',(f.ms[f.s==2].std()/np.sqrt((f.s==2).sum())).round(1),'; near pairs < 60 mm',d.ms[(d.vax<60)&(d.s==2)].mean().round(1)); print('events',f.drop_duplicates(['run','sub','event_id']).shape[0],'of',len(f))
hD=lambda z:z.pair.str.contains('D'); fl=NX[2]/NX.sum()
for nm,a,b,m,o in (('with D, 26-76',f[hD(f)],c.w[hD(c)].sum(),r.w[hD(r)].sum(),off),('no D, 26-76',f[~hD(f)&(f.s==2)],c.w[~hD(c)].sum()*fl,r.w[~hD(r)&(r.s==2)].sum(),0),('no D, 8-26',f[~hD(f)&(f.s<2)],c.w[~hD(c)].sum()*(1-fl),r.w[~hD(r)&(r.s<2)].sum(),0)): print(nm,'seen',len(a),'12B %.1f crossing %.1f beam-off %.1f -> scale %.1f +- %.1f'%(m,b,o,(len(a)-m-o)/b,np.sqrt(len(a))/b))
n=len(f); b=c.w.sum(); e=np.sqrt((c.groupby('id').w.sum()**2).sum()); s=(n-r.w.sum()-off-.1)/b; es=np.hypot(np.sqrt(n)/b,s*e/b); print('all: seen %d, 12B %.1f, crossing %.1f +- %.1f, scale %.1f +- %.1f'%(n,r.w.sum(),b,e,s,es)); np.save('scale.npy',[s,es])
RB=[0,20,60,100,150]
for grp in ('all','D','noD'):
    q=C if grp=='all' else C[hD(C)==(grp=='D')]; print(grp,'crossing x scale',(np.histogram(q.vax,RB,weights=q.w)[0]*s).round(1))
