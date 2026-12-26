import numpy as np,pandas as pd,matplotlib.pyplot as plt
S=pd.read_csv('sparks.csv')
T=pd.read_parquet('cache/trg.parquet',columns=['run','tag','eventId','t','ms','coinc_B','is_flash'],filters=[('run','==',116)]); T=T[T.coinc_B&(T.ms>=15)&~T.is_flash&T.t.notna()].sort_values('t')
d=pd.read_parquet('cache/v0.parquet'); d=d[(d.run==116)&(d.x_local.abs()<130)]; T['has']=pd.MultiIndex.from_frame(T[['tag','eventId']]).isin(pd.MultiIndex.from_frame(d[['tag','ev']]))
t0=T.t.min()+6*3600; f,ax=plt.subplots(4,1,figsize=(14,11))
for j,a in enumerate(ax):
    lo=t0+j*2400; q=T[(T.t>=lo)&(T.t<lo+2400)]; e=np.arange(lo,lo+2401,15); n=np.histogram(q.t,e)[0]; h=np.histogram(q.t[q.has],e)[0]; x=(e[:-1]+7.5-lo)/60; a.step(x,h/np.maximum(n,1),where='mid',lw=.8)
    g=d[(d.t>=lo)&(d.t<lo+2400)]; v=g.x_w*1000*239.1/(g.x_local-13); k=(g.x_local-13).abs()>25; a2=a.twinx(); a2.plot((g.t[k]-lo)/60,v[k],'r.',ms=3); a2.set_ylim(0,60)
    s=S[(S.t>=lo)&(S.t<lo+2400)]
    for _,r in s.iterrows(): a.axvline((r.t-lo)/60,color='k' if r.dip>3 else 'g',lw=1 if r.dip>3 else .6,ls='-' if r.dip>3 else ':')
    a.set_ylim(0,.8)
f.tight_layout(); f.savefig('look116.png',dpi=75)
