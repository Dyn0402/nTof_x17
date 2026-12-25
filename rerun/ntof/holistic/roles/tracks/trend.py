"""trend.py -- per acquisition: P(gated track in the arm | wall AND plastic of the arm fired), >= 25 ms; outliers against the run's median, and steps between consecutive acquisitions."""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
t=pd.read_parquet('cache/t2_tag.parquet'); t['hh']=t.tag.map(lambda s:(pd.Timestamp('20'+s[:2]+'-'+s[2:4]+'-'+s[4:6])-pd.Timestamp('2026-07-26')).total_seconds()/3600+int(s[7:9])+int(s[10:12])/60)+t.tag.str[-3:].astype(int)*.084
t=t[t.den>=300]; t['e']=t.own_ev/t.den; t['s']=np.sqrt(t.e*(1-t.e)/t.den)
print('per-arm: median eff, scatter/stat within runs')
f,ax=plt.subplots(4,1,figsize=(10,9),sharex=True)
for i,(a,g) in enumerate(t.groupby('arm')):
    g=g.sort_values('hh'); m=g.groupby('run').e.transform('median'); z=(g.e-m)/g.s; lm=g.e.rolling(9,center=True,min_periods=3).median(); zl=(g.e-lm)/g.s
    print(a,'eff %.3f'%g.e.median(),'rms z about run median %.2f, about 9-point median %.2f'%(1.4826*abs(z).median(),1.4826*abs(zl).median()),'n tags',len(g),'|zl|>5:',(abs(zl)>5).sum()); b=g[abs(zl)>5].assign(zl=zl[abs(zl)>5],lm=lm)[['tag','run','den','e','lm','zl','q_total','x_q_u90']]; print(b.round(3).head(25).to_string())
    ax[i].errorbar(g.hh/24,g.e,g.s,fmt='.',ms=2,lw=.5,color='#4477aa'); ax[i].set_ylabel(f'{a}: track fraction'); ax[i].grid(alpha=.3); q=g.e.quantile([.01,.99]); ax[i].set_ylim(q.iloc[0]*.8,q.iloc[1]*1.15)
ax[-1].set_xlabel('days since 26 July 2026'); f.tight_layout(); f.savefig('fig_eff_time.png',dpi=110)
