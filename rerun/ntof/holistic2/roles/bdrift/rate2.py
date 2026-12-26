import numpy as np,pandas as pd
from v0 import fit
S=pd.read_csv('sparks.csv'); S=S[(S.run>=84)&(S.dip>3)]; st=S.t.to_numpy()
B=pd.read_parquet('cache/bunch.parquet').sort_values('t'); bt=B.t.to_numpy()+.5; cp=np.r_[0,np.cumsum(B.pi.to_numpy())]/1e13
P=lambda t:cp[np.searchsorted(bt,t)]
d=pd.read_parquet('cache/b.parquet',columns=['run','cos','t','ms','x_local','y_local','x_w','y_w','wall_B']); d=d[~d.cos&(d.ms>20)&d.wall_B&d.t.notna()&(d.x_local.abs()<130)]; i=np.searchsorted(st,d.t.to_numpy()+1.5,'right')-1; d=d[i>=0]; i=i[i>=0]; d['s']=d.t-st[i]; d['P']=P(d.t.to_numpy())-P(st[i]); d=d[(d.s>30)&(d.s<900)]; d['rate']=d.P/d.s
for lo,hi in ((30,60),(60,90),(90,120),(120,180),(180,300),(300,600)):
    o=[]
    for a,b in ((0,.05),(.05,.1),(.1,.14),(.14,.18),(.18,.2),(.2,.25)):
        g=d[(d.s>=lo)&(d.s<hi)&(d.rate>=a)&(d.rate<b)]
        if len(g)<60: o.append(f' -- ({len(g)})  '); continue
        f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); o.append(f'{f[0]*239.1:5.1f}+-{f[3]*239.1:.1f}({len(g)})')
    print(lo,hi,' | '.join(o))
# cosmics: |w| scale of B in beam-off runs against time since the run start / last beam
E=pd.read_parquet('cache/hv.parquet',columns=['t','B_d_v0','run'])
c=pd.read_parquet('cache/b.parquet',columns=['run','sub','cos','t','x_w','y_w','x_local','y_local','x_q_sum','x_q_u90']); c=c[c.cos&c.t.notna()]
lastp=bt[B.pi.to_numpy()>1e12]; c['sb']=c.t-lastp[np.maximum(np.searchsorted(lastp,c.t.to_numpy())-1,0)]
for r,g in c.groupby('run'):
    if len(g)<800: continue
    q=pd.qcut(g.sb,min(8,len(g)//400),duplicates='drop'); print(r,len(g),'spark dips',((st>g.t.min())&(st<g.t.max())).sum(),' '.join(f'[{h.sb.mean()/60:.0f}min n{len(h)} w68 {np.quantile(abs(h.x_w),.68)*1000:.1f}/{np.quantile(abs(h.y_w),.68)*1000:.1f} q{h.x_q_sum.median():.0f}]' for _,h in g.groupby(q,observed=True)))
