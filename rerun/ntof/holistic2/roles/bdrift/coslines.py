"""coslines.py -- beam-off muons through B and D: B's velocity from the line slope of the OTHER view (sliding window), then resolution of B's tangent."""
import numpy as np,pandas as pd; from v0 import fit
b=pd.read_parquet('cache/b.parquet'); b=b[b.cos&b.t.notna()].drop(columns=['tanx','tany']); D=pd.read_parquet('cache/trk_D.parquet',columns=['tag','ev','x_local','y_local','tanx','tany','gated'],filters=[('gated','==',True)]).drop(columns='gated')
m=b.merge(D,on=['tag','ev'],suffixes=('','_D')); m['lx']=((m.x_local-15.75)-(15.5-m.x_local_D))/478.2; m['ly']=(m.y_local-m.y_local_D)/478.2; m=m[((m.tanx-m.lx).abs()<.1)&((m.tany+m.ly).abs()<.1)].sort_values('t'); m['ux']=m.x_w*1000; m['uy']=-m.y_w*1000
print(len(m),m.groupby('run').size().to_dict()); vg=np.linspace(1.5,45,300); m['vx']=np.nan; m['vy']=np.nan; T=m.t.to_numpy(); out=[]
def best(l,w):
    if len(l)<4: return np.nan
    r=abs(w[None]-vg[:,None]*l[None]); return vg[np.argmin(np.minimum(r,4).sum(1))]
for i,(t,r) in enumerate(zip(T,m.run)):
    h=240 if r in(89,103,119,111) else 900; a,z=np.searchsorted(T,[t-h,t+h]); k=np.arange(a,z); k=k[k!=i]
    m.iat[i,m.columns.get_loc('vx')]=best(m.lx.to_numpy()[k],m.ux.to_numpy()[k]); m.iat[i,m.columns.get_loc('vy')]=best(m.ly.to_numpy()[k],m.uy.to_numpy()[k])
m.to_parquet('cache/coslines.parquet'); g=m.groupby('run'); print(pd.DataFrame(dict(n=g.size(),vx=g.vx.median(),vx90=g.vx.quantile(.9),vy=g.vy.median(),vy90=g.vy.quantile(.9))).round(1).to_string()); print('vx-vy corr',m[['vx','vy']].corr().iloc[0,1])
for lo,hi in ((22,45),(16,22),(11,16),(7,11),(4,7)):
    for p,o in (('x','y'),('y','x')):
        q=m[(m['v'+o]>=lo)&(m['v'+o]<hi)]; 
        if len(q)<40: continue
        l=q['l'+p].to_numpy(float); t=(q['u'+p]/q['v'+o]).to_numpy(float); f=fit(l,t); r=t-l; o1=[f'{np.median(abs((t-f[0]*l-f[1])[(abs(l)>=a)&(abs(l)<c)]))*1.483:.3f}({((abs(l)>=a)&(abs(l)<c)).sum()})' for a,c in((0,.1),(.1,.25),(.25,.5))]; print(f'v {lo}-{hi} {p}: n={len(q)} slope {f[0]:.3f}+-{f[3]:.3f} off {f[1]:.3f} sigma by |tan| 0-.1,.1-.25,.25-.5: {o1}')
