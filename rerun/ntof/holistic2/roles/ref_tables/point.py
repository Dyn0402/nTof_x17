"""point.py -- pointing slope with bootstrap errors: velocity bins, classes, time since recharge; A and C bare and smeared to the spread of B"""
import pandas as pd,numpy as np,warnings; warnings.simplefilter('ignore')
s68=lambda r:(np.quantile(r,.84)-np.quantile(r,.16))/2; rng=np.random.default_rng(5)
W=pd.read_parquet('cache/wall.parquet'); W=W[(W.tx.abs()<.5)&(W.ty.abs()<.5)&(W.y_local.abs()<150)&(W.x_local.abs()<130)&(W.t_since_flash_ns>26e6)]; W=W[(W.arm!='B')|W.b_clean.fillna(False).astype(bool)]
def pf(x,t):
    a,b=np.polyfit(x,t,1)
    for _ in range(12): r=t-a*x-b; k=abs(r-np.median(r))<2*s68(r); a,b=np.polyfit(x[k],t[k],1)
    return a*239.3,s68(t-a*x-b)
def row(l,d,sm=0):
    x=d.x_local.to_numpy(float); t=d.tx.to_numpy(float)+(rng.normal(0,sm,len(d)) if sm else 0); v=pf(x,t); b=[pf(x[i],t[i])[0] for i in (rng.integers(0,len(x),len(x)) for _ in range(25))]; O.append((l,len(d),v[0],np.std(b),v[1]))
O=[]; B=W[W.arm=='B']; G=B[B.b_quality.isin(['I','II','III'])]
for a in 'AC':
    for sm in (0,.05): row(f'{a} smear {sm}',W[W.arm==a].sample(100000,random_state=1),sm)
for c in ('I','II','III','IV'): row('B '+c,B[B.b_quality==c])
for l,h in ((8,10),(10,14),(14,18),(18,24),(24,40)): row(f'B v {l}-{h}',G[G.b_v_state.between(l,h)])
for l,h in ((0,2),(2,20),(20,80),(80,320),(320,1e5)): row(f'B recharge {l:g}-{h:g} s',G[(G.b_since_recharge_s>=l)&(G.b_since_recharge_s<h)])
for c in ('II','III'):
    for l,h in ((2,80),(320,1e5)): row(f'B {c} recharge {l:g}-{h:g} s',G[(G.b_quality==c)&(G.b_since_recharge_s>=l)&(G.b_since_recharge_s<h)])
O=pd.DataFrame(O,columns='sample n slope e spread'.split()); print(O.round(4).to_string()); O.to_csv('b_point.csv',index=False)
