"""pairs.py -- how many tracks and pairs B adds, by velocity class (all beam runs; hv state known).  Two-arm pair = gated track in B and in another chamber in the same event, both pointing within 40 mm of the capsule axis."""
import numpy as np,pandas as pd
NAME=['V: < 3','V: 3-5','IV: 5-8','III: 8-14','II: 14-24','I: > 24']
b=pd.read_parquet('cache/bc.parquet',columns=['run','tag','ev','ti','ms','c','v','pt','tx','ty','x_local','y_local','coinc_B','wall_B','x_t0','y_t0']); W=dict(A=(5,239.6),C=(28,239.1),D=(20,239.1)); R=[]
o={}
for a,(w,L) in W.items():
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','tag','ev','ms','x_local','y_local','tanx','tany',f'wall_{a}'],filters=[('ms','>=',12),('run','>=',79)]); d=d[((d.x_local-w-L*d.tanx)/np.hypot(1,d.tanx)).abs()<40]; o[a]=d
def rep(mask,lab,pl):
    g=b[mask]; r=dict(sample=lab,tracks_pointing=int(g.pt.sum()))
    for a in 'ACD':
        d=o[a]; d=d[(d.ms>=26)] if a=='D' else d; m=g[g.pt].merge(d[['tag','ev','x_local']].rename(columns=dict(x_local='xa')),on=['tag','ev']); r['pairs_B'+a]=m[['tag','ev']].drop_duplicates().shape[0]
        # angle not needed for B: position-only pairs
        m2=g.merge(d[['tag','ev']],on=['tag','ev']); r['posonly_B'+a]=m2[['tag','ev']].drop_duplicates().shape[0]
    q=g[g.pt].groupby(['tag','ev']).size(); r['same_chamber']=int((q>=2).sum()); R.append(r)
for ml,mn in (('12-25 ms',(b.ms>=12)&(b.ms<25)),('>=25 ms',b.ms>=25)):
    for c in range(5,-1,-1): rep(mn&(b.c==c),NAME[c]+' '+ml,1)
P=pd.DataFrame(R); pd.set_option('display.width',250); print(P.to_string()); P.to_csv('pairs.csv',index=False)
for t0 in (12,25):
    k=lambda x,y: x[x.ms>=t0].merge(y[y.ms>=t0][['tag','ev']],on=['tag','ev'])[['tag','ev']].drop_duplicates().shape[0]
    print('reference >=',t0,'ms: AC',k(o['A'],o['C']),'AD(>=26)',k(o['A'],o['D'][o['D'].ms>=26]),'CD(>=26)',k(o['C'],o['D'][o['D'].ms>=26]),'A tracks',(o['A'].ms>=t0).sum(),'C',(o['C'].ms>=t0).sum(),'D',(o['D'].ms>=max(t0,26)).sum())
