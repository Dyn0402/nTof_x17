import numpy as np,pandas as pd
from v0 import fit
S=pd.read_csv('sparks.csv'); S=S[(S.run>=84)&(S.dip>3)]; st=S.t.to_numpy()
H=pd.read_parquet('cache/hv.parquet',columns=['t','B_r_imon']).sort_values('t'); ht=H.t.to_numpy(); ci=np.r_[0,np.cumsum(H.B_r_imon.fillna(2.13).clip(0,20)-2.13)]
B=pd.read_parquet('cache/bunch.parquet').sort_values('t'); bt=B.t.to_numpy()+.5; cp=np.r_[0,np.cumsum(B.pi.to_numpy())]/1e13
d=pd.read_parquet('cache/v0.parquet',columns=['run','t','s','x_local','x_w']); d=d[(d.s>=0)&(d.s<1500)&(d.x_local.abs()<130)]; i=np.searchsorted(st,d.t.to_numpy()+1.5,'right')-1; a=st[i]; b=d.t.to_numpy()
j0,j1=np.searchsorted(ht,a),np.searchsorted(ht,b+2); d['I']=(ci[j1]-ci[j0])/np.maximum(j1-j0,1); d['P']=cp[np.searchsorted(bt,b)]-cp[np.searchsorted(bt,a)]; d['rate']=d.P/d.s.clip(1)
d.to_parquet('cache/ileak.parquet')
if __name__=='__main__':
    print(d.groupby('run').I.median().round(2).to_dict()); q=[-.1,.1,.6,1.2,1.8,2.6,5]
    for lo,hi in ((0,10),(10,20),(20,30),(30,45),(45,60),(60,90),(90,120),(120,180),(180,240),(240,360),(360,600),(600,900),(900,1500)):
        o=[]
        for u,v in zip(q[:-1],q[1:]):
            g=d[(d.s>=lo)&(d.s<hi)&(d.I>=u)&(d.I<v)]
            if len(g)<80: o.append(f'   --  ({len(g)})'); continue
            f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); o.append(f'{f[0]*239.1:5.1f}+-{f[3]*239.1:.1f}({len(g)})')
        print(f'{lo:4}-{hi:4}',' | '.join(o))
    z=d[(d.I<.1)]; print('floor-current runs, by proton rate'); 
    for lo,hi in ((30,60),(60,120),(120,240),(240,480),(480,900)):
        o=[]
        for u,v in ((0,.1),(.1,.16),(.16,.19),(.19,.25)):
            g=z[(z.s>=lo)&(z.s<hi)&(z.rate>=u)&(z.rate<v)]
            if len(g)<80: o.append(f'   --  ({len(g)})'); continue
            f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); o.append(f'{f[0]*239.1:5.1f}+-{f[3]*239.1:.1f}({len(g)})')
        print(lo,hi,' | '.join(o))
