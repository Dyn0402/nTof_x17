# wall times of A and C for all A-C lines with a match on the n_TOF clock (own selection of lines, both wall ends within 25 ns of each other)
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from ntof_cosmics import clock_match as CM
import uproot,numpy as np,pandas as pd
j=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic9/refjura/clock_in.parquet'); R=[]
for n,g in j.groupby('ntof'):
    W={a:[] for a in 'AC'}; bs=set(g.bunch.astype(int))
    for f in CM._parts(int(n)):
        with uproot.open(f) as F:
            for a in 'AC':
                q=F['WAL'+a].arrays(['BunchNumber','detn','amp','tof'],library='pd'); W[a].append(q[q.BunchNumber.isin(bs)])
    W={a:pd.concat(w) for a,w in W.items()}
    for r in g.itertuples():
        o=dict(sy=r.sy,el=r.el,r=r.r,ntof=n)
        for a in 'AC':
            w=W[a]; w=w[(w.BunchNumber==int(r.bunch))&((w.tof-r.tof).abs()<150)]; best=(0,np.nan)
            for k in range(4):
                x,y=w[w.detn==2*k+1],w[w.detn==2*k+2]
                if len(x) and len(y):
                    x,y=x.loc[x.amp.idxmax()],y.loc[y.amp.idxmax()]
                    if abs(x.tof-y.tof)<25 and x.amp+y.amp>best[0]: best=(x.amp+y.amp,(x.tof+y.tof)/2)
            o['t'+a]=best[1]
        R.append(o)
R=pd.DataFrame(R); R.to_csv('/media/ucla/work/ntof_pass2/holistic9/refjura/clock.csv',index=False); k=R.dropna().copy(); k['dt']=k.tA-k.tC; k=k[k.dt.abs()<12]; off=(k.dt[k.sy>.15].median()+k.dt[k.sy<-.15].median())/2; k['q']=-(k.dt-off)*np.sign(k.sy)   # >0: higher end first
print('lines',len(R),'both walls',len(k),'offset %.2f'%off)
for lo,hi in((0,4),(4,8.5),(8.5,15),(15,30),(0,30)):
    z=k[(k.el>=lo)&(k.el<hi)]
    for s,l in((1,'E'),(-1,'W')): y=z[z.sy*s>0].q; print(lo,hi,l,'n',len(y),'higher end first',int((y>0).sum()),'median %.2f ns'%y.median() if len(y) else '', 'worst',np.round(np.sort(y)[:4],2))
