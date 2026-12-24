import numpy as np,pandas as pd,itertools
from quote import load; from load import leptons
E=[0,12,24,40,80,500]; eps={'A':[0,.14,.46,.57,.57],'C':[0,.03,.41,.54,.63]}
def sep(L,wm=35.1):
    out=[]
    for _,g in L.groupby(['eventID','armID']):
        if len(g)<2: continue
        x,y=g.iloc[0],g.iloc[1]; out.append((max(abs(x.u+x.tu*(wm-x.w)-y.u-y.tu*(wm-y.w)),abs(x.v+x.tv*(wm-x.w)-y.v-y.tv*(wm-y.w))),min(x.ke,y.ke)))
    return np.array(out)
n,L,C=load('b12_'); f=(C.wall>=.285)&(C.plas>=3.2); L=L[L.eventID.isin(C[f].eventID)&(L.tu.abs()<.5)&(L.tv.abs()<.5)]
a=sep(L); h=np.histogram(a[:,0],E)[0]/len(a); print('12B: n',len(a),'separation shares',h.round(3),'delta KE quantiles MeV',np.quantile(a[:,1],[.1,.25,.5,.75,.9]).round(2)); print({c:round(float((h*np.array(v)).sum()),3) for c,v in eps.items()})
P=pd.read_parquet('pairs_trig_all4.parquet'); q=P[P.cls=='delta']; h=np.histogram(q.d,E)[0]/len(q); print('capture own-delta: n',len(q),h.round(3),'KE',np.quantile(np.minimum(q.ke1,q.ke2),[.1,.25,.5,.75,.9]).round(2),{c:round(float((h*np.array(v)).sum()),3) for c,v in eps.items()})
