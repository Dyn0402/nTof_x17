import numpy as np
for s in('jn','b4h','w20'):
    x=np.load(f'room2/sim_{s}.npz'); q=(x['t']>1.0079e6)&(x['t']<20.4e6)&(x['kind']!=3)
    for a,b in((1,1.75),(3,7)):
        m=q&(x['e']>a)&(x['e']<b); w=x['w'][m]; k=x['kind'][m]*1000+x['Z'][m]; u=np.unique(k); v=sorted(((w[k==i].sum()/w.sum(),int(i)) for i in u),reverse=True)[:9]; print(s,(a,b),round(w.sum()),[(i,round(float(f),3)) for f,i in v])
