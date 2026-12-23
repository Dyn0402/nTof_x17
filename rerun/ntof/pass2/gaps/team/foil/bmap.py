"""bmap.py -- bench T map of D (and C, A) from ALL cosmics of the bench runs with the same column code, next to the n_TOF map. Runs are scaled to their own median inside the cells common to all."""
from fl import *; import json; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=H.parents[1]/'bench'
def ev(f,cmin=.5):
    z=np.load(f,allow_pickle=True); key=lambda p: {(a,int(b)):i for i,(a,b) in enumerate(zip(z[f'{p}_tag'],z[f'{p}_eid']))}
    a,b=key('x'),key('y'); c=[k for k in a if k in b]; i=np.array([a[k] for k in c]); j=np.array([b[k] for k in c])
    q={f'x_{k}':z[f'x_{k}'][i] for k in ('nsig','ncl','cen','sat','S','rms')}; q.update({f'y_{k}':z[f'y_{k}'][j] for k in ('nsig','ncl','cen','sat','S','rms')})
    X,Y=q['x_S'].astype(float),q['y_S'].astype(float); n=lambda S:(S-S.mean(1,keepdims=True))/np.maximum(S.std(1,keepdims=True),1e-9)
    cc=(n(X)*n(Y)).mean(1); k=~q['x_sat'].astype(bool)&~q['y_sat'].astype(bool)&(q['x_nsig']>=4)&(q['y_nsig']>=4)&(q['x_ncl']==1)&(q['y_ncl']==1)&(cc>cmin)
    return dict(X=X[k]/X[k].max(1,keepdims=True),Y=Y[k]/Y[k].max(1,keepdims=True),u=199.29-q['x_cen'][k],v=q['y_cen'][k]-199.29),len(c)
if __name__=='__main__':
    for f in sorted(B.glob('*/mx17_*/col.npz')):
        d,n=ev(f); G=fitter({'3':'A','6':'C','7':'D'}[f.parent.name[-1]],d['X'].shape[1])
        print(f.parts[-3],f.parent.name,'both',n,'clean',len(d['u']),'ns',d['X'].shape[1],'T',G.fit(np.median(d['X'],0))[:2],G.fit(np.median(d['Y'],0))[:2],np.histogram(d['u'],np.arange(-200,201,50))[0],np.histogram(d['v'],np.arange(-200,201,50))[0])
