"""clean.py -- how well does 'the same column in X and Y' (correlation of the two strip sums) remove noise clusters, and does it move T? cells of 25 mm in D"""
from fl import *; import pandas as pd
for arm in 'DC':
    z=np.load(H/f'cos_{arm}.npz'); G=fitter(arm)
    X,Y=z['x_S'].astype(float),z['y_S'].astype(float)
    n=lambda S:(S-S.mean(1,keepdims=True))/np.maximum(S.std(1,keepdims=True),1e-9)
    c=(n(X)*n(Y)).mean(1); ok=(z['x_sat']==0)&(z['y_sat']==0)&(z['x_nsig']>=4)&(z['y_nsig']>=4)
    u,v=199.29-z['x_cen'],z['y_cen']-199.29
    print(arm,len(c),'ok',ok.sum(),'corr quantiles',np.quantile(c[ok],[.05,.1,.2,.3,.5,.8]).round(2))
    good=(u>-115)&(u<0)&(v>20)
    for lo in (-1,.5,.7,.8,.9,.95):
        k=ok&(c>lo); q=k&good; print(lo,k.sum(),'T good region x,y',G.fit(med(X[q]))[1],G.fit(med(Y[q]))[1], 'n',q.sum())
    if arm=='D':
        F=np.arange(-200,201,25.); print('kept corr>0.8 / all, 25 mm cells, rows v from top, cols u')
        a=np.histogram2d(v[ok],u[ok],[F,F])[0]; b=np.histogram2d(v[ok&(c>.8)],u[ok&(c>.8)],[F,F])[0]
        for i in range(15,-1,-1): print(f'{F[i]+12.5:7.1f}',' '.join(f'{int(b[i,j]):4d}/{int(a[i,j]):<4d}' for j in range(16)))
