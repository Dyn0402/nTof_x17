"""pbf.py -- lead filter runs (224470,473,474) against the 3He runs before them (same gain): ratio per proton, per arm and time -> pbfilter.csv"""
from b4c import *; import pandas as pd
X=np.array([1,1.5,2,3,4,6,8,10,12,15,17.5,20.]); a=runs([224470,224473,224474],X); b=runs([224458,224460,224462,224464,224467] if os.path.exists(D+'coinc/pairs_224458.npz') else [224457,224462,224464,224467],X); T=[]
for i in(None,0,1,2,3):
    f=lambda z:(z[0].sum(0) if i is None else z[0][i])/z[2]; g=lambda z:((z[1]**2).sum(0)**.5 if i is None else z[1][i])/z[2]; r=f(a)/f(b); e=r*np.hypot(g(a)/f(a),g(b)/f(b)); print('all' if i is None else ARM[i],'Pb/no Pb',r.round(3),'+-',e.round(3)); T.append(pd.DataFrame(dict(arm='all' if i is None else ARM[i],t0=X[:-1],t1=X[1:],ratio=r,err=e)))
pd.concat(T).to_csv(D+'pbfilter.csv',index=False)
y=(a[0].sum(0)/a[2])/(b[0].sum(0)/b[2]); 
def f12(z): return 0
for n,(z) in(('Pb',a),('no Pb',b)):
    P=z[0].sum(0)/z[2]; e=np.sqrt((z[1]**2).sum(0))/z[2]; m=X[:-1]>=3; from scipy.optimize import nnls; A=np.stack([shape(X,.5)+0*X[:-1],shape(X/1.12,0.),np.exp(-X[:-1]/29.14)-np.exp(-X[1:]/29.14)],1)[m]; n_=A.sum(0); A2=np.stack([A[:,0]/n_[0]*.1+A[:,1]/n_[1]*.9,A[:,2]],1); E=np.hypot(e[m],.03*P[m]); x,r=nnls(A2/E[:,None],(P[m]-23.46e-3*np.diff(X)[m]*len(z)*0)/E); C=np.sqrt(np.diag(np.linalg.inv((A2/E[:,None]).T@(A2/E[:,None])))); print(n,'capture part %.1f+-%.1f, 12B %.1f+-%.1f, chi2 %.0f/%d'%(x[0],C[0],x[1],C[1],r**2,m.sum()-2))
