"""quick look with early's own histograms: SCL 1.2 against 1.0, per period"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/early'); from times import *
X={c:load(G[c]) for c in('none','B4C','3He','3He prod')}; g=gains(X,X['3He prod'],list(MV),MV); print({c:[round(g[c,k][1],3) for k in MV] for c in X}); TE,AE=X['none'][3:5]; i,j,l,m=np.searchsorted(TE,[.99,19.9,31.9,63.]); print(TE[[i,j,l,m]])
ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); fl=ex(TE[i],TE[j])/ex(TE[l],TE[m]); F=dict(none=.154,B4C=.314,**{'3He':.9,'3He prod':1.})
for s in(1.2,1.0):
  for c in X:
    C=lambda q,a,b,u,v:np.array([np.diff(cum(X[q][1][k][:,u:v].sum((0,1)),AE/(MV[k]*s*g[q,k][1]),np.array([a,b])))[0] for k in MV])/X[q][2].sum()
    print(s,c,[round((C(c,a,b,i,j)-F[c]*fl*C('3He prod',a,b,l,m)).sum()) for a,b in((1,1.75),(3,7))],'12B part',[round((F[c]*fl*C('3He prod',a,b,l,m)).sum()) for a,b in((1,1.75),(3,7))])
