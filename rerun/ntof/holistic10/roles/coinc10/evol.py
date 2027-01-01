"""evol.py -- without simulated partners: share(t) = (1-F) s_e + F s_M with F(t) = 1 - 1/ratio of gamma10/hard_time.csv in four time windows; 12B part removed. gives s_M and s_e from data alone (per target, and 3He + B4C + none together) -> evol.csv"""
from cmpa import *; h=pd.read_csv('../gamma10/hard_time.csv'); TW=[(1.01,3.),(3.,6.),(6.,11.),(11.,20.)]; NL,QL,sL,eL=data([224570],slice(4,5)); O=[]; allA=[]
for p in RUNS:
    q=h[h.target==p]; F=[];Y=[];E=[]
    for i,(a,b) in enumerate(TW):
        N,Q,s,e=data(RUNS[p],slice(i,i+1)); fb=B12F[p]*NL/QL*ex(a,b)/ex(40,79)/(N/Q); k=np.array([max(0,min(b,y)-max(a,x))/(y-x) for x,y in zip(q.lo,q.hi)]); F.append(1-(k*q.g4).sum()/(k*q.data).sum()); Y.append(M9@((s-fb*sL)/(1-fb))); E.append((M9@e**2)**.5/(1-fb))
    F,Y,E=map(np.array,(F,Y,E)); print(p,'F(t)',F.round(2))
    for j,k in enumerate(SUM):
        A=np.c_[1-F,F]/E[:,j:j+1]; C=np.linalg.inv(A.T@A); x=C@A.T@(Y[:,j]/E[:,j]); O.append(dict(target=p,q=k,expl=100*x[0],e1=100*C[0,0]**.5,miss=100*x[1],e2=100*C[1,1]**.5,chi2=((Y[:,j]-(1-F)*x[0]-F*x[1])**2/E[:,j]**2).sum(),**{f't{i}':100*v for i,v in enumerate(Y[:,j])}))
O=pd.DataFrame(O); O.to_csv('evol.csv',index=False); print(O.round(2).to_string())
