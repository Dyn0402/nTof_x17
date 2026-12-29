"""rival.py -- rivals of the wandered-neutron fit: a) P,W ; b) P,edge factor, W=1 ; c) P,tilt, W=1 ; d) P,W,edge factor. cut 1 ms -> rival.csv"""
from wfit import *
from scipy.optimize import minimize
tc=np.sqrt(T[1:]*T[:-1]); R=[]
for p in PERS:
    O=split(p,1.)
    for k in WN:
        d,v,e,ve=D(p,k); A,B=O[k][0].sum(1); vA,vB=O[k][1].sum(1)
        def chi(P,W,H,a):
            u=P*(tc/10)**a; m=u*A+W*B+H*e; return ((d-m)**2/(v+u*u*vA+W*W*vB+H*H*ve)).sum()
        for n,f,x0 in(('a P W',lambda x:(x[0],x[1],1,0),(1.5,.5)),('b P edge',lambda x:(x[0],1,x[1],0),(1.5,1)),('c P tilt',lambda x:(x[0],1,1,x[1]),(1.5,0)),('d P W edge',lambda x:(x[0],x[1],x[2],0),(1.5,.5,1)),('e P W tilt',lambda x:(x[0],x[1],1,x[2]),(1.5,.5,0))):
            r=minimize(lambda x:chi(*f(x)),x0,method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-4,fatol=1e-3)); q=f(r.x); R.append(dict(per=p,win=k,model=n,P=q[0],W=q[1],edge=q[2],tilt=q[3],chi2=r.fun,ndf=9-len(x0)))
    print(p,'edge share',{k:(D(p,k)[2]/D(p,k)[0]).round(2).tolist() for k in('soft','hard')})
R=pd.DataFrame(R); R.to_csv('rival.csv',index=False); print(R[R.win!='e25_3'].round(2).to_string())
