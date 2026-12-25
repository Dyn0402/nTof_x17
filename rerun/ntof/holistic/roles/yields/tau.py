"""tau.py -- 12B lifetime from emulated triggers (no dead time), all 3He production runs; systematic variations; per arm, energy, epoch, pulse class"""
from fit2 import *; import pandas as pd
import combo
T_,S_,B_=combo.load(); PT1=np.ones(4)
def hist(sel=lambda T:np.ones(len(T),bool),runs=None,B=B,bk=None):
    T,S,b=T_,S_,B_
    if runs is not None: T,S,b=T[T.run.isin(runs)],S[S.run.isin(runs)],b[b.run.isin(runs)]
    if bk is not None:
        b=b[bk(b)]; key=set(zip(b.run,b.bunch)); f=lambda x:x[(x.run*100000+x.bunch).isin(b.run*100000+b.bunch)]; T,S=f(T),f(S)
    h=np.histogram(T.t[sel(T)],B)[0]; s=np.histogram(S.t[sel(S)],B)[0]; return h-s,np.sqrt(h+s+1),b.q.sum(),len(b)
C={r:0 for r in sorted(B_.run.unique())}
if __name__=='__main__':
    print(len(C),'runs',len(B_),'bunches Q',B_.q.sum())
    from scipy.optimize import least_squares
    b=np.r_[np.arange(4,25,1.),np.arange(25,80,1.)]
    def tf(y,e,Q,nb,lo,cos,dd=(.0,.268),kind='two'):
        m=b[:-1]>=lo; w=np.diff(b)*1e-3*nb; S1=shape(b,.5); S2=[shape(b/(1+x),0.) for x in dd]
        def mod(p): 
            N=np.abs(p[0])*(np.exp(-b[:-1]/p[1])-np.exp(-b[1:]/p[1])); c=(p[2] if cos is None else cos)*w; h=np.abs(p[3])*S1+sum(np.abs(p[4+i])*x for i,x in enumerate(S2)) if lo<25 else np.abs(p[3])*(b[:-1]/25.)**-4.; return N*Q+c+h*Q
        fr=[0,1]+([2] if cos is None else [])+([3,4,5] if lo<25 else [3]); p0=np.array([90.,29.,24.,1e-5,1e-5,1e-5]) if lo<25 else np.array([90.,29.,24.,.05,0,0])
        def res(x): p=p0.copy(); p[fr]=x*np.where(p0[fr]==0,1,p0[fr]); mu=mod(p); return ((mu-y)/np.sqrt(np.maximum(mu,1)+(.01*mu*(b[:-1]<25))**2))[m]
        o=least_squares(res,np.ones(len(fr)),bounds=([0]*len(fr),[50]*len(fr))); cv=np.linalg.pinv(o.jac.T@o.jac); return o.x[1]*29,cv[1,1]**.5*29,o.x[0]*90,(o.x[2]*24 if cos is None else cos),(cv[2,2]**.5*24 if cos is None else 0),2*o.cost,m.sum()-len(fr)
    rows=[]
    def go(lab,sel=lambda T:np.ones(len(T),bool),runs=None,cf=1.,bk=None,los=((6,None),(10,None),(25,None),(30,None),(30,23.46))):
        y,e,Q,nb=hist(sel,runs,b,bk)
        for lo,c in los:
            t=tf(y,e,Q,nb,lo,None if c is None else c*cf); rows.append(dict(sample=lab,start=lo,cosm_fixed=c is not None,tau=t[0],err=t[1],N12=t[2],const=t[3],const_err=t[4],chi2=t[5],ndf=t[6]))
    go('all')
    for a in range(4): go('arm '+ARM[a],lambda T,a=a:T.arm==a,None,.25,los=((10,None),(25,None),(30,5.87*4)))
    for n,(l,h) in dict(low=(1.,1.5),mid=(1.5,2.2),high=(2.2,99)).items(): go('plastic x edge %s-%s'%(l,h),lambda T,l=l,h=h:(T.pe>=l)&(T.pe<h),None,1.,los=((10,None),(25,None)))
    rr=sorted(C); 
    for i in range(3): go('runs %d-%d'%(rr[i*len(rr)//3],rr[(i+1)*len(rr)//3-1]),runs=set(rr[i*len(rr)//3:(i+1)*len(rr)//3]),los=((10,None),(30,23.46)))
    go('dedicated',bk=lambda b:b.q>.86,los=((10,None),(30,23.46))); go('parasitic',bk=lambda b:b.q<=.86,los=((10,None),(30,23.46)))
    R=pd.DataFrame(rows); R.to_csv(D+'tau.csv',index=False); print(R.round(2).to_string())
