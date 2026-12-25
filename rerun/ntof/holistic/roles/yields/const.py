"""const.py -- 12B lifetime fixed at 29.14 ms: how large is the slow part (rate that does not fall in 80 ms) above cosmics?  Poisson fit from t0 to 79 ms; capture tail from the shape of the flux (black at d) normalised at 8-12 ms, or free"""
from tau import *; from scipy.optimize import minimize
SL=shape(np.arange(1,79.51,.5),0.)
def lf(sel=lambda T:np.ones(len(T),bool),runs=None,bk=None,lo=25,cos=23.46,tau=29.14,cap=True,free='c',d=.115,arm=1.,extra=None):
    b=np.arange(lo,79.1,1.); y,e,Q,nb=hist(sel,runs,b,bk); w=np.diff(b)*1e-3*nb
    y8,e8,_,_=hist(sel,runs,np.array([8.,12.]),bk); S=shape(np.r_[8.,12.]/(1+d),0.)[0]; tail=shape(b/(1+d),0.)
    def mod(p):
        N,c,ta=p; B1=np.exp(-b[:-1]/ta)-np.exp(-b[1:]/ta); n8=max(y8[0]-N*Q*(np.exp(-8/ta)-np.exp(-12/ta)),0) if cap else 0
        return N*Q*B1+(cos*arm)*w+c*w+n8*tail/S
    def nll(x):
        p=[x[0]*90*arm,0.,tau]; 
        if 'c' in free: p[1]=x[1]*10
        if 't' in free: p[2]=x[-1]*29
        m=np.maximum(mod(p),1e-6); return (m-y*np.log(m)).sum()
    x0=[1.]+([.5] if 'c' in free else [])+([1.] if 't' in free else []); o=minimize(nll,x0,method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-4,maxiter=4000)); x=o.x
    H=np.zeros((len(x),)*2); h=np.array([.01,.1,.01][:len(x)]) if free!='t' else np.array([.01,.01])
    if free=='ct': h=np.array([.01,.1,.01])
    I=np.eye(len(x))
    for i in range(len(x)):
        for j in range(len(x)): H[i,j]=(nll(x+I[i]*h[i]+I[j]*h[j])-nll(x+I[i]*h[i]-I[j]*h[j])-nll(x-I[i]*h[i]+I[j]*h[j])+nll(x-I[i]*h[i]-I[j]*h[j]))/4/h[i]/h[j]
    cv=np.linalg.inv(H)**.5 if len(x)==1 else np.sqrt(np.diag(np.linalg.inv(H))); p=[x[0]*90*arm,x[1]*10 if 'c' in free else 0,x[-1]*29 if 't' in free else tau]; m=mod(p); return p,cv,((y-m)**2/np.maximum(m,1)).sum(),len(y)-len(x),(m,y,b,Q,nb)
if __name__=='__main__':
    for lo in(20,25,30,35):
        for cap in(True,False):
            r=lf(lo=lo,cap=cap); t=lf(lo=lo,cap=cap,free='t'); print(f'start {lo} capture tail {cap}: tau fixed -> slow part {r[0][1]:.1f}+-{r[1][1]*10:.1f} Hz (N {r[0][0]:.2f}+-{r[1][0]*90:.2f}) chi2 {r[2]:.0f}/{r[3]} | no slow part -> tau {t[0][2]:.2f}+-{t[1][-1]*29:.2f} chi2 {t[2]:.0f}/{t[3]}')
    for a in range(4): r=lf(lambda T:T.arm==a,lo=25,arm=.25); print('arm',ARM[a],f'slow {r[0][1]:.1f}+-{r[1][1]*10:.1f} Hz  N {r[0][0]:.2f}')
    for n,k in(('dedicated',lambda b:b.q>.86),('parasitic',lambda b:b.q<=.86)): r=lf(bk=k,lo=25); print(n,f'slow {r[0][1]:.1f}+-{r[1][1]*10:.1f} Hz per pulse, mean q {r[4][3]/r[4][4]:.2f}')
    for l,h in((1,1.5),(1.5,2.2),(2.2,99)):
        cf={1:.33,1.5:.36,2.2:.31}[l]; 
        import glob as g; z=[np.load(f'{D}trg/{x}.npz') for x in(224678,224681,224684,224687,224610,224680,224682,224608,224609) if os.path.exists(f'{D}trg/{x}.npz')]; n=sum((((q['T']['p']/PT[q['T']['a'].astype(int)])>=l)&((q['T']['p']/PT[q['T']['a'].astype(int)])<h)).sum() for q in z); w=sum(len(q['b']) for q in z)*.08; cf=n/w/23.46; r=lf(lambda T:(T.pe>=l)&(T.pe<h),lo=25,arm=cf); print('plastic/edge',l,h,f'cosmics {n/w:.2f} Hz slow {r[0][1]:.1f}+-{r[1][1]*10:.1f} Hz')
