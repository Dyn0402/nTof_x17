"""clockfit.py -- lifetime of the late trigger population from live-time corrected rates (clock_pairs.npz). R = A (t/25)^-n + B exp(-(t-25)/tau) + C"""
import numpy as np,pandas as pd
from scipy.optimize import curve_fit
z=np.load('clock_pairs.npz'); A=z['A'].astype(float); END=74.9
t0,t1=A.T; t1=np.where(np.isnan(t1)|(t1>END),np.inf,t1)
def rate(TD,w,lo=12.,sel=None):
    a0,a1=(t0,t1) if sel is None else (t0[sel],t1[sel]); s=a0+TD; E=np.minimum(a1,END); b=np.arange(lo,END,w); k=np.histogram(a1[a1>s],b)[0]
    # cumulative exposure below each edge
    ok=E>s; L=np.array([(np.minimum(E[ok],x)-np.minimum(s[ok],x)).sum() for x in b]); live=np.diff(L); return .5*(b[1:]+b[:-1]),k/live*1e3,np.sqrt(k)/live*1e3   # Hz
out=[]
for TD in (.22,.3,.6,1.):
    c,r,e=rate(TD,1.5)
    for lab,lo,C,pw in (('exp+25 Hz, >=30',30,25.,0),('exp+25 Hz, >=40',40,25.,0),('exp+25 Hz, >=50',50,25.,0),('exp+free C, >=30',30,None,0),('exp+t^-4+25 Hz, >=16',16,25.,4),('exp+t^-n+25, >=14',14,25.,'n'),('exp+t^-n+free C, >=14',14,None,'n')):
        m=c>lo
        def f(t,*p):
            B,tau=p[:2]; i=2; y=B*np.exp(-(t-25)/tau)
            if C is None: y=y+p[i]; i+=1
            else: y=y+C
            if pw==4: y=y+p[i]*(t/25)**-4.
            if pw=='n': y=y+p[i]*(t/25)**-p[i+1]
            return y
        p0=[1300,30]+([25] if C is None else [])+([200] if pw==4 else [200,5] if pw=='n' else [])
        s=np.hypot(e,.002*r)[m]
        try: p,cv=curve_fit(f,c[m],r[m],p0,s,absolute_sigma=True,maxfev=20000)
        except Exception as x: print(lab,x); continue
        chi=(((r[m]-f(c[m],*p))/s)**2).sum(); fx=None
        g=lambda t,*q:f(t,q[0],29.14,*q[1:]); q,_=curve_fit(g,c[m],r[m],[p0[0]]+p0[2:],s,maxfev=20000); chx=(((r[m]-g(c[m],*q))/s)**2).sum()
        out.append(dict(TD=TD,fit=lab,tau=p[1],err=cv[1,1]**.5,chi2=chi,ndf=m.sum()-len(p),chi2_12B=chx,B25=p[0],rest=np.round(p[2:],1),exp_share_27=q[0]*np.exp(-2.5/29.14)/g(np.array([27.5]),*q)[0],exp_share_16=q[0]*np.exp(9/29.14)/g(np.array([16.]),*q)[0]))
T=pd.DataFrame(out); print(T.round(3).to_string()); T.to_csv('clockfit.csv',index=False)
c,r,e=rate(.22,3.); print(np.c_[c,r,e,25+ (r[(c>40)&(c<43)][0]-25)*np.exp(-(c-c[(c>40)&(c<43)][0])/29.14)].round(1))
