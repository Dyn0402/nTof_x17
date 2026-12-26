"""slicegain.py -- referee's fit in energy and time with a gain per time slice: linear in the logarithm between knots 20, 25, 32, 42 ms, zero from 55 ms on; common to 12B, captures, 8Li, cosmics. chi2(x) and tau(x) are quadratic / linear in the 4 gains (15 fits). -> slicegain.csv"""
from et import *; import et,itertools,sys
SM=(.3,12.,.05); KN=np.array([20.,25.,32.,42.,55.,79.]); K=4; rows=[]
def flux(dd,o):
    E=dd['E']; T=dd['T']; w=np.diff(E); c=np.sqrt(E[1:]*E[:-1]); out=0
    for S,g in((o['S12'],expo(T,o['tau'])),(np.maximum(o['Sc'],1e-9),o['g']),(o['s8']*o['a8']*dd['x8']+dd['cos'],np.diff(T))):
        f=E*np.exp(np.interp(E,c,np.log(np.maximum(S/w,1e-12)))); f[0]=E[0]*(S/w)[0]*(np.exp(-np.log((S/w)[1]/(S/w)[0]+1e-30)*.5*(c[1]/c[0]-1)) if S[1]>0 else 1); f[-1]=0; out=out+(f[:-1]-f[1:])[:,None]*g
    return out
def go(lab,e0=2,li9=.7,cls=(0,1),bars=range(8),a8=(11.3,1.3),runs=None):
    et.RL=np.full(len(ED[e0:])-1,.95); d=prep(ED[e0:],(20,79),cls=cls,bars=bars,runs=runs); T=d['T']; tm=(T[1:]+T[:-1])/2; b=fitET(d,smooth=SM,a8=a8); d=dict(d); d['N']=np.maximum(d['N']-li9*(a8[0]/11.3)*d['x8']*.94/1.04*b['s8'][:,None]*expo(T,257.2),0); b=fitET(d,smooth=SM,a8=a8); X=flux(d,b); h=np.array([np.interp(tm,KN,np.eye(6)[i]) for i in range(K)])
    f=lambda x:(lambda o:(o['chi2'],o['tau'],o['err']))(fitET(dict(d,N=np.maximum(d['N']-X*(np.asarray(x)@h)*.01,0)),smooth=SM,a8=a8)); f0=f([0]*K); s=.5; H=np.zeros((K,K)); G=np.zeros(K); D=np.zeros(K); one={}
    for i in range(K): p=f(np.eye(K)[i]*s); m=f(-np.eye(K)[i]*s); G[i]=(p[0]-m[0])/2/s; H[i,i]=(p[0]+m[0]-2*f0[0])/s**2; D[i]=(p[1]-m[1])/2/s; one[i]=p[0]
    for i,j in itertools.combinations(range(K),2): q=f((np.eye(K)[i]+np.eye(K)[j])*s); H[i,j]=H[j,i]=(q[0]-one[i]-one[j]+f0[0])/s**2
    print(f'== {lab}: no gain {f0[1]:.3f}+-{f0[2]:.3f}, chi2 {f0[0]:.0f}; dtau/dx per % at the knots',D.round(3))
    for pl,PR in(('free',1e-6),('prior 1 % per knot',1.),('prior 0.5 %',4.)):
        A=H/2+np.eye(K)*PR; C=np.linalg.inv(A); x=-C@G/2; t=f0[1]+D@x; e=np.sqrt(f0[2]**2+D@C@D); dc=-(G@x+x@H@x/2); rows.append(dict(sample=lab,prior=pl,tau=t,err=e,**{f'x{k:.0f}':v for k,v in zip(KN,x)},**{f'e{k:.0f}':v for k,v in zip(KN,np.sqrt(np.diag(C)))},dchi2=dc,tau0=f0[1],e0=f0[2])); print(f'   {pl:20s} gains % at 20/25/32/42 ms',' '.join(f'{v:+.2f}+-{w:.2f}' for v,w in zip(x,np.sqrt(np.diag(C)))),f' tau {t:.3f}+-{e:.3f}  dchi2 {dc:.1f}',flush=True)
    np.savez(f'sg_{lab.replace(" ","_")}.npz',H=H,G=G,D=D,f0=f0); pd.DataFrame(rows).to_csv('slicegain.csv',index=False)
if __name__=='__main__':
    go('from 3.3 MeV'); go('from 2.5 MeV',0)
