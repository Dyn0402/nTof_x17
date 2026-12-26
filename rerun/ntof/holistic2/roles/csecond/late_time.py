"""late_time.py -- second tracks against time since flash inside 25-76 ms (f<0.85), randoms of the same time slice (x overlay factor) and cosmics subtracted; and the share of triggers that are not 12B in each slice, from the live-time corrected trigger rates (trigger/livetime.csv: rate = A exp(-t/29.14 ms) + B t^-p + C). -> late_time.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); from cut import *; from scipy.optimize import curve_fit; O2='/media/ucla/work/ntof_pass2/holistic2/csecond/'
L=pd.read_csv(H+'trigger/livetime.csv'); print(L.cls.unique()); L=L[(L.cls=='ded')&(L.lo>=8)&(L.err>0)]; t=(L.lo+L.hi)/2; r,e=L.rate_kHz.values,np.hypot(L.err,.003*L.rate_kHz)
0 and print(L[['lo','hi','rate_kHz','err','live_fraction']].round(4).to_string())
f=lambda t,A,B,p,c:A*np.exp(-t/29.14)+B*(t/10)**-p+c
try:
    p,cv=curve_fit(f,t,r,p0=(r[-1]*5,r[0]/2,2,.0),sigma=e,bounds=([0,0,1,0],[np.inf,np.inf,8,np.inf])); print('fit',p,'chi2',(((r-f(t,*p))/e)**2).sum(),len(t)-4)
    for x in (25,28,36,48,65): print(x,'ms: power-law share %.3f, constant %.3f'%(p[1]*(x/10)**-p[2]/f(x,*p),p[3]/f(x,*p)))
except Exception as x: print(x)
out=[]; ED=[25,32,42,55,76]; EFF={'A':.829,'C':.736}
for a in 'AC':
    for i in range(4):
        N=ON[(ON.K==a)&(ON.b==6+i)&(ON.ntr>=1)].n.sum(); b=B[(B.arm==a)&(B.fm<.85)&B.ms.between(ED[i],ED[i+1])]; g=R[(R.arm==a)&(R.f<.85)]; n=RN[(RN.K==a)&RN.trg.isin(['B','D'])]; w=ON[(ON.b>=6)&(ON.ntr>=1)].groupby('b').n.sum(); n=n.n.sum()*w[6+i]/w.sum(); g=g[g.ms.between(ED[i],ED[i+1])]; k=g.tb.between(200,480).sum(); h=g.tb.between(480,700).sum(); q=1e5*(k/280*600+h)/n*EFF[a]; eq=q*(k+h)**-.5*1.2; o=len(b)/N*1e5; eo=len(b)**.5/N*1e5; out.append(dict(arm=a,lo=ED[i],hi=ED[i+1],N=N,raw=o,random=q,data=o-q-COS[a]*.95,err=np.hypot(eo,eq)))
X=pd.DataFrame(out)
for a in 'AC':
    q=X[X.arm==a]; w=q.err**-2; m=(q.data*w).sum()/w.sum(); print(a,'chi2 of a constant %.1f/3'%(((q.data-m)**2*w).sum()),' 32-76 ms: %.1f ± %.1f'%((q.data*w)[1:].sum()/w[1:].sum(),w[1:].sum()**-.5),'all %.1f'%m)
print(X.round(1).to_string()); X.to_csv(O2+'late_time.csv',index=False)
