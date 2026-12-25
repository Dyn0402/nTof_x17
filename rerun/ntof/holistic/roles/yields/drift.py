"""drift.py -- is the slow rise of the yields per proton a gain change?  per arm and epoch: capture and 12B yield, and the scale g of the plastic spectrum (4-12 ms, exponential-like, above the edge) from the mean of (p/edge - 1) and from a scale fit -> drift.csv"""
from tau import *; import pandas as pd
EP=[('22-26 Jul',224540,224570),('27-28 Jul',224572,224586),('28-30 Jul',224597,224606),('30 Jul-1 Aug',224614,224636),('1-4 Aug',224640,224662),('4-6 Aug',224664,224672),('7-10 Aug',224700,224715)]
X=np.arange(1.,3.21,.1); rows=[]; ref={}
for n,l,h in EP[::-1]:
    k=B_.run.between(l,h); Q=B_[k].q.sum(); nb=k.sum(); T=T_[T_.run.between(l,h)]; S=S_[S_.run.between(l,h)]
    for a in range(4):
        def H(t0,t1,x=X): f=lambda D_:np.histogram(D_.pe[(D_.arm==a)&(D_.t>=t0)&(D_.t<t1)],x)[0]; return f(T)-f(S),f(T)+f(S)
        y,v=H(4,12); yl,vl=H(30,79); d=dict(ep=n,arm=ARM[a],Q=Q,cap=y.sum()/Q,e_cap=v.sum()**.5/Q,late=yl.sum()/Q,e_late=vl.sum()**.5/Q)
        if n==EP[-1][0]: ref[a]=(T.pe[(T.arm==a)&(T.t>=4)&(T.t<12)].values,Q)
        x0,Q0=ref[a]; b=np.arange(1.1,3.2,.1); yy=np.histogram(T.pe[(T.arm==a)&(T.t>=4)&(T.t<12)],b)[0]/Q; ey=np.sqrt(np.histogram(T.pe[(T.arm==a)&(T.t>=4)&(T.t<12)],b)[0]+1)/Q; best=[]
        for g in np.arange(.9,1.091,.005): m=np.histogram(x0*g,b)[0]/Q0; em=np.sqrt(m/Q0); s2=ey**2+em**2; N=(yy*m/s2)[2:].sum()/(m*m/s2)[2:].sum(); best.append((((yy-N*m)**2/s2)[2:].sum(),g,N))
        best=np.array(best); i=best[:,0].argmin(); ok=best[best[:,0]<best[i,0]+1]; d.update(gain=best[i,1],e_gain=(ok[:,1].max()-ok[:,1].min())/2+.0025,N_at_matched_gain=best[i,2]); rows.append(d)
R=pd.DataFrame(rows[::-1]); R.to_csv(D+'drift.csv',index=False)
for v in('cap','late','gain','N_at_matched_gain'): p=R.pivot(index='ep',columns='arm',values=v).loc[[e[0] for e in EP]]; print(v); print((p/p.loc['7-10 Aug']).round(3).to_string())
print(R[['ep','arm','e_cap','cap','e_late','late','e_gain']].assign(rc=lambda x:x.e_cap/x.cap,rl=lambda x:x.e_late/x.late).groupby('ep')[['rc','rl','e_gain']].mean().round(4))
