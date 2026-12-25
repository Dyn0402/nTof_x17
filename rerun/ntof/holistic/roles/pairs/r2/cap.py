"""r2/cap.py -- own-arm tracked events: 12B share against time, capture part of the prompt second tracks (random part free, or fixed to the silent arms), tracked non-12B yield against the library"""
from fit import *
O=pd.read_csv('r2/fit_tb_cosmic.csv'); L=pd.read_csv('../trigger/livetime.csv'); BEa=np.array(BE,float); Lv=[]
for i in range(10):           # live ms per bin, livetime bins cut linearly
    lo,hi=BEa[i],BEa[i+1]; t=0
    for r in L.itertuples(): ov=max(0,min(hi,r.hi)-max(lo,r.lo)); t+=ov/(r.hi-r.lo)*r.live_ms
    Lv.append(t if hi<=74 else t*(hi-lo)/(74-lo))
Lv=np.array(Lv); mid=(BEa[1:]+BEa[:-1])/2; wd=np.diff(BEa); mexp=29.14*(np.exp(-BEa[:-1]/29.14)-np.exp(-BEa[1:]/29.14))/wd; R=[]
for a in 'AC':
    n=ON[(ON.K==a)&(ON.ntr>=1)].groupby('b').n.sum().to_numpy(); r=n/Lv; A=np.c_[mexp,np.ones(10)]; m=mid>25; c=np.linalg.lstsq(A[m]/r[m,None]*n[m,None]**.5,n[m]**.5,rcond=None)[0]; late=(A@c)*Lv; F=O[(O.arm==a)&(O.win=='25-76')].iloc[0]; ex=(r-A@c)*wd*277337/256825; print(a,'cosmic part',c[1]/ (A@c)[-1],'non-12B tracked per pulse 8-12 %.3f, 12-25 %.3f'%(ex[:2].sum(),ex[2:6].sum()))
    for w,bs in WN[:5]:
        bs=list(bs); s=late[bs].sum()/n[bs].sum(); x=O[(O.arm==a)&(O.win==w)].iloc[0]; f=lambda p,ep,q:((p-s*q)/(1-s),np.hypot(ep,np.hypot(s*F.e_p,.02*s*abs(p-q)/(1-s)))/(1-s)); v,ev=f(x.prompt,x.e_p,F.prompt); v2,_=f(x.prompt_fixed,x.e_pf,F.prompt_fixed); R.append(dict(arm=a,win=w,share12B=s,capture=v,err=ev,capture_fixed=v2))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('r2/capture_part.csv',index=False)
