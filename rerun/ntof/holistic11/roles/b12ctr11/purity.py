"""purity.py -- what else is in the class without own-wall pulse: fit of 12B (29.14 ms) + constant + tail (captures) from 26 ms, free signs; pulses above the 12B end point; hardware-edge trigger share of the fitted mixture -> purity.csv"""
from lib11 import *; from scipy.optimize import curve_fit
D,Q,nb,_=load(SETS['prod']); C,Lc=cosm(); R=[]
for lo,hi in((3,9),(3,5),(5,8),(8,13)):
    for w in(0,1):
        s=lambda d:d.t[(d.E>lo)&(d.E<hi)&((d.gE>WT)==bool(w))].to_numpy(); cz=len(s(C))/Lc
        for t0 in(26,30,34):
            e=np.linspace(t0,79,20); h=np.histogram(s(D),e)[0]; X=ex(e[:-1],e[1:]); dt=np.diff(e)
            f=lambda t,B,c,a,u:B*X+c*dt+cz*dt*1e-3*nb+a*(np.exp(-(e[:-1]-t0)/u)-np.exp(-(e[1:]-t0)/u))
            p,cv=curve_fit(f,e[:-1],h,[h.sum()*1.5,0,h[0],6.],np.sqrt(h+1),absolute_sigma=True,bounds=([0,-np.inf,-np.inf,2],[np.inf,np.inf,np.inf,12]),maxfev=50000); m=f(0,*p); k=(e[:-1]>=42)
            f0=lambda t,B,a,u:f(t,B,0.,a,u); p0,c0=curve_fit(f0,e[:-1],h,[h.sum()*1.5,h[0],6.],np.sqrt(h+1),absolute_sigma=True,bounds=([0,-np.inf,2],[np.inf,np.inf,12]),maxfev=50000); m0=f0(0,*p0)
            n42=np.histogram(s(D),[42,79])[0][0]-cz*nb*.037; R.append(dict(band=f'{lo}-{hi}',cls=('no wall','wall')[w],t0=t0,const_share42=p[1]*37/n42,e_const=cv[1,1]**.5*37/n42,tail_share42=p[2]*(np.exp(-(42-t0)/p[3])-np.exp(-(79-t0)/p[3]))/n42,u=p[3],chi2=((h-m)**2/(h+1)).sum(),B_noconst=p0[0]*ex(42,79)/n42,e_B=c0[0,0]**.5*ex(42,79)/n42,chi2_nc=((h-m0)**2/(h+1)).sum()))
R=pd.DataFrame(R); R.to_csv('purity.csv',index=False); print(R.round(3).to_string())
L=D[(D.t>42)&(D.t<79)]; f=nb*.037/Lc
for lo,hi in((12,13),(13,14),(14,15),(15,17),(17,20)):
    a=((L.E>lo)&(L.E<hi)&(L.gE<=WT)).sum(); c=((C.E>lo)&(C.E<hi)&(C.gE<=WT)).sum()*f; print('no wall',lo,hi,'data',a,'cosmic %.1f'%c,'diff %.1f +- %.1f'%(a-c,a**.5))
# hardware share
H=pd.read_csv('comp.csv').iloc[0]; r=np.random.default_rng(3); T={}
for c in('caps',*CARB):
    N=0;n=0
    for t in TG[c]:
        d=pd.read_parquet(S3+t+'_arms.parquet'); N+=int(pd.read_csv(S3+t+'_skim.csv').events[0])
        for a in range(4): x=d[d.arm==a]; n+=np.mean([sc.triggers(x[['pL','pR']].to_numpy(float),x[['g0','g1','g2','g3']].to_numpy(float),LET[a],r,period='prod')[0].sum() for _ in range(5)])
    T[c]=n/N*(H.caps if c=='caps' else H[c])
print({k:round(v,2) for k,v in T.items()},'outside share of the hardware triggers %.3f'%(1-T['caps']/sum(T.values())),'inner (plastic liquid vessel) %.3f'%((T['plastic']+T['liquid']+T['lsvessel'])/sum(T.values())))
