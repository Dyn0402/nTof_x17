"""none.py -- same split for the no-target runs of 9 July, arms A and C (B and D had no plastic signal). Gain per bar from the spectrum shape against production; wall x bar wiring as recorded (A plastics may sit in D). -> none.csv"""
from ratio import *; import warnings; warnings.filterwarnings('ignore')
X=np.geomspace(50,1400,45); P=load('prod'); N=load('none'); T=np.array([4,5,6,8,10,12,14,17,20.]); ex=np.exp(-T[:-1]/29.14)-np.exp(-T[1:]/29.14); NB=pd.read_csv('cache/bunches.csv').groupby('cfg').nb.sum(); Ec,ac=cos(); rows=[]
for a in(0,2):
    for b in(1,2):
        s=lambda d:d[(d.arm==a)&(d.bar==b)&(d.w>=WT[a])]; p,n=s(P),s(N); ip=(p.t_us>4e3)&(p.t_us<2e4); y=np.histogram(n.p[n.t_us>4e3],X,weights=n.sg[n.t_us>4e3])[0]; vy=np.histogram(n.p[n.t_us>4e3],X)[0]+1; best=(1e9,)
        for g in np.geomspace(.2,1.5,200):
            r=np.histogram(p.p[ip]*g,X,weights=p.sg[ip])[0]; m=X[:-1]>=max(50,70*g)
            v=vy+.02*r; q=(y*r/v)[m].sum()/(r*r/v)[m].sum(); c=((y-q*r)**2/v)[m].sum()/(m.sum()-2)
            if c<best[0]: best=(c,g,q*Q('prod')/Q('none'))
        nm=ARM[a]+str(b)
        for e in(3.3,4,5,6):
            f=lambda d,g,w:np.histogram(d.t_us/1e3,T,weights=d.sg*(S.plastic_MeV(d.p/g,nm)[0]>=e) if w else 1.*(S.plastic_MeV(d.p/g,nm)[0]>=e))[0]
            cb=((Ec>=e)&(ac==a)).sum()/2/LV*np.diff(T); z,vz=(f(n,best[1],1)-cb*NB['none'])/Q('none'),(f(n,best[1],0)+1)/Q('none')**2; h,vh=(f(p,1.,1)-cb*NB['prod'])/Q('prod'),(f(p,1.,0)+1)/Q('prod')**2
            l=p[(p.t_us>4e4)&(p.t_us<7.8e4)]; A12=(l.sg*(S.plastic_MeV(l.p,nm)[0]>=e)).sum()/Q('prod')-((Ec>=e)&(ac==a)).sum()/2/LV*38*NB['prod']/Q('prod'); A12/=np.exp(-40/29.14)-np.exp(-78/29.14)
            M=np.stack([h-A12*ex,A12*ex],1); w=1/(vz+.02*vh); C=np.linalg.inv((M*w[:,None]).T@M); q=C@((M*w[:,None]).T@z); rows.append(dict(bar=nm,g=best[1],chi_g=best[0],norm=best[2],cut=e,R=q[0],eR=C[0,0]**.5,x=q[1],ex=C[1,1]**.5))
R=pd.DataFrame(rows); R.to_csv('none.csv',index=False); print(R.round(3).to_string())
for e,g in R.groupby('cut'): w=1/g.ex**2; print(e,'x(no target)',(g.x*w).sum()/w.sum(),'+-',w.sum()**-.5,'spread',g.x.std()/2,'R',(g.R/g.eR**2).sum()/(1/g.eR**2).sum())
