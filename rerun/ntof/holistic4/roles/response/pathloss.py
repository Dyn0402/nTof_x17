"""pathloss.py -- closure of 224570 with the factor R multiplied by the step of 20 July (ranks 224507-513 -> 224516-524), no free parameter except the gain; for comparison R x free. -> pathloss.csv"""
from s5 import *; import glob
M=pd.concat([pd.read_csv(f) for f in glob.glob('bord_22*.csv')+glob.glob('../ref4c/c1a_22*.csv')]).drop_duplicates(['run','bar']).set_index(['bar','run']); g_=np.geomspace(.5,20000,20001)
def gl(b,r,R=1.,ks=('m300','m130')): x=S.loc[b]; return np.log(np.interp(M.loc[(b,r),list(ks)].to_numpy(float),x.R*R*fS(g_/x.R/R,x.s*(VP[b]/1400)**x.beta,x.p,x.q),g_))
O=[]
for b in BARS:
    f=1.
    for _ in range(5): A=np.mean([gl(b,r) for r in(224507,224508,224510,224511,224512,224513)],0); B_=np.mean([gl(b,r,f) for r in(224516,224517,224518,224521,224524)],0); f=np.exp((B_-A).mean())
    d=RR[(RR.bar==b)&(RR.run==224466)&(RR.step=='1200')]; d2=RR[(RR.bar==b)&(RR.run==224466)&(RR.step=='1600')].set_index('j').x; L=d2/(d2.reindex(d.j)/d.set_index('j').x).mean(); j=L.index.to_numpy(); m,e,t=ranks(224570,b,K[j]); k=m>LO; x=S.loc[b]; e=np.hypot(e,.0*m)
    def c(F,pull=False):
        mod=lambda lg:x.R*F*fS(np.exp(lg)*L.to_numpy()[k]/x.R/F,x.s*(VP[b]/1400)**x.beta,x.p,x.q); h=lambda lg:(((m[k]-mod(lg))/e[k])**2).sum(); q=min((minimize_scalar(h,bounds=(a,a+1.2),method='bounded') for a in(-.5,.5,1.5)),key=lambda q:q.fun); return q.fun,np.exp(q.x),(m[k]/mod(q.x)-1)
    G=np.arange(.6,1.4,.02); cg=np.array([c(F)[0] for F in G]); a,z=c(1.),c(f); O.append(dict(bar=b,step=f,chi2_R=a[0],chi2_Rstep=z[0],R_free=G[cg.argmin()],chi2_free=cg.min(),ndf=k.sum()-1,gain_old=a[1],gain_new=z[1],top_old=a[2][-1],top_new=z[2][-1]))
O=pd.DataFrame(O); O.to_csv('pathloss.csv',index=False); print(O.round(3).to_string(index=False))
