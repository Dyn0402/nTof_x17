"""Wall signal > 1.6 MIP and >= 2 groups of the capture component (12B and cosmics subtracted) against Geant4 captures with and without an electron track in the gap; wall spectrum."""
from q2a import *
D,B=load(); NP=B.q.sum()/7e12; nb=len(B); c,Tc=cosm(); e=np.array([.32,.4,.5,.6,.76,.95,1.2,1.6,2.2,3.5]); I40=TAU*(np.exp(-40/TAU)-np.exp(-79/TAU))
S=pd.concat([sim(t)[0].assign(tg=t) for t in('lib','capm')],ignore_index=True); S=add(S); S=S[S.hw&(S.P>=3.3)&(S.Wm>=.32)]; S['w_']=np.where(S.tg=='capm',1,1.)
print('sim captures, by volume:'); print(S.groupby(['tg','capture_vol']).size().sort_values(ascending=False).head(12).to_string())
for lab,s in(('all',S),('with track',S[S.ntrk>0]),('no track',S[S.ntrk==0]),('capsule',S[S.capture_vol.astype(str).str.contains('He3Cap')]),('elsewhere',S[~S.capture_vol.astype(str).str.contains('He3Cap')])):
    n=len(s); p=(s.Wm>.76).mean(); p2=(s.ng>=2).mean(); print(f'sim {lab:10s} n={n} wall>.76 {100*p:.1f}+-{100*(p*(1-p)/n)**.5:.1f} % ng>=2 {100*p2:.2f}+-{100*(p2/n)**.5:.2f} %',np.histogram(s.Wm,e)[0]/n)
for a in range(4):
    x=D[D.arm==a]; 
    def rem(sel,lo,hi):
        y=x[sel(x)]; k=sel(c)&(c.arm==a); L=np.histogram(y.Wm[y.t>=40],e)[0]-np.histogram(c.Wm[k],e)[0]/Tc*39*nb; h=np.histogram(y.Wm[(y.t>=lo)&(y.t<hi)],e)[0]; r=h-L*TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/I40-np.histogram(c.Wm[k],e)[0]/Tc*(hi-lo)*nb; return r,np.sqrt(h)
    L=np.histogram(x.Wm[x.t>=40],e)[0]-np.histogram(c.Wm[c.arm==a],e)[0]/Tc*39*nb; print(ARM[a],'late 12B wall>.76 %.3f'%(L[4:].sum()/L.sum()))
    for lo,hi in((1.5,3),(3,5),(5,8),(8,12),(12,16),(16,25)):
        r,er=rem(lambda z:z.P>0,lo,hi); r2,e2=rem(lambda z:z.ng>=2,lo,hi); print(f'   {lo}-{hi}: {100*r[4:].sum()/r.sum():.1f}+-{100*np.sqrt((er[4:]**2).sum())/r.sum():.1f} %  ng2 {100*r2.sum()/r.sum():.2f}+-{100*np.sqrt((e2**2).sum())/r.sum():.2f}',(r/r.sum()).round(3))
