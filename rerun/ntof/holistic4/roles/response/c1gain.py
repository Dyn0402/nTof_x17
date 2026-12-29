"""c1gain.py -- is the constant rate of a bar in beam runs the beam-off cosmic spectrum with another gain? Free per bar: gain g (beam/off) of the cosmic spectrum. Three handles: windows without protons in beam runs, constant of the time fit 20-79 ms (12B, 29.2 ms fixed) per energy bin, first/second half of the campaign. -> c1gain.csv"""
import os,sys; R=os.getcwd()+'/'; os.chdir('../halflife/r2'); sys.path.insert(0,'.'); import base as B, numpy as np,pandas as pd; os.chdir(R); sys.path.insert(0,'../halflife'); from load_util import mV_of,E_of; BN='A1 A2 B1 B2 C1 C2 D1 D2'.split(); O=[]
zb=pd.read_parquet(B.O+'zero.parquet'); w=B.W; pf=w[(w.q<=.1)&w.beam&w.run.isin(B.RUN)]; zp=zb[zb.beam&(zb.t<80)&zb.run.isin(B.RUN)]
EE=np.array([5.,6,7,8,9,10,11,13,16,20]); GG=np.arange(.85,1.3,.005)
for i,b in enumerate(BN):
    eo=np.sort(B.zo.E[B.zo.i==i].to_numpy()); mv=mV_of(i//2,i%2,eo); C=lambda g:np.histogram(E_of(i//2,i%2,mv*g),EE)[0]/B.TOFF
    for lab,rr in(('all',np.ones(len(B.RUN),bool)),('runs < 224610',B.RUN<224610),('runs >= 224610',B.RUN>=224610)):
        K=[];eK=[]
        for lo,hi in zip(EE[:-1],EE[1:]):
            d=B.data(E=(lo,hi),t=(24,79),bars=[i],runs=rr); n=d['n']-d['acc']-.7*d['x8']*0; e=B.expo(d['T'],29.2); A=np.c_[e,np.diff(d['T'])]; v=1/np.maximum(d['n'],3); V=np.linalg.inv(A.T*v@A); p=V@(A.T*v@n); K.append(p[1]/d['nb']*1e3); eK.append(V[1,1]**.5/d['nb']*1e3)
        K,eK=np.array(K),np.array(eK); u=EE[:-1]>=8; c=np.array([(((K-C(g))[u]/eK[u])**2).sum() for g in GG]); j=c.argmin(); O.append(dict(bar=b,handle='time constant >8 MeV, '+lab,g=GG[j],e=np.ptp(GG[c<c.min()+1])/2,chi2=c[j],chi2_g1=c[np.abs(GG-1).argmin()],const=K[u].sum(),off=C(1.)[u].sum()))
    h=np.histogram(zp.E[zp.i==i],EE)[0]; q=len(pf)*.08; c=np.array([2*(C(g)*q-h*np.log(np.maximum(C(g)*q,1e-6)))[u].sum() for g in GG]); j=c.argmin(); O.append(dict(bar=b,handle='windows without protons >8 MeV',g=GG[j],e=np.ptp(GG[c<c.min()+1])/2,chi2=0,chi2_g1=c[np.abs(GG-1).argmin()]-c[j],const=h[u].sum()/q,off=C(1.)[u].sum()))
O=pd.DataFrame(O); O.to_csv('c1gain.csv',index=False); print(O.round(3).to_string(index=False)); print('runs',B.RUN.min(),B.RUN.max(),'off runs',sorted(B.off.run.unique()))
