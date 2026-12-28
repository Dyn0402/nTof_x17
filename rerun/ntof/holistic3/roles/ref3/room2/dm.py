"""dm.py -- data cube and template cubes: [bar 8][time 4][energy bin], per nominal pulse. Measured gains, escale's resolution."""
import sys,json,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; from ll import mv,smear,nnls2,BARS
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('gains_c.csv').set_index(['per','bar']).H; RUN=dict(none=224345,B4C=224450,**{'3He':224457}); SM=dict(none='jn',B4C='b4h',**{'3He':'w20'}); F=dict(none=.154,B4C=.314,**{'3He':.9}); REG=['target','chamber','wall','plastic','liquid','frame','floor','hall']
ED=np.array([1,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,9.]); TW=np.array([1.0079,1.6,3.2,8,19.95]); ZP=np.load('r_224570.npz'); TE,AE=ZP['TE'],ZP['AE']; L0,L1=np.searchsorted(TE,[32,79]); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
def data(per,sc=1.,sb=None):
    z=np.load(f'r_{RUN[per]}.npz'); D=np.zeros((8,4,len(ED)-1)); V=D.copy(); gp=[G['prod',b] for b in BARS]
    for i,b in enumerate(BARS):
        s=sc*(1 if sb is None else sb[i]); g=G[per,b]*s; H=z['H_'+b]; Q=z['Q_'+b[0]]; c=P.c[b]
        lt=np.diff(np.interp(mv(ED,gp[i]*s*P.k[b],c*gp[i]),AE,np.r_[0,np.cumsum(ZP['H_'+b][L0:L1].sum(0))]))/ZP['Q_'+b[0]]
        for t in range(4):
            u,v=np.searchsorted(TE,TW[t:t+2]); n=np.diff(np.interp(mv(ED,g*P.k[b],c*G[per,b]),AE,np.r_[0,np.cumsum(H[u:v].sum(0))])); D[i,t]=n/Q-F[per]*lt*ex(TW[t],TW[t+1])/ex(TE[L0],TE[L1]); V[i,t]=n/Q/Q+1e-6
    return D,V
X={p:dict(np.load(f'full_{s}.npz',allow_pickle=True)) for p,s in SM.items()}
def temp(per,mask,nrep=4,seed=1,wn='w',res=1.):
    x=X[per]; m=mask(x); rng=np.random.default_rng(seed); T=np.zeros((8,4,len(ED)-1)); V=T.copy()
    for i,b in enumerate(BARS):
        q=m&(x['arm']=='DBAC'.index(b[0]))&(x['bar']==int(b[1])-1); e=np.maximum(x['e'][q],1e-3); t=x['t'][q]/1e6; w=x[wn][q]
        for _ in range(nrep): u=smear(e,rng.normal(size=len(e)),P.a[b]*res,P.b[b]*res); T[i]+=np.histogram2d(t,u,(TW,ED),weights=w)[0]/nrep; V[i]+=np.histogram2d(t,u,(TW,ED),weights=w*w)[0]/nrep
    return T,V
SO=slice(0,3); HA=slice(8,16)
