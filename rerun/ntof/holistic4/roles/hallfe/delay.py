"""delay.py -- time shape of the missing hard pulses against beam flux x (1/v)^a, delayed by an exponential tau, or by flight to a part at distance d; and against thermal-decade-only hall iron -> delay.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
NF,EF=flux.per_pulse(); C=np.r_[0,np.cumsum(NF)]; T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95]); t=np.geomspace(.05,60,6000); E=.5*1.67493e-27*(19.5/(t*1e-3))**2/1.602e-19; c=np.interp(np.log(E),np.log(EF),C); n=-np.diff(c); tm=(t[1:]*t[:-1])**.5; z=np.load('missing.npz'); H=lambda tt,w:np.histogram(tt,T,weights=w)[0]
def shape(a=0,tau=0,d=0):
    w=n*tm**a; tt=tm*(1+d/19.5)
    if not tau: return H(tt,w)
    q=(np.arange(60)+.5)/60; return sum(H(tt-tau*np.log(1-u),w) for u in q)/60
def chi(p,s,L=1,g=.1,last=9):
    k=slice(0,last); f=lambda x:z[f'{L}_{p}_{x}'].sum(0)[k]; m=f('m'); s=s[k]/s.sum(); V=np.diag(f('v')+(g*f('g'))**2+(.2*f('e'))**2)+np.outer(f('dg'),f('dg')); I=np.linalg.inv(V); a=s@I@m/(s@I@s); return (m-a*s)@I@(m-a*s)
P=('none','B4C','3He'); R=[]
for L in(1,0):
    for a in(0,.5,1):
        for tau in(0,.1,.2,.3,.5,.7,1,1.5,2,3,5): s=shape(a,tau); R.append(dict(lead=L,a=a,tau=tau,d=0,**{p:chi(p,s,L) for p in P},**{p+'_to14':chi(p,s,L,last=8) for p in P}))
    for d in(1,2,3,5): s=shape(0,0,d); R.append(dict(lead=L,a=0,tau=0,d=d,**{p:chi(p,s,L) for p in P},**{p+'_to14':chi(p,s,L,last=8) for p in P}))
R=pd.DataFrame(R); R['sum']=R[list(P)].sum(axis=1); R.to_csv('delay.csv',index=False); print(R[R.lead==1].round(1).to_string()); print(R[(R.lead==0)&(R.a==0)].round(1).to_string())
q=pd.read_parquet('tal.parquet'); q=q[q.tb.between(24,36)]; ed=10**((np.arange(25,37)-1)/8.)/1e3
def sh(x): x=x.groupby('tb').w.sum().reindex(range(25,36)).fillna(0).to_numpy(); return np.diff(np.interp(np.log(T),np.log(ed),np.r_[0,np.cumsum(x)]))
hall=q.tag.isin(['iron','concrete'])&(q.Z==26)&(q.kind==1)
for p in P:
    b=q[(q.per==p)&hall]; th=b[b.lo<1]; s=sh(th); print(p,'hall Fe, beam neutrons < 2 eV only: %.0f of %.0f captures'%(s.sum(),sh(b).sum()),(s/s.sum()).round(3),'chi2 %.1f (to 14 ms %.1f)'%(chi(p,s),chi(p,s,last=8)),'| > 2 eV only chi2 %.1f'%chi(p,sh(b[b.lo>1])))
    st=q[(q.per==p)&(q.name.isin(['GasFrame_Al','WindowFlange_Al']))&(q.kind==1)]; print('   chamber Al frame',(sh(st)/sh(st).sum()).round(3),'chi2 %.1f'%chi(p,sh(st)))
