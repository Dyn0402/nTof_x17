"""Unmix per-trigger observables into capture / 12B / cosmic parts with data's dead-time-free clock (TD=0.3): B = b*exp(-t/29.14) from >=40 ms, cosmics 25 Hz, captures = rest. Shares transported to the plastic>=3.2 MeV sample through the pass fractions."""
import pandas as pd,numpy as np
from scipy.optimize import least_squares
W={0:92.77,1:120.,2:129.62,3:124.64}; K={(0,1):38.55,(0,2):42.87,(2,1):71.22,(2,2):68.25,(3,1):45.64,(3,2):58.01,(1,1):50.,(1,2):50.}
WT={0:26.,1:35.,2:38.,3:37.}; PT={0:112.,1:136.,2:151.,3:130.}
D=pd.read_parquet('data_alltrig_t5.parquet'); D=D[D.arm!=1]
c=pd.read_csv('../data/clock.csv'); c=c[(c.TD==.3)&(c.lo>=9)]; tm=(c.lo+c.hi)/2; l=c.lo>=39
b=np.average((c.kHz-.025)[l]*np.exp(tm[l]/29.14),weights=(c.k[l])); tot=lambda t:np.exp(np.interp(np.log(t),np.log(tm),np.log(c.kHz)))
b=b*1.05; gmv=D[[f'g{i}_on' for i in range(4)]].to_numpy(); G=gmv/D.arm.map(W).to_numpy()[:,None]; Go=D[[f'g{i}_off' for i in range(4)]].to_numpy()/D.arm.map(W).to_numpy()[:,None]
hw=(gmv.max(1)>=D.arm.map(WT))&(D[['p1_on','p2_on']].max(axis=1)>=D.arm.map(PT)); hw=hw.to_numpy()
P=np.maximum(D.p1_on/D.arm.map({a:K[a,1] for a in range(4)}),D.p2_on/D.arm.map({a:K[a,2] for a in range(4)})).to_numpy(); t=D.t.to_numpy()
obs={'>=2 wall groups':((G>=.285).sum(1)>=2,.75),'non-adjacent':(((G[:,0]>=.285)&(G[:,2]>=.285))|((G[:,1]>=.285)&(G[:,3]>=.285))|((G[:,0]>=.285)&(G[:,3]>=.285)),.375),'wall>1.6MIP':(G.max(1)>1.6*.4751,0),'P>6':(P>6,0),'P>7.7':(P>7.7,0)}
P=P*(1+(1-1)*np.exp(-(t-10)/12)); acc=(Go>=.285).any(1); sel=hw&(G.max(1)>=.305)&(P>=3.2); B=np.r_[10,11,12,14,16,18,20,22,25,28,32,40,50,60,72]; j=np.digitize(t,B)-1; n=len(B)-1
T=np.array([t[(j==i)&hw].mean() for i in range(n)]); R=tot(T)*1e3; sb=b*1e3*np.exp(-T/29.14)/R; sk=25/R; sc=1-sb-sk
print('t',T.round(1)); print('capture share',sc.round(3)); print('12B',sb.round(3)); print('cosmic',sk.round(3))
def fit(y,e,S,lab):
    # y = sum S_k f_k ; cosmic component free (>=0) but poorly known
    m=T>10; X=S/e[:,None]; r=np.linalg.lstsq(X,y/e,rcond=None)[0]; C=np.linalg.inv(X.T@X); chi=((y/e-X@r)**2).sum(); print(f'{lab:18s} capture {r[0]*100:.2f}+-{C[0,0]**.5*100:.2f}  12B {r[1]*100:.2f}+-{C[1,1]**.5*100:.2f}  cosmic {r[2]*100:.1f}+-{C[2,2]**.5*100:.1f} %  chi2 {chi:.0f}/{n-3}'); return r
S=np.c_[sc,sb,sk]; N=np.array([((j==i)&hw).sum() for i in range(n)]); k=np.array([((j==i)&sel).sum() for i in range(n)]); p=fit(k/N,np.sqrt(k)/N,S,'pass P>=3.2'); Q=S*p; Q/=Q.sum(1)[:,None]
for lab,(o,f) in obs.items():
    q=np.array([(o&sel&(j==i)).sum() for i in range(n)]); a=np.array([(acc&sel&(j==i)).sum() for i in range(n)])*f; fit((q-a)/k,np.sqrt(np.maximum(q,1))/k,Q,lab)
