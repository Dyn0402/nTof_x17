"""thru4.py -- wall A minus wall C time of A-C through-goers with channel offsets, end-to-end light travel and time walk of the wall removed (fitted on capsule tracks of each arm, wall minus plastic).
Control: straight steep muons go DOWN, so the wall at the higher end must fire first."""
import numpy as np,pandas as pd
d=pd.read_parquet('cache/dt1.parquet').dropna(subset=['pt']).reset_index(drop=True); d['dt']=d.wt-d.pt; G={}
def XW(z,D): # wall part: channel constants, channel x y (zero mean over channels), walk
    ch=np.eye(8)[z.wn.to_numpy(int)-1]; y=(z.y_local.to_numpy()+z.tany.to_numpy()*92.4 if 'tany' in z else z.y_local.to_numpy())/100; l=np.log(z.wa.to_numpy()/800); yc=(ch-ch[:,[7]]*0)*y[:,None]; yc=yc[:,:7]-yc[:,[7]]; return np.c_[ch,yc,l,l**2,l**3]
def XP(z): y=z.y_local.to_numpy()/100; l=np.log(z.pa.to_numpy()/6000); return np.c_[(z.pn.to_numpy()==2)*1.,y,y**2,z.x_local.to_numpy()/100,(z.x_local.to_numpy()/100)**2,l,l**2]
for a in 'AC':
    n=d[(d.arm==a)&(d.s.abs()<30)&(d.dt.abs()<30)&(d.pa>1000)]; n=n.assign(o=n.groupby(['run','sub']).dt.transform('median')); X=np.c_[XW(n,0),XP(n)]; y=(n.dt-n.o).to_numpy(); k=np.ones(len(n),bool)
    for _ in range(6): c=np.linalg.lstsq(X[k],y[k],rcond=None)[0]; r=y-X@c; s=1.4826*np.median(abs(r)); k=abs(r)<3*s
    G[a]=(c[:18],n.groupby(['run','sub']).dt.median()); print(a,'channel constants [ns]',c[:8].round(2),'y slopes',c[8:15].round(2),'resolution',round(s,2))
M=pd.read_parquet('cache/thru.parquet'); M=M[M.col&~M.cosmic&(M.ms>=20)]; M['k']=np.hypot(M.dax,M.day); M['sl']=M.d_yA/M.d_zA
f=pd.read_parquet('cache/dt1.parquet').reset_index(drop=True); J=M[['tag','ev','far','sA','ms','k','sl','tagX' if 'tagX' in M else 'ms']].loc[:,~pd.Index(['tag','ev','far','sA','ms','k','sl','ms']).duplicated()]
for a in 'AC':
    q=f[f.arm==a].copy(); q['tc']=q.wt-XW(q,0)@G[a][0]; J=J.merge(q[['tag','ev','tc','wn','wa','pt','pa','run','sub']].rename(columns=lambda c:c if c in('tag','ev') else c+a),on=['tag','ev'])
J['t']=J.tcA-J.tcC; J=J[(J.t-J.t.median()).abs()<20]; PA,PC=J.paA>1000,J.paC>1000; 
def st(z): md=z.t.median(); q=z.t[(z.t-md).abs()<10]; return f'{q.mean():+.2f} +- {q.std()/max(len(q),1)**.5:.2f} (n {len(z)}, median {md:+.2f}, s68 {(z.t.quantile(.84)-z.t.quantile(.16))/2:.2f})'
print('n',len(J),'widths',st(J)); z=J[PA&PC&(J.k<.05)]
for lo in (.1,.2): print(f'control: straight, both plastics, |slope|>{lo}: higher at A',st(z[z.sl>lo]),'| higher at C',st(z[z.sl<-lo]))
for n,k in (('all',J.far|True),('misses capsule > 40 mm',J.far),('misses, kink > 0.05',J.far&(J.k>.05))): print(n,'\n   both   ',st(J[k&PA&PC]),'\n   only A ',st(J[k&PA&~PC]),'\n   only C ',st(J[k&PC&~PA]))
J.to_parquet('cache/thru4.parquet')
