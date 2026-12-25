"""thru6.py -- as thru4.py with the mean of the two ends of the wall group (no light-travel term) and group offsets per sub-run block."""
import numpy as np,pandas as pd
d=pd.read_parquet('cache/dt5.parquet'); d['w']=(d.dt_ns1+d.dt_ns2)/2; d['l']=np.log(np.sqrt(d.amp1*d.amp2)/800); d['lp']=np.log(d.pa/6000)
o=[]
for a in 'AC':
    q=d[d.arm==a].copy(); n=q[~q.thru&(q.pa>1000)]; y=n.w-n.pt; key=['run','g','pn']; base=n.assign(y=y).groupby(key).y.transform('median'); r=y-base
    X=lambda z:np.c_[z.l,z.l**2,z.lp,z.lp**2,z.y_local/100,(z.y_local/100)**2,z.x_local/100]
    k=(r.abs()<12).to_numpy(); 
    for _ in range(6): c=np.linalg.lstsq(np.c_[np.ones(len(n)),X(n)][k],r[k],rcond=None)[0]; e=r-np.c_[np.ones(len(n)),X(n)]@c; s=1.4826*np.median(abs(e)); k=(e.abs()<3*s).to_numpy()
    print(a,'coef walk wall',c[1:3].round(2),'walk plastic',c[3:5].round(2),'y',c[5:7].round(2),'x',c[7].round(2),'resolution',round(s,2))
    # group constants relative to the run's mean, averaged over the two bars
    B=n.assign(b=y-(X(n)@c[1:])).groupby(key).b.median().unstack('pn'); B=B.sub(B.groupby('run').transform('mean')).mean(axis=1); q['o']=pd.MultiIndex.from_frame(q[['run','g']]).map(B); q['tc']=q.w-q.o-(np.c_[q.l,q.l**2]@c[1:3]); print('   spread of group constants',B.groupby('g').agg(['mean','std']).round(2).values.tolist()); o.append(q[q.thru])
J=o[0].merge(o[1],on=['tag','ev'],suffixes=('A','C')); M=pd.read_parquet('cache/thru.parquet'); M=M[M.col]; M['k']=np.hypot(M.dax,M.day); M['sl']=M.d_yA/M.d_zA; J=J.merge(M[['tag','ev','far','sA','k','sl','ms']],on=['tag','ev']); J['t']=J.tcA-J.tcC
J['t']-=J.groupby('runA').t.transform('median'); PA,PC=J.paA>1000,J.paC>1000
def st(z): q=z.t[z.t.abs()<12]; return f'{q.mean():+.2f} +- {q.std()/max(len(q),1)**.5:.2f} (n {len(z)}, median {z.t.median():+.2f}, s68 {(z.t.quantile(.84)-z.t.quantile(.16))/2:.2f})'
z=J[PA&PC&(J.k<.05)]
for lo in (.05,.1,.2): print(f'control: straight, both plastics, |slope|>{lo}: higher at A',st(z[z.sl>lo]),'| higher at C',st(z[z.sl<-lo]))
for n,k in (('all',J.far|True),('misses capsule > 40 mm',J.far),('misses, kink > 0.05',J.far&(J.k>.05))): print(n,'\n   both   ',st(J[k&PA&PC]),'\n   only A ',st(J[k&PA&~PC]),'\n   only C ',st(J[k&PC&~PA]))
J.to_parquet('cache/thru6.parquet')
