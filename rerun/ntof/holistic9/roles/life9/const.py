"""const.py -- windows without protons: rate = cosmics + sum A_k x index_k with the complete accelerator log and with the DAQ list; main sample (3.3-7.5) and low-energy pairs."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/halflife/r2'); import base as B,numpy as np,pandas as pd
_l=np.load('/media/ucla/work/ntof_pass2/holistic9/page4/log.npz'); L={'log':(_l['T'],_l['Q']),'daq':(_l['T'][_l['m']],_l['Q'][_l['m']])}; ln2=np.log(2)
TAU=dict(li=1.2116,sh=8.5/ln2,al=134.7/ln2,mg=9.458*60/ln2,mn=2.579*3600/ln2)
def idx(t,tau,kind='log'):
    T,Q=L[kind]; dec=np.exp(-np.diff(T,prepend=T[0])/tau); s=[];v=0.
    for d,q in zip(dec.tolist(),Q.tolist()): v=v*d+q; s.append(v)
    s=np.array(s); j=np.searchsorted(T,t-.3)-1; return np.where(j>=0,s[np.maximum(j,0)]*np.exp(-np.minimum((t-T[np.maximum(j,0)])/tau,700)),0.)
def zero():
    z=np.load('zlow.npz'); W=B.W; d=pd.DataFrame(dict(run=z['run'],b=z['b'],n=z['n'],k=np.arange(len(z['b'])))).merge(W[['run','b','ps','beam','q']],on=['run','b']); T=L['log'][0]; j=np.searchsorted(T,d.ps); nx=T[np.minimum(j,len(T)-1)]-d.ps; la=d.ps-T[np.maximum(j-1,0)]
    ok=(d.ps>1.7e9)&(d.n<=60)&~d.run.isin(B.BAD)&(nx>.09)&(la>1.1); d=d[ok].reset_index(drop=True); return d,z['H'][d.k].astype(float),la[ok].to_numpy()
def reg(y,X,scale=.08):
    A=X*scale; p=np.r_[max(y.mean()/scale,.1),np.zeros(X.shape[1]-1)]
    for _ in range(60): m=np.maximum(A@p,1e-3); C=np.linalg.inv((A/m[:,None]).T@A); p=C@(A.T@(y/m))
    m=np.maximum(A@p,1e-3); return p,C,2*(m-y+np.where(y>0,y*np.log(np.maximum(y,1)/m),0)).sum()
if __name__=='__main__':
    d,H,la=zero(); print('windows',len(d),'beam runs',d.beam.sum(),'live s',len(d)*.08); x={k:{n:idx(d.ps.to_numpy(),t,k) for n,t in TAU.items()} for k in L}
    print('protons per window missing in DAQ index li,sh,al:',[round(1-x['daq'][n][d.beam].sum()/x['log'][n][d.beam].sum(),3) for n in('li','sh','al')])
    b=B.W[B.W.beam&(B.W.q>.1)&B.W.run.isin(B.RUN)&(B.W.ps>1.7e9)]; XB={k:{n:idx(b.ps.to_numpy(),t,k) for n,t in TAU.items()} for k in L}; print('beam windows',len(b),'index means log',{n:round(v.mean(),3) for n,v in XB['log'].items()},'daq/log',{n:round(XB['daq'][n].mean()/v.mean(),4) for n,v in XB['log'].items()},'stored i8',round(b.i8.mean(),4))
    for s,l in((1,'main 3.3-7.5'),(0,'low pairs')):
        y=H[:,:,s].sum(1); print(l,'beam-off runs',round(y[~d.beam].mean()/.08,3))
        for k in('daq','log'):
            for m in(('li',),('li','sh'),('li','sh','al'),('li','sh','al','mg'),('li','sh','al','mn'),('sh','al','mn')):
                X=np.stack([np.ones(len(d))]+[x[k][n] for n in m],1); p,C,D=reg(y,X); e=np.sqrt(np.diag(C)); v=np.r_[1,[XB[k][n].mean() for n in m]]; print('  ',k,f'dev {D:.1f} cos {p[0]:.2f}+-{e[0]:.2f}',' '.join(f'{n} {a:.3f}+-{f:.3f}' for n,a,f in zip(m,p[1:],e[1:])),f'| at beam history (excl. li) {p[0]+sum(p[1+i]*v[1+i] for i,n in enumerate(m) if n!="li"):.2f}, total {p@v:.2f}+-{(v@C@v)**.5:.2f} Hz')
