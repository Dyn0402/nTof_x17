import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/halflife/r2'); import base as B,numpy as np,pandas as pd
ln2=np.log(2); W=B.W; W=W[W.beam&(W.q>.1)&W.run.isin(B.RUN)&(W.ps>1.7e9)].sort_values(['run','b']).reset_index(drop=True); _l=np.load('/media/ucla/work/ntof_pass2/holistic9/page4/log.npz'); T,Q=_l['T'],_l['Q']
t=W.ps.to_numpy(); j=np.searchsorted(T,t-.3); lag=np.zeros((len(W),7))   # protons 1..7 basic periods before
for s in range(1,8):
    i=np.maximum(j-s,0); n=((t-T[i])/1.2).round().astype(int); k=(n>=1)&(n<=7)&(j-s>=0); np.add.at(lag,(np.flatnonzero(k),n[k]-1),Q[i[k]])
x8=np.zeros(len(W)); tau8=1.2116
for n in range(7): x8+=lag[:,n]*np.exp(-1.2*(n+1)/tau8)
W['x8']=x8; W['cl']=(W.q>.86).astype(int); W['l1']=lag[:,0]; W['l2']=lag[:,1]
key=W.run.to_numpy().astype('i8')*100000+W.b.to_numpy(); R=np.load('red.npy'); rk=R['run'].astype('i8')*100000+R['b']; m_=np.isin(rk,key); R=R[m_]; wi=np.searchsorted(key,rk[m_])
def hist(sel=None,s=1,bars=None,lo=16,hi=79,w=None):
    """net counts and variance per ms, for the windows in sel (bool or weights)"""
    m=(R['s']==s)&(R['t']>=lo)&(R['t']<hi)
    if bars is not None: m&=np.isin(R['i'],bars)
    ww=np.ones(len(W)) if sel is None else sel.astype(float); h=[np.bincount((R['t'][q]-lo).astype(int),ww[wi[q]],minlength=hi-lo) for q in(m&(R['ctl']==0),m&(R['ctl']==1))]; return h[0],h[1]
COS=B.OFF[:,B.es(3.3,7.5)].sum(1)/B.TOFF
