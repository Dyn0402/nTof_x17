"""shape.py -- A8 from beam windows: time shape by pattern of the four earlier basic periods (complete log), free yield per pattern, free common shape per pulse type. No life enters. -> shape.npz"""
import os,sys; from const import *; from scipy.optimize import least_squares
D='/media/dylan/data/x17/holistic2/lifetime/ev/'; TB=np.arange(16,80.)
def build():
    T,Q=L['log']; W=B.W; W=W[W.beam&(W.q>.1)&W.run.isin(B.RUN)&(W.ps>1.7e9)].sort_values(['run','b']).reset_index(drop=True); t=W.ps.to_numpy(); lag=np.zeros((len(W),4)); j=np.searchsorted(T,t-.3)
    for s in range(1,8):
        i=np.maximum(j-s,0); n=((t-T[i])/1.2).round().astype(int); k=(n>=1)&(n<=4)&(j-s>=0); np.add.at(lag,(np.flatnonzero(k),n[k]-1),Q[i[k]])
    W['cl']=(W.q>.86).astype(int); W['pat']=np.digitize(lag,[.2,.86])@np.array([27,9,3,1])+81*W.cl; 
    for n in('li','sh'): W['x'+n]=idx(t,TAU[n])
    H=np.zeros((162,8,63),'i4')
    for r,g in W.groupby('run'):
        z=np.load(f'{D}{r}.npz')['T']; bb=g.b.to_numpy(); z=z[(z['ctl']==0)&(z['E']>=3.3)&(z['E']<7.5)&(z['t']>=16)&(z['t']<79)&np.isin(z['b'],bb)]; k=np.searchsorted(bb,z['b']); np.add.at(H,(g.pat.to_numpy()[k],z['a'].astype(int)*2+z['bar'],(z['t']-16).astype(int)),1)
    f=lambda v:np.bincount(W.pat,v,minlength=162); np.savez('shape.npz',H=H,nb=f(np.ones(len(W))),li=f(W.xli),sh=f(W.xsh)); print('windows',len(W),'counts',H.sum(),'patterns',(H.sum((1,2))>200).sum())
def fit(bars=range(8),t0=20,c0=14.83,As=0.,pats=None):
    z=np.load('shape.npz'); N=z['H'][:,list(bars)].sum(1)[:,t0-16:].astype(float); k=N.sum(1)>200
    if pats is not None: k&=pats(np.arange(162))
    N=N[k]; nb,li,sh=[z[n][k] for n in('nb','li','sh')]; s=np.arange(162)[k]//81
    def mod(p): K=((c0*nb+p[0]*li+As*sh)*1e-3)[:,None]*np.ones(N.shape[1]); Y=N.sum(1)-K.sum(1); S=np.array([(N-K)[s==j].sum(0)/max((N-K)[s==j].sum(),1) for j in(0,1)]); return K+Y[:,None]*S[s]
    def res(p): m=np.maximum(mod(p),1e-6); return (np.sign(N-m)*np.sqrt(np.maximum(2*(m-N+np.where(N>0,N*np.log(np.maximum(N,1)/m),0)),0))).ravel()
    o=least_squares(res,[5.],diff_step=1e-2); return o.x[0],np.linalg.inv(o.jac.T@o.jac)[0,0]**.5,2*o.cost,N.size-len(N)-2*(N.shape[1]-1)-1
if __name__=='__main__':
    build()
    for t in(16,20,25,30): print('from',t,'A8 %.2f+-%.2f chi2 %.0f/%d'%fit(t0=t))
    print('As=.06','%.2f'%fit(As=.06)[0],'As=.2','%.2f'%fit(As=.2)[0],'cos+1','%.2f'%fit(c0=15.83)[0]); off=B.OFF[:,B.es(3.3,7.5)].sum(1)/B.TOFF
    for a in range(4): print('ABCD'[a],'A8 %.2f+-%.2f chi2 %.0f/%d'%fit(bars=[2*a,2*a+1],c0=off[2*a:2*a+2].sum()))
    for c in(0,1): print('cls',c,'A8 %.2f+-%.2f chi2 %.0f/%d'%fit(pats=lambda k:k//81==c))
    d,H,la=zero(); x=idx(d.ps.to_numpy(),TAU['li']); xs=idx(d.ps.to_numpy(),TAU['sh'])
    for a in range(4): p,C,_=reg(H[:,2*a:2*a+2,1].sum(1),np.stack([np.ones(len(d)),x],1)); print('zero','ABCD'[a],p.round(2),np.sqrt(np.diag(C)).round(2))
    # bar constants: windows without protons in beam runs against beam-off, C1
    z=(d.beam)&(la>10); print('zero windows >10 s after a pulse',z.sum()); y=H[:,:,1]; print('beam runs',(y[d.beam].mean(0)/.08).round(2),'beam-off',(y[~d.beam].mean(0)/.08).round(2))
    s=B.H[...,0].sum((0,4)); n=B.NB.sum(); 
