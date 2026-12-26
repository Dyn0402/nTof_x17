"""regr.py -- 8Li from earlier pulses, own regression. Windows are grouped by run, pulse type and earlier-pulse index i8.
n(run,type,group,t) = q y(run,type) S(type,t) (1 + m i8 + m16 i16) + [cos + A8 i8 + A16 i16] nb dt ; S free in every 1 ms bin, y free per run and type."""
import numpy as np; from scipy.optimize import least_squares
O='/media/dylan/data/x17/holistic2/ref_life/'; z=np.load(O+'grp.npz'); G=z['G'].astype(float); s=z['s']; run=z['run']; TB=z['TB']; EG=z['EG']
COS={0:None}
def run_fit(e=(1,2),arms=range(4),cls=(0,1),t=(20,79),runs=None,mult=(True,False),add=(True,False),cos=14.82,kk=range(6),verbose=False):
    r=np.ones(len(run),bool) if runs is None else runs; k=(TB[:-1]>=t[0])&(TB[1:]<=t[1]); kk=list(kk); n=G[r][:,list(cls)][:,:,kk][:,:,:,list(arms)][:,:,:,:,list(e)][...,k].sum((3,4)); w=s[r][:,list(cls)][:,:,kk]; dt=1e-3
    nb,q,i8,qi8,i16,qi16=[w[...,j] for j in range(6)]; nr,nc,ng,nt=n.shape
    def model(p):
        m8,m16,a8,a16=p; K=(cos*nb+a8*i8+a16*i16)*dt; Q=q+m8*qi8+m16*qi16            # r,c,g
        tot=n.sum((2,3))-K.sum(2)*nt; y=tot/Q.sum(2)                                # r,c
        a=(y[...,None]*Q); S=(n.sum((0,2))-K.sum((0,2))[:,None])/ (a.sum((0,2))[:,None]); S/=S.sum(1,keepdims=True)
        mu=(a.sum(0)[...,None]*S[:,None]*1.0)+K.sum(0)[...,None]; return mu
    N=n.sum(0); fr=[mult[0],mult[1],add[0],add[1]]; sc=np.array([.05,.01,10,1.])
    def res(x): p=np.zeros(4); p[fr]=x*sc[fr]; m=model(p); d=2*(m-N+np.where(N>0,N*np.log(np.maximum(N,1)/m),0)); return (np.sign(N-m)*np.sqrt(np.maximum(d,0))).ravel()
    f=least_squares(res,np.zeros(sum(fr)),diff_step=1e-3); C=np.linalg.inv(f.jac.T@f.jac); p=np.zeros(4); e_=np.zeros(4); p[fr]=f.x*sc[fr]; e_[fr]=np.sqrt(np.diag(C))*sc[fr]; return p,e_,2*f.cost,N.size-nc*nt-nc*(ng-1)*0-sum(fr)
def sh(l,o): p,e,c,n=o; print(f'{l:44s} m8 {p[0]:+.4f}+-{e[0]:.4f} m16 {p[1]:+.4f}+-{e[1]:.4f} A8 {p[2]:6.2f}+-{e[2]:.2f} A16 {p[3]:+.2f}+-{e[3]:.2f} chi2 {c:.0f}/{n}',flush=True)
if __name__=='__main__':
    T=True;F=False
    sh('add 8 only',run_fit(mult=(F,F),add=(T,F))); sh('mult 8 only',run_fit(mult=(T,F),add=(F,F))); sh('both',run_fit()); sh('both, 16N too',run_fit(mult=(T,T),add=(T,T))); sh('mult both, add 8',run_fit(mult=(T,T),add=(T,F)))
    for c in(0,1): sh(f'type {c}',run_fit(cls=(c,)))
    for t in((20,79),(25,79),(30,79),(40,79),(12,79)): sh(f't {t}',run_fit(t=t))
    for a in range(4): sh('arm '+'ABCD'[a],run_fit(arms=(a,),cos=3.7))
    sh('even',run_fit(runs=run%2==0)); sh('odd',run_fit(runs=run%2==1))
    sh('2.5-3.3',run_fit(e=(0,),cos=1.5)); sh('3.3-4.5',run_fit(e=(1,),cos=4.)); sh('4.5-7.5',run_fit(e=(2,),cos=10.7)); sh('8.5-13',run_fit(e=(4,),cos=4.06)); sh('only groups 0-2',run_fit(kk=(0,1,2)))
