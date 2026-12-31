"""post.py -- after unblinding: is the new level of the low-energy pairs right? Direct counts by history, model-free; variants of the level."""
import life; from life import *; _X,_Hz,_d,_la,_r,_c=[getattr(life,k) for k in("_X","_Hz","_d","_la","_r","_c")]
con=consts(); a8=con[0][1]; p,C=lowc(a8); xs=_X[:,2]; y=_Hz[:,:,0].sum(1); m=(_X[:,[0,2,3]]@p+.309*a8*_X[:,1]); b=_d.beam.to_numpy()
print('old level: windows of the beam runs only, mean short index %.2f, 28Al index %.1f, li %.3f, rate %.2f Hz ; beam windows incl. own: 3.89, 52.7'%(xs[b].mean(),_X[b,3].mean(),_X[b,1].mean(),y[b].mean()/.08))
for lo,hi in((0,.05),(.05,.5),(.5,1.5),(1.5,2.5),(2.5,3.5),(3.5,4.5),(4.5,8)):
    k=(xs>=lo)&(xs<hi); 
    if k.sum()>5: print(f'short index {lo}-{hi}: n {k.sum()} measured {y[k].mean()/.08:.2f}+-{(max(y[k].sum(),1))**.5/k.sum()/.08:.2f} model {m[k].mean():.2f} (8Li part {.309*a8*_X[k,1].mean():.2f})')
k=xs>2; print('index>2, seconds since last pulse:'); 
for lo,hi in((1.1,1.3),(1.3,2.5),(2.5,3.7),(3.7,20)): q=k&(_la>=lo)&(_la<hi); print(' ',lo,hi,q.sum(),'%.2f+-%.2f model %.2f'%(y[q].mean()/.08,max(y[q].sum(),1)**.5/max(q.sum(),1)/.08,m[q].mean()))
P=fit(con=con,cl=(p,C),hide=False)['tau']
def v(l,**k): o=fit(con=con,hide=False,**{'cl':(p,C),**k}); print(f"{l}: T1/2 {o['tau']*ln2:.2f} ({(o['tau']-P)*ln2:+.2f}) d {o['d']:+.2f} chi2 {o['chi2']:.0f}")
n=p.copy(); n[0]-=0; v('no own-pulse short/28Al in pairs',kl=-(p[1]+p[2])*1.02); 
import const
for T in(5,7.13,11):
    TAU['sh']=T/ln2; W_=W; x=idx(W.ps.to_numpy(),TAU['sh']); XR['sh']=np.array([[x[(_r==r)&(_c==c)].mean() if ((_r==r)&(_c==c)).any() else 0 for c in(0,1)] for r in range(len(B.RUN))])*B.NB; _X[:,2]=idx(_d.ps.to_numpy(),TAU['sh']); c2=lowc(a8); o=fit(con=con,cl=c2,hide=False); print('short',T,'s: level',round(o['const']['KL0'],2),'T1/2 %.2f'%(o['tau']*ln2))
