"""none.py -- T3: plastic singles (no wall condition) without target against production (r_224570), per bar with ref3's gains; y_none(t) = R captures + x 12B. 12B of production from 45-79 ms minus nothing (flat < 1.5 %). -> none.csv"""
import sys,numpy as np,pandas as pd; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic3/room']; import os; os.chdir('/media/ucla/work/ntof_pass2/holistic3/room'); import ll; from ll import mv; O='/media/ucla/work/ntof_pass2/holistic4/pwall/'
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('../ref3/room2/gains_c.csv').set_index(['per','bar']).H; T=29.14; Z={r:np.load(f'../ref3/room2/r_{r}.npz') for r in(224345,224347,224353,224570)}
print('time range',{r:(z['TE'][0],z['TE'][-1]) for r,z in Z.items()})
def h(rs,per,b,lo,hi,te):
    n=np.zeros(len(te)-1); q=0
    for r in rs:
        z=Z[r]; TE,AE=z['TE'],z['AE']; e=mv(np.array([lo,hi]),G[per,b]*P.k[b],P.c[b]*G[per,b]); c=np.array([np.diff(np.interp(e,AE,np.r_[0,np.cumsum(row)]))[0] for row in z['H_'+b]]); cum=np.r_[0,np.cumsum(c)]; n+=np.diff(np.interp(te,TE,cum)); q+=float(z['Q_'+b[0]])
    return n,q
ex=lambda a,b:np.exp(-a/T)-np.exp(-b/T); R=[]
for lo,hi in((3,9),(5.5,8),(8,12),(9,14)):
    for t0 in(4.,8.):
        te=np.linspace(t0,19.9,7)
        for b in('A1','A2','B2','C1','C2','D1'):
            y,q=h([224345,224347,224353],'none',b,lo,hi,te); p,qp=h([224570],'prod',b,lo,hi,te); l,_=h([224570],'prod',b,lo,hi,np.array([45.,79.])); y,vy,p,vp=y/q,np.maximum(y,1)/q**2,p/qp,p/qp**2; B=l[0]/qp/ex(45,79); z=B*ex(te[:-1],te[1:]); c=p-z; X=np.stack([c,z],1); s=np.array([.15,.3])
            for _ in range(4): v=vy+s[0]**2*vp; Ci=np.linalg.inv((X/v[:,None]).T@X); s=Ci@(X/v[:,None]).T@y
            R.append(dict(E=f'{lo}-{hi}',t0=t0,bar=b,R=s[0],x=s[1],e=np.hypot(Ci[1,1]**.5,s[1]/max(l[0],1)**.5),chi2=((y-X@s)**2/v).sum(),capt_over_b=c.sum()/z.sum(),B=B,cut_mV=mv(np.array([lo]),G['none',b]*P.k[b],P.c[b]*G['none',b])[0]))
R=pd.DataFrame(R); R.to_csv(O+'none.csv',index=False); print(R.round(3).to_string())
for k,q in R.groupby(['E','t0']): w=1/q.e**2; m=(w*q.x).sum()/w.sum(); print(k,'x = %.3f +- %.3f chi2 %.1f/5, fit chi2 sum %.0f/24'%(m,w.sum()**-.5,(w*(q.x-m)**2).sum(),q.chi2.sum()))
