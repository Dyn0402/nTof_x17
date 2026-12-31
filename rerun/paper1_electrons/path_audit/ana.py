import numpy as np,sys,os
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); sys.dont_write_bytecode=True
O=os.path.dirname(os.path.abspath(__file__)); zg=np.linspace(0,30,61)
core=None
from scipy.optimize import brentq; from scipy.stats import norm
def core(t):
    t=t[np.isfinite(t)]; c=np.quantile(abs(t),.98); v=np.mean(t[abs(t)<c]**2)
    return brentq(lambda s: s*s*(1-2*(c/s)*norm.pdf(c/s)/(2*norm.cdf(c/s)-1))-v,.3*v**.5,3*v**.5)
s68=lambda a:np.quantile(abs(a-np.median(a)),.68)
print('PART 1 old cache (1e5 ev, x and y) then new run; rms dev median/mean/rms-of, frac rmsdev>.12, maxdev>.12 .3 .78 one projection, maxdev>.78 either; angles deg core/s68/rms exit, fit')
def line(tag,dev,mx,ex,fi,mm=None):
    a=np.degrees(np.arctan(ex)); f=np.degrees(np.arctan(fi)); 
    print(f'{tag:8s} med {np.median(dev):.4f} mean {dev.mean():.4f} rms {np.mean(dev**2)**.5:.4f} q95 {np.quantile(dev,.95):.3f} | rmsdev>.12 {100*np.mean(dev>.12):.2f}% >.3 {100*np.mean(dev>.3):.2f} >.78 {100*np.mean(dev>.78):.2f} | max med {np.median(mx):.3f} >.12 {100*np.mean(mx>.12):.1f} >.3 {100*np.mean(mx>.3):.2f} >.78 {100*np.mean(mx>.78):.2f} either {100*np.mean(mm>.78) if mm is not None else np.nan:.2f} | exit core {core(a):.2f} s68 {s68(a):.2f} rms {a.std():.2f} fit core {core(f):.2f} s68 {s68(f):.2f} rms {f.std():.2f} fit>3deg {100*np.mean(abs(f)>3):.1f}% >5deg {100*np.mean(abs(f)>5):.2f}')
for t in (3,4,6,8,12,16,'mu'):
    d=np.load(f'/media/ucla/work/claude-jobs/gas_scatter_g4/g4_'+('mu4000' if t=='mu' else f'e{t}')+'.npz'); ok=d['status']==1
    r=lambda k:np.r_[d[k+'x'][ok],d[k+'y'][ok]]
    line(f'old {t}',r('dev'),r('maxres'),np.tan(r('th')),np.tan(r('f')),np.maximum(d['maxresx'][ok],d['maxresy'][ok]))
zc=zg-15; S=(zc**2).sum()
def load(tag,tan0=0.):
    d=np.load(f'{O}/out/{tag}.npz'); X,E=d['X'].astype(float),d['E']; ok=np.isfinite(X[:,0])
    X=X[ok]-tan0*zg; ex=E[ok,1]-tan0; return X,ex,d['Q'][ok],d['C'][ok],E[ok]
for tag,t0 in (('e2',0),('e3',0),('e4',0),('e6',0),('e8',0),('e12',0),('e16',0),('p2',0),('p3',0),('p8',0),('e3t',.3),('e8t',.3),('mu1',0),('mu4',0)):
    X,ex,Q,C,E=load(tag,t0); sl=X@zc/S; R=X-X.mean(1)[:,None]-sl[:,None]*zc
    line(tag,np.sqrt((R**2).mean(1)),abs(R).max(1),ex,sl)
    q=Q.sum(1); print(f'         edep keV median {np.median(q):.2f} mean {q.mean():.2f}; 2.1 mm bin median {np.median(Q):.3f}; loss mean {1e3*E[:,3].mean():.1f}; delta centroid shift |C/Q| >.3mm per bin {100*np.mean(abs(C/np.maximum(Q,1e-3))>.3):.2f}%; events any bin >.78: {100*np.mean((abs(C/np.maximum(Q,1e-3))>.78).any(1)):.1f}%')
