"""h2.py -- height of the short part with the track-calibrated zero; own fit (Poisson, per-run constants); placebo with shifted pulse lists"""
import numpy as np,sys; from multiprocessing import Pool
z=np.load('my.npz'); P=z['P']; run=z['run']; w=np.load('../refsoft/w.npz'); assert (w['run']==run).all(); t=w['t']; B=w['B']; L=np.load('../refsoft/log.npz'); T,Q=L['T'],L['Q']
LIVE=.0793; j=np.searchsorted(T,t-.05)-1; last=t-T[np.maximum(j,0)]; nxt=T[np.minimum(j+1,len(T)-1)]-t
OK=(t>1e6)&~((run>=224588)&(run<=224596))&(last>1.1)&(nxt>.09)&(B[:,:,3:].sum((1,2))<100)
HL=[.839,8.4,134.7,1080.,9284.]
def rate(h,sh=0.):
    l=np.log(2)/h; TT=T+sh; d=np.exp(-l*np.diff(TT,prepend=TT[0])); s=np.empty(len(TT)); v=0.
    for i,(a,q) in enumerate(zip(d.tolist(),Q.tolist())): v=v*a+q; s[i]=v
    k=np.searchsorted(TT,t-.05)-1; return np.where(k>=0,s[np.maximum(k,0)]*np.exp(-np.minimum(l*(t-TT[np.maximum(k,0)]),700)),0)*l*LIVE
u,g=np.unique(run[OK],return_inverse=True); ng=len(u)
def fit(y,X):
    m=np.full(len(y),max(y.mean(),.01)); n=X.shape[1]
    for _ in range(12):   # normal equations with the run constants eliminated
        W=1/m; s0=np.bincount(g,W,ng); Xb=np.stack([np.bincount(g,W*X[:,i],ng)/s0 for i in range(n)],1); yb=np.bincount(g,W*y,ng)/s0; Xc=X-Xb[g]; C=np.linalg.inv((Xc*W[:,None]).T@Xc); b=C@((Xc*W[:,None]).T@y); m=np.maximum(X@b+(yb-Xb@b)[g],.003)
    return b,np.sqrt(np.diag(C))
win=P[:,0].astype(int); G=P[:,1].astype(int); E=P[:,2]; Y=P[:,3]; N=len(run); eY=np.array([-400,-200,-140,-80,-30,30,80,140,200,400.])
q=lambda m:np.bincount(win[m],minlength=N).astype(float)[OK]
def do(a):
    lab,sh,off,sel=a; X=np.stack([rate(HL[0]),rate(HL[1],sh),*[rate(h) for h in HL[2:]]] if sh else [rate(h) for h in HL],1)[OK]; m0=(E>.4)&(E<2)&np.isin(G//4,sel)
    if sh: X=np.c_[X,rate(8.4)[OK]]
    y=Y+off; R=[fit(q(m0&(y>=a)&(y<b)),X) for a,b in zip(eY[:-1],eY[1:])]; lo=fit(q(m0&(y<0)),X); hi=fit(q(m0&(y>=0)),X); tot=fit(q(m0),X); mom=fit(np.bincount(win[m0&(abs(y)<400)],minlength=N).astype(float)[OK],X)
    return lab,np.array([[r[0][1],r[1][1],r[0][2],r[1][2]] for r in R]),[(lo[0][i],lo[1][i],hi[0][i],hi[1][i],tot[0][i],tot[1][i]) for i in(1,2)]
if __name__=='__main__':
    A=[0,1,2,3]; J=[('all',0,0,A),('no A',0,0,[1,2,3]),('no B',0,0,[0,2,3]),('no C',0,0,[0,1,3]),('no D',0,0,[0,1,2]),('zero +20 mm',0,20,A),('zero -20 mm',0,-20,A)]+[(f'placebo {s:+d} s',s,0,A) for s in(-300,-150,-75,75,150,300)]
    with Pool(5) as p: R=p.map(do,J,chunksize=1)
    out={}
    for lab,h,s in R:
        out[lab]=h; print(f'{lab:14s}',*[f"{n}: tot {x[4]:6.1f}+-{x[5]:4.1f} up/down {x[2]/x[0]:5.2f}+-{abs(x[2]/x[0])*np.hypot(x[1]/x[0],x[3]/x[2]):4.2f} |" for n,x in zip(('short','28Al'),s)]); print('      ',h[:,0].round(0),'+-',h[:,1].round(0))
    np.savez('h2.npz',eY=eY,**{k.replace(' ','_'):v for k,v in out.items()})
    M=np.load('../short9/tmpl.npz'); nW,nP=12,8; s=slice(2*nW+nP,2*nW+nP+9)
    for lab in ('all','no A','zero +20 mm','zero -20 mm'):
        h=out[lab]; y,e=h[:,0],h[:,1]; r={}
        for k in M.files:
            v,ve=M[k][0][s],M[k][1][s]
            if v.sum()<=0: continue
            n=(y*v/e**2).sum()/(v*v/e**2).sum(); r[k]=(((y-n*v)**2)/(e**2+(n*ve)**2)).sum()
        print(lab,'chi2 (free size, 8 dof):',{k:round(r[k],1) for k in('bp_cap','bp_wall','bp_plate','bp_coil','bp_frame','al_far','al_post','g178','g613','f_cap','n_cap')})
    pl=np.array([out[k][:,0]/out[k][:,1] for k in out if 'placebo' in k]); print('placebo chi2 to zero, 9 bins each',(pl**2).sum(1).round(1))
