"""hyp.py -- if the whole excess came from one source group: chi2 of six shares per chamber (up, right, edge, upper half, steep x, steep y), 12 numbers, error = Geant4 statistics (+) .04 for the efficiency of the chamber, and the ratio of the excess C / A (error 12 %); correlations of the shares taken from bootstrap of the Geant4 tracks -> hyp.csv"""
import numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; S=pd.read_parquet(ME+'simtracks.parquet'); S=S[(S.arm>1)&S.off&S.t.between(3,16)].reset_index(drop=True); q=pd.read_parquet(ME+'sample.parquet',filters=[('late','=',0)]); q=q[q.off]; T=pd.read_csv(ME+'table1.csv'); T=T[(T.lo==3)&(T.hi==16)].set_index('arm')
F=lambda x,y,tx,ty:np.stack([ty>0,tx>0,abs(x)>160,y>0,abs(tx)>.3,abs(ty)>.3],1).astype(float)
dat=np.r_[[ (F(*[d[c].to_numpy(float) for c in('x_local','y_local','tanx','tany')])*d.W.to_numpy()[:,None]).sum(0)/d.W.sum() for d in(q[q.arm=='A'],q[q.arm=='C'])]].ravel(); fs=F(*[S[c].to_numpy(float) for c in('X','Y','TX','TY')]); R=T.off[['A','C']].to_numpy()
G=S.grp.replace({'own chamber':'chambers (frames, boards)','other chambers':'chambers (frames, boards)','target holder':'capsule'}).to_numpy(); arm=S.arm.to_numpy()-2; w=S.wt.to_numpy(); r=np.random.default_rng(1); u,j=np.unique(S.pt.astype(str)+S.set,return_inverse=True)
def pred(w,h):
    """shares and C/A of the excess, group h (or all) scaled so that A + C has the rate of the data"""
    b=np.array([w[arm==k].sum() for k in(0,1)]); g=w*(G==h) if h!='all' else w; ex=np.array([g[arm==k].sum() for k in(0,1)]); x=(R.sum()-b.sum())/ex.sum(); t=w+x*g; return np.r_[np.concatenate([(fs*t[:,None])[arm==k].sum(0)/t[arm==k].sum() for k in(0,1)]),np.log(t[arm==1].sum()/t[arm==0].sum())]
O=[]
for h in ['all']+sorted(set(G)):
    p=pred(w,h); B=[]
    for _ in range(300): W=w*r.poisson(1,len(u))[j]; B.append(pred(W,h)) if (W*(G==h)).sum()>0 or h=='all' else 0
    B=np.array(B); C=np.cov(B.T)+np.diag(np.r_[np.full(12,.04**2),.12**2]); D=np.r_[dat,np.log(R[1]/R[0])]-p; n=(w[G==h].sum()**2/(w[G==h]**2).sum()) if h!='all' else w.sum()**2/(w**2).sum(); x=(R.sum()-w.sum())/(w[G==h].sum() if h!='all' else w.sum()); O.append(dict(source=h,eff_tracks=n,times=1+x,chi2=D@np.linalg.solve(C,D),ndf=13,CA=np.exp(p[-1]),up=p[[0,6]].mean(),right=p[[1,7]].mean(),edge=p[[2,8]].mean()))
O=pd.DataFrame(O); from scipy.stats import chi2; O['p']=chi2.sf(O.chi2,13); O.to_csv(ME+'hyp.csv',index=False); print('data C/A',R[1]/R[0],dat.round(2)); print(O.round(3).to_string())
