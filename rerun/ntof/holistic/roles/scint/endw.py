"""Do the two ends of a wall group count equally in the hardware sum? Fit P(fired) = P Phi(((1+e) a1 + (1-e) a2 - T)/s) near the edge, t > 12 ms, 14 sub-runs. e = relative weight asymmetry. -> endw.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,os
from scipy.optimize import minimize; from scipy.stats import norm
import cand; from edge2 import WT,PT
src=open('cand.py').read().replace("G['dend']=R.sort_values('s').groupby('cl').d.last()","G['dend']=R.sort_values('s').groupby('cl').d.last(); G['r']=R.sort_values('s').groupby('cl').r.last()"); ns={'__name__':'x'}; exec(src,ns); X=[]
for f in sorted(glob.glob('cand2/*.parquet'))[::2][:15]:
    n=os.path.basename(f)[:-8]; q=glob.glob(f'../trigger/pulses/{n}_*.parquet'); q=[z for z in q if 'bunches' not in z][0]; d=pd.read_parquet(q); d=d[d.t_ns>12e6]; P=pd.DataFrame(dict(fam=d.det//4,arm=d.det%4,ch=d.detn,bunch=d.bunch,tof=d.t_ns,amp=d.mV)); C=ns['cands'](P); C=C[C[['p1','p2']].max(axis=1)>1.2*PT[C.arm]]; r=pd.read_parquet(f,columns=['arm','bunch','tof','dt','since','since4','t','tlast']); C=C.merge(r,on=['arm','bunch','tof']); C=C[(C.since>215)&(C.since4>1200)&(C.t<74)]; X.append(C.assign(f=C.dt.abs()<60))
C=pd.concat(X); C.to_parquet('endw_cand.parquet'); S=C[['s0','s1','s2','s3']].to_numpy(); C['g']=S.argmax(1); C['s']=S.max(1); R=[]
for a in range(4):
    for g in range(4):
        d=C[(C.arm==a)&(C.g==g)&(C.s>.6*WT[a])&(C.s<2.2*WT[a])&np.isfinite(C.dend)]; a1=(d.s*d.r).to_numpy(); a2=(d.s*(1-d.r)).to_numpy(); f=d.f.to_numpy()
        def nll(p): e=np.clip(p[3]*norm.cdf(((1+p[0])*a1+(1-p[0])*a2-p[1])/abs(p[2]))+.004,1e-6,1-1e-6); return -(np.log(e[f]).sum()+np.log(1-e[~f]).sum())
        r=min((minimize(nll,[e0,1.08*WT[a],3,.95],method='Nelder-Mead',options=dict(maxiter=1500)) for e0 in(-.3,0,.3)),key=lambda r:r.fun); r0=minimize(lambda q:nll([0,*q]),r.x[1:],method='Nelder-Mead'); R.append(dict(ch='ABCD'[a]+str(g+1),e=r.x[0],T=r.x[1],s=abs(r.x[2]),s_equal=abs(r0.x[1]),dLL=r0.fun-r.fun,n=len(d)))
R=pd.DataFrame(R); R.to_csv('endw.csv',index=False); print(R.round(3).to_string())
