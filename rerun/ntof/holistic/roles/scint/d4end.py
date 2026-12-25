"""Why does the wall D group-4 edge jump in runs 135-143? Free relative weight of the two ends in the hardware sum, by run set; also amplitudes and end ratio of the same candidates. P(fired)=P Phi((g7 a7 + g8 a8 - 38.4)/s). -> d4end.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,os
from scipy.optimize import minimize; from scipy.stats import norm
from edge2 import WT,PT
src=open('cand.py').read().replace("G['dend']=R.sort_values('s').groupby('cl').d.last()","G['dend']=R.sort_values('s').groupby('cl').d.last(); G['r']=R.sort_values('s').groupby('cl').r.last()"); ns={'__name__':'x'}; exec(src,ns); X=[]
for f in sorted(glob.glob('cand2/*.parquet')):
    n=os.path.basename(f)[:-8]; run=int(n.split('_')[1])
    if run not in(114,116,118,124,128,130,132,135,141,143,145,160,162): continue
    q=[z for z in glob.glob(f'../trigger/pulses/{n}_*.parquet') if 'bunches' not in z][0]; d=pd.read_parquet(q,filters=[('t_ns','>',12e6)]); d=d[d.det%4==3]; P=pd.DataFrame(dict(fam=d.det//4,arm=d.det%4,ch=d.detn,bunch=d.bunch,tof=d.t_ns,amp=d.mV)); C=ns['cands'](P); C=C[C[['p1','p2']].max(axis=1)>1.2*PT[C.arm]]
    r=pd.read_parquet(f,columns=['arm','bunch','tof','dt','since','since4','t']); C=C.merge(r,on=['arm','bunch','tof']); C=C[(C.since>215)&(C.since4>1200)&(C.t<74)]; X.append(C.assign(f=C.dt.abs()<60,run=run))
C=pd.concat(X); S=C[['s0','s1','s2','s3']].to_numpy(); C['g']=S.argmax(1); C['s']=S.max(1); R=[]
for lab,rr in(('114-124',(114,116,118,124)),('128-132',(128,130,132)),('135',(135,)),('141',(141,)),('143',(143,)),('145',(145,)),('160-162',(160,162))):
  for g in(1,2,3,4):
    d=C[C.run.isin(rr)&(C.g==g-1)&(C.s>20)&(C.s<110)&C.dend.notna()]; T0={1:39.6,2:41.5,3:43.5,4:38.4}[g]; a1=(d.s*d.r).to_numpy(); a2=(d.s*(1-d.r)).to_numpy(); f=d.f.to_numpy()
    def nll(p): e=np.clip(p[3]*norm.cdf((p[0]*a1+p[1]*a2-T0)/abs(p[2]))+.003,1e-6,1-1e-6); return -(np.log(e[f]).sum()+np.log(1-e[~f]).sum())
    r=min((minimize(nll,[x,y,2,.95],method='Nelder-Mead',options=dict(maxiter=3000)) for x,y in((1,1),(.6,1),(1,.6),(.8,.8))),key=lambda r:r.fun); eq=min((minimize(lambda q:nll([q[0],q[0],q[1],q[2]]),[x,2,.95],method='Nelder-Mead') for x in(1,.8)),key=lambda r:r.fun)
    B=[]; rng=np.random.default_rng(2); A1,A2,F=a1,a2,f
    for k in range(12): i=rng.integers(0,len(F),len(F)); a1,a2,f=A1[i],A2[i],F[i]; B.append(minimize(nll,r.x,method='Nelder-Mead').x[:2])
    b=np.std(B,0); R.append(dict(runs=lab,group=g,n=len(d),w_odd=r.x[0],e_odd=b[0],w_even=r.x[1],e_even=b[1],s=abs(r.x[2]),P=r.x[3],dLL_vs_equal=eq.fun-r.fun,med_odd=np.median(A1),med_even=np.median(A2)))
R=pd.DataFrame(R); R.to_csv('d4end.csv',index=False); print(R.sort_values(['group','runs']).round(2).to_string())
