"""na24.py -- candidate 1: 24Na in the pauses. Bands of ref_life. Model per band: const + 56Mn x index56 + 24Na x index24, common to both pauses (windows from 60/110 min on; fast nuclides decayed, 27Mg free in August). -> na24.csv
index = decays/s per atom made per pulse from the full recorded pulse list; 24Na amplitude in counts/decay x atoms/pulse"""
import sys,glob,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/ref_life'); os.chdir('/media/ucla/work/ntof_pass2/holistic2/ref_life')
import numpy as np,pandas as pd
from pause2 import B,load,SET,EP,EW
F='/media/ucla/work/ntof_pass2/holistic3/fastdata/'; L='../lifetime/sing/'; T=[];Q=[]
for f in glob.glob(L+'pulses_*.npz'): z=np.load(f); k=z['t']>1e6; T.append(z['t'][k]); Q.append(z['q'][k])
T=np.concatenate(T);Q=np.concatenate(Q); rng=np.random.default_rng(1)
def idx(t,T12): ta=T12*60/np.log(2); return np.array([(Q[T<x]*np.exp(-(x-T[T<x])/ta)).sum()/ta for x in np.atleast_1d(t)])
def resp(tag):
    d=pd.read_csv(f'{F}simna/{tag}_singles.csv',names='e a k c E'.split()); n=100000; w=(d.k=='w').values; E=d.E*(1+np.where(w,.08,.06)*rng.normal(size=len(d))/np.sqrt(d.E)); return np.array([np.histogram(E[w if k==0 else ~w],(EW,EP)[k])[0][s].sum() for _,k,s in B])/n
RS={t:resp(t) for t in('Na24_cap','Na24_pout','Na24_frame','Na24_post','Na24_wbar','Mg27_cap')}; print(pd.DataFrame(RS,index=[b[0] for b in B]).round(4).to_string())
D={}
for nm in SET:
    t,SP,SW=load(nm); last=float(np.load(f'{L}pulses_{SET[nm][1]}.npz')['t'].max()); b=(t//10).astype(int); u,i=np.unique(b,return_inverse=True); n=np.bincount(i); tm=np.bincount(i,t)/n; k=n>200
    Y=np.stack([np.bincount(i,(SW,SP)[kk][:,:,s].sum((1,2)).astype(float))[k] for _,kk,s in B]); D[nm]=(tm[k],Y/n[k]/.08,np.sqrt(np.maximum(Y,1))/n[k]/.08,last)
def design(nm,mode):
    tm,_,_,last=D[nm]; ab=last+tm*60; c=[np.ones(len(tm)),idx(ab,154.7),idx(ab,898.),idx(ab,9.44)]; return np.stack(c,1)
rows=[]
for lab,use in(('both, one constant',list(SET)),('29 July',['29 July']),('6 Aug',['6 Aug'])):
    for i,bn in enumerate(B):
        X=np.concatenate([design(n,0) for n in use]); y=np.concatenate([D[n][1][i] for n in use]); e=np.concatenate([D[n][2][i] for n in use]); A=X/e[:,None]
        for tag,cols in(('with 24Na',[0,1,2,3]),('without',[0,1,3])):
            a=A[:,cols]; C=np.linalg.pinv(a.T@a); p=C@a.T@(y/e); c2=((y/e-a@p)**2).sum(); r=dict(use=lab,band=bn[0],model=tag,const=p[0],Mn=p[1],eMn=C[1,1]**.5,chi2=c2,ndf=len(y)-len(cols))
            if len(cols)==4: r.update(Na=p[2],eNa=C[2,2]**.5)
            rows.append(r)
R=pd.DataFrame(rows); R.to_csv(F+'na24.csv',index=False); print(R[R.model=='with 24Na'].round(2).to_string())
for lab in R.use.unique():
    r=R[(R.use==lab)&(R.model=='with 24Na')]; w=R[(R.use==lab)&(R.model=='without')]
    for part in('Na24_cap','Na24_pout'):
        q=RS[part]; m=q>0; W=(q/r.eNa.to_numpy()**2); a=(W*r.Na.to_numpy()).sum()/(W*q).sum(); ea=(W*q).sum()**-.5; c=(((r.Na-a*q)/r.eNa)**2).sum(); print(lab,part,f'atoms/pulse needed {a:.0f}+-{ea:.0f}, shape chi2 {c:.0f}/8; chi2 without {w.chi2.sum():.0f}, with {r.chi2.sum():.0f}, ndf {r.ndf.sum()}')
