"""w1.py -- slope measured minus slope from the capsule axis to the place, second tracks, data against model (true slope + neigh's errors), by place."""
import sys,os,numpy as np,pandas as pd; HOME=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); import simlib as S; os.chdir(HOME); rng=np.random.default_rng(1)
CAP=np.array([-12.2,-35.,-5.7]); NR=dict(A=239.6,C=-239.6,B=-239.1,D=239.1)
def loc(P,arm): ax=np.isin(arm,('A','C')); n=np.where(ax,2,0); k=np.arange(len(P)); return (P[k,2-n]-CAP[2-n])/np.abs(P[k,n]-CAP[n]),(P[:,1]-CAP[1])/np.abs(P[k,n]-CAP[n])
r=pd.read_parquet('rest.parquet'); a=r.arm2.to_numpy(); r['sx'],r['sy']=loc(r[['p0_x2','p0_y2','p0_z2']].to_numpy(float),a); ax=np.isin(a,('A','C')); dn=np.abs(np.where(ax,r.d_z2,r.d_x2)); r['mx']=np.where(ax,r.d_x2,r.d_z2)/dn; r['my']=r.d_y2/dn; r['w']=1.
j=pd.read_parquet('jw.parquet').sample(200000,replace=True,weights='w',random_state=1); L=np.array(list('DBAC')); b=L[j.arm2]; ax=np.isin(b,('A','C')); G=j[['gx2','gy2','gz2']].to_numpy(float); P=j[['px2','py2','pz2']].to_numpy(float); n=np.where(ax,2,0); k=np.arange(len(j)); lam=(np.array([NR[q] for q in b])-G[k,n])/P[k,n]; Q=G+lam[:,None]*P; m=pd.DataFrame(dict(arm2=b,ke=j.ke2.to_numpy())); m['sx'],m['sy']=loc(Q,b); T=np.stack([P[k,2-n],P[:,1]],1)/np.abs(P[k,n])[:,None]; e=m.ke.to_numpy(); g=.08*(e+.511)/(e*(e+1.022)); E=np.zeros_like(T)
for q in 'ABCD': z=b==q; E[z]=S.err(T[z],q,rng,'cos',0.)
M=T+E+rng.standard_t(5,size=T.shape)/1.12*g[:,None]*(1+T**2); m['mx'],m['my']=M.T; m['tx'],m['ty']=T.T; m=m[(np.abs(M)<.5).all(1)]; m.to_parquet('msm.parquet'); r.to_parquet('rest.parquet')
q=lambda x:np.nanpercentile(x,[2.5,16,50,84,97.5]).round(2) if len(x)>8 else []
for a_ in 'ACD':
    for lo,hi in ((0,.2),(.2,.35),(.35,.5),(.5,.9)):
        for nm,z in (('data',r),('model',m)): z=z[(z.arm2==a_)&z.sx.abs().between(lo,hi)&(z.sy.abs()<.5)]; print(a_,'x',(lo,hi),nm,len(z),'dslope*sign',q((z.mx-z.sx)*np.sign(z.sx)),'| y',q(z.my-z.sy))
