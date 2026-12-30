"""leak2.py -- fitted capsule peak in tracks that are NOT from the capsule: frame captures (sim/off_*: all four runs' groups) and the 3He room run (all arms, everything but the capsule), measured reconstruction errors of height.simh, shift 0, +-3 or free -> leak2.csv"""
import os,sys,glob,numpy as np,pandas as pd; os.chdir('../../holistic4/captrk'); sys.path.insert(0,'.'); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import height as HT; from simcap import load
XB=np.arange(-150,151,10.); xc=(XB[1:]+XB[:-1])/2; O=[]; r=np.random.default_rng(3)
def fit(h,v,cx,S):
    best=None; w=1/np.sqrt(v)
    for s in S: t=np.histogram(cx+s,XB)[0]/len(cx); A=np.c_[t,np.ones(30),xc/100,(xc/100)**2]*w[:,None]; C=np.linalg.inv(A.T@A); p=C@A.T@(h*w); c=((h*w-A@p)**2).sum(); best=(c,p[0],C[0,0]**.5) if best is None or c<best[0] else best
    return best
N,T,e=load('sim/off_*_arms.parquet'); R=pd.read_parquet('room_clu.parquet'); R=R[(R.kind!=3)&(R.ntr>0)&(R.trig>0)&(R.tu.abs()<.5)&(R.tv.abs()<.5)&R.ms.between(1.05,25)]; cap=R.name.fillna('').str.startswith('He3Cap')
for ia,a in enumerate('AC'):
    c,x0,_=HT.simh('simtrk.parquet',a,8); cx=(c.x-x0).to_numpy(); res=HT.B.resid(a); D=HT.P.D_PLANE; q=e[e.arm==2+ia].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event'])
    sets={'frames':(q.x0.to_numpy(),np.ones(len(q))/4,(q.job+q.event.astype(str)).to_numpy())}
    for nm,ms in (('room 1-5 ms',(1,5)),('room 5-25 ms',(5,25))):
        z=R[~cap&(R.arm==2+ia)&R.ms.between(*ms)]; xr=(z.u-239.6*z.tu); med=np.median((R.u-239.6*R.tu)[cap&(R.arm==2+ia)]); sets[nm]=(xr.to_numpy()-med+x0,(z.w*z.trig).to_numpy(),np.arange(len(z)))
    for nm,(x,w,k) in sets.items():
        L=[]
        for b in range(60):      # bootstrap over events
            u,inv=np.unique(k,return_inverse=True); m=np.bincount(r.integers(0,len(u),len(u)),minlength=len(u))[inv] if b else np.ones(len(x)); i=np.repeat(np.arange(len(x)),8); rr=res.iloc[r.integers(0,len(res),len(i))]; X=x[i]+rr.du.to_numpy()-rr.dtu.to_numpy()*D-x0; W=(w*m)[i]/8; h=np.histogram(X,XB,weights=W)[0]; v=np.full(30,h.mean()*max(w.mean(),1e-9))+h*w.mean()*.5+1e-9; L.append([fit(h,v,cx,S)[1]/h.sum() for S in ((0,),(-3,),(3,),np.arange(-8,9))])
        L=np.array(L); O.append((nm,a,len(np.unique(k)),*L[0],*L[1:].std(0)[[0,3]]))
O=pd.DataFrame(O,columns='sample arm events s0 s-3 s+3 free e_s0 e_free'.split()); O.to_csv('../../holistic6/earlytrk/leak2.csv',index=False); print(O.round(3).to_string())
for c,ec in (('s0','e_s0'),('free','e_free')): w=1/O[ec]**2; print(c,'mean %.3f +- %.3f'%((O[c]*w).sum()/w.sum(),w.sum()**-.5))
