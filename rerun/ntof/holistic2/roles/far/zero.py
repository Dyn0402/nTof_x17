"""zero.py -- (a) result: raw-clock group offsets from beam electrons (two-peak centre), transferred to beam-off muons; muon height from the end-to-end time difference. -> zero.csv"""
import numpy as np,pandas as pd; from ac_mu import two
R=[]; C={'AC':14.22,'BD':-12.42}
for p in ('AC','BD'):
    on=pd.read_parquet(f'cache/raw_on_{p}.parquet'); off=pd.read_parquet(f'cache/raw_off_{p}.parquet'); on=on[(on.g0==on.wg0)&(on.g1==on.wg1)]
    on['z']=on.t0-on.t1-(on.dw-C[p]); on=on[(on.dw-C[p]).abs()<5]
    # offset per group pair, additive: o0[g0]-o1[g1]
    def X(d): return np.c_[np.ones(len(d)),*[(d.g0==g)*1. for g in(1,2,3)],*[-(d.g1==g)*1. for g in(1,2,3)],np.log(d.aa0/800),np.log(d.aa1/800)]
    k=np.ones(len(on),bool); 
    for _ in range(6): c=np.linalg.lstsq(X(on)[k],on.z[k],rcond=None)[0]; r=on.z-X(on)@c; k=(r.abs()<3*1.48*np.median(r.abs())).to_numpy()
    print(p,'on: offsets',c.round(2),'resid s',round(1.48*np.median(r.abs()),2)); 
    m=on.assign(r=r).groupby('run').r.median(); print('   run scatter of the raw-clock offset: sd %.2f ns, max |%.2f|'%(m.std(),m.abs().max()))
    off['z']=off.t0-off.t1-X(off)@c; off['e0']=off.dd0-off.groupby('g0').dd0.transform('median'); off['e1']=off.dd1-off.groupby('g1').dd1.transform('median')
    sg={'A':1,'B':1,'C':1,'D':-1}; # odd detn = TOP on A,B,C and BOTTOM on D (scint F9): higher hit -> top end earlier -> dd1odd smaller
    h0,h1=-sg[p[0]]*off.e0,-sg[p[1]]*off.e1; off['up']=h0-h1; q=off[(off.z.abs()<8)]
    for nm,k in (('all beam-off pairs',q.up.abs()>=0),('both plastics fired',(q.pa0>1500)&(q.pa1>1500))):
        s=q[k]; f=two(s.z.to_numpy()); g=np.random.default_rng(1); e=np.std([two(s.z.sample(len(s),replace=True,random_state=i).to_numpy())[0] for i in range(15)]); u,v=s[s.up>4].z,s[s.up<-4].z
        print('  off',nm,'n',len(s),'zero %+.2f +- %.2f'%(f[0],e),'half step %.2f width %.2f'%f[1:3],'| higher at',p[0],'n',len(u),'first wall is',p[0],'in %.3f'%(u<f[0]).mean(),'median %+.2f'%u.median(),'| higher at',p[1],'n',len(v),'%.3f'%(v>f[0]).mean(),'median %+.2f'%v.median()); R.append(dict(pair=p,sample=nm,n=len(s),zero=f[0],err=e,half_step=f[1],sigma=f[2],n_hi0=len(u),ok0=(u<f[0]).mean(),med0=u.median(),n_hi1=len(v),ok1=(v>f[0]).mean(),med1=v.median()))
    for a,b in ((224678,224681),(224682,224684),(224685,224687)): s=q[q.run.between(a,b)]; print('   runs',a,b,len(s),np.round(two(s.z.to_numpy()),2)[:3])
    off.to_parquet(f'cache/off_{p}.parquet')
pd.DataFrame(R).round(3).to_csv('zero.csv',index=False)
