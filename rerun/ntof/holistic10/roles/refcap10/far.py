"""far.py -- tracks of A, C from places beyond 1.3 m, from the flat single-photon runs (cone-directed, weighted with the measured lines); same cuts as trk.py -> far.csv"""
import glob,re,os,numpy as np,pandas as pd,uproot; from ntof_calorimetry import scint_cal as sc; from fan import spec,B
os.chdir('/media/ucla/work/ntof_pass2/holistic4/captrk'); from sept26_prelim_analysis import capsule_b12 as Bc
GAP={2:27.7,3:29.1}; REC={2:.895,3:.842}; r=np.random.default_rng(6); F=[f for f in sorted(glob.glob(B+'f_3he_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; PT={n:(lambda p:p[p.Z!=1].reset_index(drop=True))(pd.read_parquet(B+n)) for n in('pts_f.parquet','pts_3he.parquet')}; O=[]; NF=sum(int(re.search(r'_(\d+)_clu',f)[1])>=100 for f in F); NN=len(F)-NF
for f in F:
    sd=int(re.search(r'_(\d+)_clu',f)[1]); P=PT['pts_f.parquet' if sd<=3 else 'pts_3he.parquet']; x=uproot.open(f)['clu'].arrays(['ev','p','g','arm','ntr','tu','tv','u','v'],library='np'); q=np.load(B+f'src_3he_{sd}.npz')
    for i in(2,3):
        a='DBAC'[i]; k=np.flatnonzero((x['arm']==i)&(x['ntr']>0)); e=x['ev'][k]; p=q['pt'][e]; pr=np.mean([np.asarray(sc.triggers(x['p'][k].astype(float),x['g'][k].astype(float),a,r,period='prod')[0]) for _ in range(20)],0); R=Bc.resid(a); j=r.integers(0,len(R),len(k)); G=GAP[i]
        X=x['u'][k]+x['tu'][k]*G+R.du.to_numpy()[j]; Y=x['v'][k]+x['tv'][k]*G+R.dv.to_numpy()[j]; tx=x['tu'][k]+R.dtu.to_numpy()[j]; ty=x['tv'][k]+R.dtv.to_numpy()[j]; xx=P.iloc[p]; O.append(pd.DataFrame(dict(arm=a,px=X-239.6*tx,ok=(abs(X)<200)&(abs(Y)<200)&(abs(tx)<.5)&(abs(ty)<.5),pt=p+(sd>3)*10**7,Z=q['Z'][e],lo=q['lo'][e],t=xx.t.to_numpy()/1e6,D=np.sqrt(xx.x**2+xx.y**2+xx.z**2).to_numpy(),cap=xx['name'].str.startswith('He3Cap').to_numpy(),w=q['w'][e]*8.3/(NF if sd>=100 else NN)*pr*np.where(np.sqrt(xx.x**2+xx.y**2+xx.z**2).to_numpy()>1300,((sd>=100)*NF*.8/max(NF,1)+(sd<100)*.2) if NF else 1.,1.)*REC[i],E=q['E'][e])))
d=pd.concat(O,ignore_index=True)
for s in 'MG': d[s]=[w*spec(s,int(z),np.array([e]))[0] for w,z,e in zip(d.w,d.Z,d.E)]
for a in 'AC': m=(d.arm==a)&d.cap&(d.px.abs()<80)&(d.w>0); d.loc[d.arm==a,'px']-=np.median(d.px[m])
k=d[d.ok&d.t.between(3,16)&(d.w>0)]; er=lambda q:np.sqrt((q.groupby('pt').M.sum()**2).sum()); T=[]
for nm,m in(('capsule',k.cap),('near',~k.cap&(k.D<=1300)),('far < 2 eV',(k.D>1300)&(k.lo<1)),('far > 2 eV',(k.D>1300)&(k.lo>1))):
    for s,o in(('off',k.px.abs()>40),('on',k.px.abs()<=40)): z=k[m&o]; T.append(dict(source=nm,side=s,A=z.M[z.arm=='A'].sum(),C=z.M[z.arm=='C'].sum(),sum=z.M.sum(),err=er(z),n=len(z)))
T=pd.DataFrame(T); T.to_csv('/media/ucla/work/ntof_pass2/holistic10/refcap10/far.csv',index=False); print(len(F),'runs'); print(T.round(3).to_string())
