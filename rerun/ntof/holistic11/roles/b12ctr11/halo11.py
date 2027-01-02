"""halo11.py -- what the floor field of beamsim (S2_outside, per 7e12 protons, outside the beam) gives at the counters: fluence above 13.6 MeV against radius at detector height, 12B atoms per class and 1 kg of carbon, with bootstrap error over the S1 events. Straight lines, no hall. -> halo_r.csv, halo_cls.csv"""
import numpy as np,pandas as pd; W='/media/ucla/work/ntof_pass2/'; F=W+'holistic2/geant/field/'; T,U=pd.read_csv(F+'sigma_np.csv'),pd.read_csv(F+'sigma_np_tendl.csv'); sg=lambda E,Q:np.interp(E,Q.E_MeV,Q.sigma_mb,left=0,right=Q.sigma_mb.iloc[-1])*(E>13.6)*1e-27
a=np.load(W+'holistic3/beamsim/source/S2_outside.npy'); a=a[(a['pdg']==2112)&(a['E']>13.6)]; E=a['E'].astype(float); M=pd.read_csv(F+'production.csv').set_index('cls'); rg=np.random.default_rng(1); ids,iv=np.unique(a['idx'],return_inverse=True)
def ring(r0,r1,ys):
    f=np.zeros(len(a))
    for y in ys: d=(1965+y-1847)/np.maximum(a['uz'],.02); x=np.hypot(a['x']+a['ux']*d,a['y']+a['uy']*d); f+=a['w']*((x>r0)&(x<r1))/np.maximum(a['uz'],.1)/(np.pi*(r1**2-r0**2))/len(ys)
    return f
def boot(v): B=np.array([np.bincount(iv,weights=v,minlength=len(ids))@rg.multinomial(len(ids),np.full(len(ids),1/len(ids))) for _ in range(300)]); return B.std()
R=[]
for r0,r1 in((5,10),(10,20),(20,30),(30,40),(40,50),(50,65),(65,90),(90,150)):
    f=ring(r0,r1,(-15,0,15)); R.append(dict(r=f'{r0}-{r1}',flu=f.sum(),e=boot(f),Emed=np.median(np.repeat(E[f>0],1)) if (f>0).any() else 0,sig_talys_mb=(f*sg(E,T)).sum()/f.sum()*1e27,b12_per_kgC=(f*sg(E,T)).sum()*1e3/12*6.022e23,e_b12=boot(f*sg(E,T))*1e3/12*6.022e23,b12_tendl=(f*sg(E,U)).sum()*1e3/12*6.022e23))
R=pd.DataFrame(R); R.to_csv('halo_r.csv',index=False); print(R.round(3).to_string())
V=pd.read_csv(F+'b12_out_geant2.csv'); V['cls']=V.volume.str.split(':').str[0]; O=[]
for c in('plastic','liquid','lsvessel','wall','chamber'):
    v=V[V.cls==c]; r=np.hypot(v.x_mm,v.z_mm)/10; r0,r1=np.percentile(r,[2,98]); ys=np.percentile(v.y_mm/10,np.arange(5,100,10)); f=ring(r0,r1,ys); k=M.carbon_g[c]/12*6.022e23; O.append(dict(cls=c,r=f'{r0:.0f}-{r1:.0f}',flu=f.sum(),e_flu=boot(f),floor_talys=(f*sg(E,T)).sum()*k,e=boot(f*sg(E,T))*k,floor_tendl=(f*sg(E,U)).sum()*k,scattered=M.per_pulse[c]))
O=pd.DataFrame(O); O.to_csv('halo_cls.csv',index=False); print(O.round(2).to_string()); print('beam > 13.6 MeV on the capsule: sigma at 20,50,100,150 MeV talys',sg(np.array([16,20,30,50,100,150,200.]),T)*1e27,'tendl',sg(np.array([16,20,30,50,100,150,200.]),U)*1e27)
