"""pts.py -- birth points. (1) counter-born electrons: pts_{plastic,wall,liquid,lsvessel}.csv, points of the 12B field in the counters of arms A and C (geant b12_out_geant2.csv).
(2) 3He(n,x) capture points in the gas of the published capsule at the adopted pose: straight neutrons along +y, beam axis at (-4.3,-1.1) mm + measured profile, absorption by 3He(n,p) 5333 b sqrt(.0253/E) (1/v, so 3He(n,g) = 55 ub sqrt(.0253/E) follows it) -> he3_late.csv (8-76 ms), he3_early.csv (1-8 ms) with captures per 7e12 p (flux.py, once) -> he3_rate.csv"""
import numpy as np,pandas as pd,uproot; from ear2_beam import flux; from scipy.ndimage import map_coordinates
b=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/b12_out_geant2.csv',skiprows=0); b['k']=b.volume.str.split(':').str[0]; b['a']=np.where((b.z_mm.abs()>b.x_mm.abs())&(b.z_mm.abs()>200),1,0)
for k in ('plastic','wall','liquid','lsvessel'): q=b[(b.k==k)&(b.a==1)]; q[['volume','x_mm','y_mm','z_mm']].to_csv(f'pts_{k}.csv',index=False); print(k,len(q),'share of this class in arms A and C',round(len(q)/(b.k==k).sum(),3))
zg=np.array([-29.5,-28,-26,-24,-22,-20,-15,-5,5,15,20,22,24,26,28,30,32,34,36,38,40,44,50.7]); rg=1.08*np.array([.001,6,8,9.165,9.798,10,10,10,10,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75])
C=np.array([-14.78,-35,-9.51]); ax=np.array([-.0489,1,.1594]); ax/=np.linalg.norm(ax); BEAM=(-4.3,-1.1); n3=62.7e-3/3.0160293*.602214    # atoms / (b cm)
f=uproot.open('/tmp/xs_g4/src/data/ear2_profile_july2021_L19.3.root'); H,xe,ze=f['prof_006'].to_numpy(); H=np.clip(H,0,None); H=H/H.sum(); xe,ze=10*xe,10*ze; N,e=flux.per_pulse(); Ec=np.sqrt(e[1:]*e[:-1]); L=19.65; tof=lambda E:72.298*L/np.sqrt(E)/1e3   # ms
rng=np.random.default_rng(4); M=400000; ix=rng.choice(H.size,M,p=H.ravel()); i,j=np.unravel_index(ix,H.shape); x=BEAM[0]+xe[i]+rng.random(M)*(xe[1]-xe[0]); z=BEAM[1]+ze[j]+rng.random(M)*(ze[1]-ze[0]); Y=np.arange(-75,25,.1); O=[]
path=np.zeros((M,len(Y)),np.float32)
for k,y in enumerate(Y):
    v=np.stack([x,np.full(M,y),z],1)-C; s=v@ax; r=np.linalg.norm(v-s[:,None]*ax,axis=1); path[:,k]=(r<np.interp(s,zg,rg,left=-1,right=-1))*.01      # cm
hit=path.sum(1)>0; print('share of beam neutrons that meet the gas',hit.mean()); cum=np.cumsum(path,1)
for nm,lo,hi in (('late',8,76),('early',1,8),('s0',8,12),('s1',12,26),('s2',26,76)):
    m=(tof(Ec)>=lo)&(tof(Ec)<hi); m[Ec<5e-4]&=True; w=N[m]; E=Ec[m]; mu=n3*5333*np.sqrt(.0253/E); A=np.array([(1-np.exp(-u*cum[:,-1])).mean() for u in mu[::max(1,len(mu)//40)]]); a=np.interp(np.arange(len(mu)),np.arange(len(mu))[::max(1,len(mu)//40)],A); nc=(w*a).sum(); O.append(dict(win=nm,lo_ms=lo,hi_ms=hi,n_beam=w.sum(),absorbed_np=nc,ngamma=nc*55e-6/5333))
    if nm in('late','early'):
        p=w*a; k=rng.choice(len(E),M,p=p/p.sum()); t=-np.log(1-rng.random(M)*(1-np.exp(-mu[k]*cum[:,-1])))/mu[k]; ok=hit&(rng.random(M)<(1-np.exp(-mu[k]*cum[:,-1]))/(1-np.exp(-mu[k]*cum[:,-1].max()))); q=(cum<t[:,None]).sum(1).clip(0,len(Y)-1); y=Y[q]
        d=pd.DataFrame(dict(volume='He3Gas',x_mm=x[ok].round(3),y_mm=y[ok].round(3),z_mm=z[ok].round(3))); d.to_csv(f'he3_{nm}.csv',index=False); print(nm,len(d),d.describe().loc[['mean','std','min','max']].round(1).to_string())
O=pd.DataFrame(O); O.to_csv('he3_rate.csv',index=False); print(O.to_string())
