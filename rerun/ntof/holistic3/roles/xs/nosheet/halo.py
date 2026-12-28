"""halo.py -- 12B per 7e12 protons made in plastics, liquids, liquid vessels, wall and chambers by neutrons that leave the floor outside the beam (role beamsim, S2_outside, with and without the edge particles S2_rest). Straight lines, even fluence over the ring of each class at its own height, no scattering in the hall. Carbon masses and scattered part: geant/field/production.csv. Cross section TALYS and TENDL shapes. -> halo.csv
Coordinates: height above target; detector centre 1965 cm = y 0 of the detector frame (role flight, 19.63-19.68 m)."""
import numpy as np,pandas as pd; W='/media/ucla/work/ntof_pass2/'; F=W+'holistic2/geant/field/'
T,U=pd.read_csv(F+'sigma_np.csv'),pd.read_csv(F+'sigma_np_tendl.csv'); sg=lambda E,Q:np.interp(E,Q.E_MeV,Q.sigma_mb,left=0,right=Q.sigma_mb.iloc[-1])*(E>13.6)*1e-27
V=pd.read_csv(F+'b12_out_geant2.csv'); V['cls']=V.volume.str.split(':').str[0]; M=pd.read_csv(F+'production.csv').set_index('cls'); R=[]
for src,f in(('floor field',W+'holistic3/beamsim/source/S2_outside.npy'),('floor field + collimator edge',W+'holistic3/room/src/S2_rest.npy')):
    a=np.load(f); a=a[(a['pdg']==2112)&(a['E']>13.6)]; 
    for c in('plastic','liquid','lsvessel','wall','chamber'):
        v=V[V.cls==c]; r=np.hypot(v.x_mm,v.z_mm)/10; r0,r1=np.percentile(r,[2,98]); ys=np.percentile(v.y_mm/10,[10,30,50,70,90]); out={'T':[],'U':[]}; err=[]
        for y in ys:
            d=(1965+y-1847)/np.maximum(a['uz'],.02); x=np.hypot(a['x']+a['ux']*d,a['y']+a['uy']*d); k=(x>r0)&(x<r1); flu=a['w']*k/np.maximum(a['uz'],.1)/(np.pi*(r1**2-r0**2))
            for q,Q in(('T',T),('U',U)): z=flu*sg(a['E'].astype(float),Q)*M.carbon_g[c]/12*6.022e23; out[q].append(z.sum()); 
            err.append((z**2).sum()**.5/max(z.sum(),1e-9))
        R.append(dict(source=src,cls=c,r_cm=f'{r0:.0f}-{r1:.0f}',halo_talys=np.mean(out['T']),halo_tendl=np.mean(out['U']),rel_err=np.mean(err),n_rec=int(k.sum()),scattered=M.per_pulse[c]))
R=pd.DataFrame(R); R['total']=R.halo_talys+R.scattered; R.to_csv(W+'holistic3/xs/nosheet/halo.csv',index=False); print(R.round(3).to_string()); print(R.groupby('source')[['halo_talys','halo_tendl','scattered','total']].sum())
