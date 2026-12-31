"""ar36.py -- false 36Ar (= 37Ar data) reactions in the flash runs: energy in the drift gas from alpha / sulphur / chlorine nuclei made by a neutron inside the argon, per run -> ar36.csv"""
import uproot,numpy as np,pandas as pd,glob,os
W='/media/ucla/work/ntof_pass2/holistic9/'; IX=[2,1,3,0]; O=[]
for f in sorted(glob.glob(W+'refflash/out/*_S.*_t0.root')+glob.glob(W+'flashbeam/out/*_t0.root')):
    tag=os.path.basename(f)[:-8]
    try:
        r=uproot.open(f); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0]); e=r['FlashEvt'].arrays(['eventID','drift','ps_w','ps_E'],library='np'); g=r['FlashGroup'].arrays(library='pd')
    except Exception as x: print(tag,x); continue
    if tag=='b4c_S.1': print(g.det.unique(),g.dtypes.to_dict()); print(g[g.origin_vol.astype(str).str.contains('Gas')].groupby(['det','origin_vol','origin_proc','particle']).edep.agg(['size','sum']).sort_values('sum').tail(15))
    w=pd.Series(e['ps_w'],e['eventID']); k=(b-a)/n*.5/26*(1 if '_S' in tag else .86)/1e6
    d=g[g.det==g[g.origin_vol.astype(str).str.contains('Drift')].det.mode().iloc[0]] if False else g
    h=d[(d.origin_vol.astype(str)=='DriftGas')&(d.origin_proc.astype(str)=='neutronInelastic')&d.particle.astype(str).str.match(r'alpha|S3|Cl3')&(d.tmin>1e4)]
    dr=h[h.det.astype(str).isin(['0','drift','Drift'])] if h.det.dtype==object else h[h.det==0]
    q=(dr.edep*dr.eventID.map(w)*k); O.append(dict(tag=tag,total=(e['drift'].sum(1)*e['ps_w']).sum()*k/4,false=q.sum()/4,e=np.sqrt((q**2).sum())/4,n=len(q)))
O=pd.DataFrame(O); O.to_csv('ar36.csv',index=False); print(O.round(3).to_string())
