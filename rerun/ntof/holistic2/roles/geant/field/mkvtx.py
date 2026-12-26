"""mkvtx.py <outside files,comma> <capsule files,comma> -- 12C(n,p)12B points (run_field*.sh) -> vertex libraries for --pair-vertex-lib and the production per class.
 b12_out_geant2.csv   volume,x_mm,y_mm,z_mm ; volume = <class>:<logical volume>, classes plastic, wall, liquid, lsvessel, chamber, wrap, air (select with --pair-vertex-vol plastic: etc.)
 b12_caps_talys.csv   the same for the capsule's CFRP (class caps)
 production.csv       12B per neutron of 13.6-200 MeV, per nominal pulse (7e12 p), relative to the capsule; also with the TENDL-2009 shape (reweighted)"""
import sys,numpy as np,pandas as pd,uproot; sys.path.insert(0,'..')
D='../g4/MX17_Full_Geant/data/'
def cls(v):
    if v.startswith('He3Cap'): return 'caps'
    if v=='PlasticScint': return 'wall'
    if v in('BackScintL','BackScintR'): return 'plastic'
    if v.startswith('BackScintTape'): return 'wrap'
    if v=='LiqScint_1': return 'liquid'
    if v=='LS_VesselCFRP': return 'lsvessel'
    if v=='World': return 'air'
    return 'chamber'
def load(fs):
    d=pd.concat([pd.read_csv(f+'_np.csv') for f in fs.split(',')],ignore_index=True); m=pd.DataFrame({'volume':d.volume.unique()}); m['cls']=m.volume.map(cls); return d.merge(m,on='volume'),1e7*len(fs.split(','))
o,No=load(sys.argv[1]); c,Nc=load(sys.argv[2]); o=o[o.cls!='caps']; c=c[c.cls=='caps']
v,e=uproot.open(D+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); lo=np.clip(e[:-1],1.36e7,2e8); hi=np.clip(e[1:],1.36e7,2e8); Npulse=(v*np.log(np.maximum(hi,1)/np.maximum(lo,1))).sum(); print('neutrons 13.6-200 MeV per nominal pulse %.3g'%Npulse)
T=pd.read_csv('sigma_np.csv'); U=pd.read_csv('sigma_np_tendl.csv'); r=lambda E:np.interp(E,U.E_MeV,U.sigma_mb)/np.interp(E,T.E_MeV,T.sigma_mb)
R=[]
for d,N in((o,No),(c,Nc)):
    d['w2']=d.weight*r(d.E_MeV)
    for k,q in d.groupby('cls'): nstep=q.groupby([q.E_MeV,q.arm]).ngroups; R.append(dict(cls=k,points=len(q),independent_steps=nstep,per_neutron=q.weight.sum()/N,rel_err=nstep**-.5,tendl=q.w2.sum()/N,E_median=q.E_MeV.median(),arm_D=(q.arm==0).mean(),arm_B=(q.arm==1).mean(),arm_A=(q.arm==2).mean(),arm_C=(q.arm==3).mean()))
R=pd.DataFrame(R).set_index('cls'); R['per_pulse']=R.per_neutron*Npulse; R['rel_caps']=R.per_neutron/R.per_neutron['caps']; R['rel_caps_tendl']=R.tendl/R.tendl['caps']; R.sort_values('per_neutron',ascending=False).to_csv('production.csv',float_format='%.5g'); print(R.sort_values('per_neutron',ascending=False).drop(columns='tendl').to_string(float_format='%.4g'))
ch=o[o.cls=='chamber']; print((ch.groupby('volume').weight.sum()/ch.weight.sum()).sort_values(ascending=False).head(12).round(3).to_string())
g=np.random.default_rng(1)
for d,n in((o,'b12_out_geant2.csv'),(c,'b12_caps_talys.csv')):
    q=d.iloc[g.permutation(len(d))]; pd.DataFrame(dict(volume=q.cls+':'+q.volume,x_mm=q.x_mm.round(3),y_mm=q.y_mm.round(3),z_mm=q.z_mm.round(3))).to_csv(n,index=False); print(n,len(q))
