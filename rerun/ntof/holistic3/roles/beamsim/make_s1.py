"""make_s1.py -- source S1 for role room: the beam at L = 1505 cm (13 cm below the second collimator), all particles of n_TOF's phase-4 FLUKA dump, all energies and times.
Each dump particle is a point source, isotropic inside the 5 deg dump cone (checked flat to 3 %), aimed at a disc at the collimator entrance (L = 1518.27 cm), dropped if it hits the first collimator.
Two parts: 'ap' = aimed at r < 3.5 cm (enters the bore), 'face' = 3.5 < r < 16 cm (hits the steel face).  w = particles per 7e12 recorded protons.
Neutrons are also rescaled to the published flux file (energy dependent, wfile/w = file/dump); photons keep the FLUKA number.  -> source/S1_*.npy, S1_summary.json"""
import sys,glob,json; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17']
import numpy as np; W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; import flux_compare as X; from ear2_beam import optical_transport as O
REC=np.dtype([('x','<f4'),('y','<f4'),('h','<f4'),('ux','<f4'),('uy','<f4'),('uz','<f4'),('E','<f4'),('t','<f4'),('w','<f4'),('pdg','<i4'),('cls','<i4'),('idx','<i4')])
fs=sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')); d=np.concatenate([np.fromfile(f,O.DT) for f in fs]); P=len(fs)*1e5; OM=2*np.pi*(1-0.996194698091746)
c=lambda y,m:(np.nan_to_num(y)*X.dl)[m].sum()
eb=np.concatenate([np.geomspace(1e-3,1e9,61)]); EC=np.sqrt(eb[1:]*eb[:-1]); RT=np.array([c(X.F['published file'],(X.ec>=a)&(X.ec<b))/c(X.F['dump 4.5.1 optical (ours)'],(X.ec>=a)&(X.ec<b)) for a,b in zip(eb[:-1],eb[1:])]); RT[-3:]=RT[-3]
CLS=[('slow',8,0,1.),('epi',8,1.,1e5),('mid',8,1e5,1e7),('fast',8,1e7,1e8),('vfast',8,1e8,1e13),('gprompt',7,0,0),('glate',7,0,0)]
def make(part,n,seed,rin,rout,path):
    rng=np.random.default_rng(seed); out=[]; summ={}
    for i,(nm,ij,lo,hi) in enumerate(CLS):
        Ee=d['E'].astype(float)*1e9; tt=d['t'].astype(float)*1e9; sel=(d['ij']==ij)&((Ee>=lo)&(Ee<hi) if ij==8 else ((tt<1000) if nm=='gprompt' else (tt>=1000))); s=np.nonzero(sel)[0]; w=d['w'][s].astype(float); N=n[nm]; q=d[s[rng.choice(len(s),N,p=w/w.sum())]]
        px,py,pz=[v.astype(float) for v in(q['x']+10.8,q['y'],q['z']-9.86)]; r=np.sqrt(rin**2+rng.random(N)*(rout**2-rin**2)); a=2*np.pi*rng.random(N); D=np.stack([r*np.cos(a)-px,r*np.sin(a)-pz,1518.27-py],1); L=np.sqrt((D**2).sum(1)); ct=D[:,2]/L
        ok=ct>0.996194698091746
        for z in(758.2,858.2): f=(z-py)/D[:,2]; ok&=np.hypot(px+f*D[:,0],pz+f*D[:,1])<10
        f=(1505-py)/D[:,2]; E=q['E']*1e3; be=np.sqrt(1-1/(1+E.astype(float)/939.565)**2) if ij==8 else 1.; o=np.zeros(N,REC)
        o['x'],o['y'],o['h']=px+f*D[:,0],pz+f*D[:,1],1505; o['ux'],o['uy'],o['uz']=(D/L[:,None]).T; o['E']=E; o['t']=q['t']*1e9+f*L/be/29.9792458; o['pdg']=2112 if ij==8 else 22; o['cls']=i; o['idx']=np.arange(N)+i*10_000_000
        o['w']=w.sum()/P*7e12/N*np.pi*(rout**2-rin**2)*ct/(L**2*OM)
        if ij==8: o['w']*=np.interp(np.log(np.maximum(E*1e6,1e-3)),np.log(EC),RT)
        o=o[ok]; summ[nm]=dict(n=len(o),w=float(o['w'].sum())); out.append(o)
    o=np.concatenate(out); o=o[rng.permutation(len(o))]; np.save(path,o); return summ
if __name__=='__main__':
    n=dict(slow=600000,epi=600000,mid=600000,fast=400000,vfast=300000,gprompt=200000,glate=300000); J=dict(ap=make('ap',n,5,0,3.5,W+'source/S1_ap.npy'),face=make('face',{k:v//2 for k,v in n.items()},6,3.5,16.,W+'source/S1_face.npy'),file_over_dump=dict(E_eV=EC.tolist(),ratio=RT.tolist())); json.dump(J,open(W+'source/S1_summary.json','w'),indent=1); print(json.dumps({k:J[k] for k in('ap','face')},indent=1)); print(np.c_[EC,RT].round(3)[::4])
