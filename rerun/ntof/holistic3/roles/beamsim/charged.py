"""charged.py -- charged particles from n_TOF's Phase-3 FLUKA dump (46 runs x 1e6 p, the only dump that records them) carried to the exit of the second collimator, with and without the EAR2 sweeping magnet (FLUKA: 0.2 T x 1.135 m at 10.40-11.54 m). -> charged.csv"""
import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import numpy as np,pandas as pd; from ear2_beam.optical_transport import DT
from flux_compare import C4; fs=glob.glob('in/phase3/*.bin'); d=np.concatenate([np.fromfile(f,DT) for f in fs]); P=len(fs)*1e6; SC=.252/2/.07246      # Phase-4 neutrons per proton in the cone over Phase-3 (applied to all species: assumed)
M={1:938.3,3:.511,4:.511,10:105.7,11:105.7,13:139.6,14:139.6,15:493.7,16:493.7,-3:1875.6,-4:2808.9,-5:2808.4,-6:3727.4}; N={1:'p',3:'e-',4:'e+',10:'mu+',11:'mu-',13:'pi+',14:'pi-',15:'K+',16:'K-',-3:'d',-4:'t',-5:'3He',-6:'4He'}; Q={3:-1,11:-1,14:-1,16:-1}; rng=np.random.default_rng(1); rows=[]
for ij,m in M.items():
    q=d[d['ij']==ij]; n=20000; s=q[rng.choice(len(q),n)]; T=s['E'].astype(float)*1e3; p=np.sqrt(T*T+2*T*m)/1e3; px=s['x']+10.8; pz=s['z']-9.86; r=dict(particle=N[ij],per_proton_ph3=q['w'].sum()/P)
    for nm,bl in(('no_magnet',0.),('magnet',.2*1.135)):
        k=.3*bl/p*Q.get(ij,1)*(2 if ij in(-5,-6) else 1); acc=np.zeros(n); NT=400     # aim: angles thrown so that the straight line after the magnet hits the exit disc
        for _ in range(NT):
            a=2*np.pi*rng.random(n); rr=1.09*np.sqrt(rng.random(n)); ex,ez=rr*np.cos(a),rr*np.sin(a); zm=1097.; y0=s['y'].astype(float); sx=(ex-px-k*(1813.2-zm))/(1813.2-y0); sz=(ez-pz)/(1813.2-y0); ok=np.ones(n,bool)      # px+sx*(z-y0)+k*(z-zm) for z>zm
            for _c,_d,D,R in C4: z=D*100; ok&=np.hypot(px+sx*(z-y0)+k*np.maximum(z-zm,0),pz+sz*(z-y0))<=R+1e-9
            for z in(1040.,1154.): ok&=np.hypot(px+sx*(z-y0)+k*max(z-zm,0),pz+sz*(z-y0))<16
            acc+=ok*(np.hypot(sx,sz)<np.tan(np.radians(5)))
        r[nm+'_per_7e12']=float((s['w']*acc/NT).mean()/q['w'].mean()*q['w'].sum()/P*SC*7e12*np.pi*1.09**2/1776**2/(2*np.pi*(1-.9961947)))
    r['decay_survival_19.5m']=float(np.mean(np.exp(-19.5/((p*1e3/m)*{10:658.6,11:658.6,13:7.8,14:7.8,15:3.7,16:3.7}.get(ij,1e99))))); rows.append(r)
R=pd.DataFrame(rows); R.to_csv('charged.csv',index=False); print(R.map(lambda v:v if isinstance(v,str) else f'{v:.3g}').to_string())
