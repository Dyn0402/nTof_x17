"""face.py -- neutrons and photons that hit the steel face of the second collimator (3.5-16 cm, S1_face): what comes up at the floor, per 7e12 p, with the number of records. -> face.csv"""
import sys,glob,json; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/hall_g4']
import numpy as np,pandas as pd; from records import REC
s=np.load('source/S1_face.npy',mmap_mode='r'); n=0; q=[]
for f in sorted(glob.glob('/tmp/beamsim_g4/runs/face_*.json')): n+=json.load(open(f))['events']; q.append(np.fromfile(f[:-5]+'.rec',REC))
q=np.concatenate(q); w=q['w']*len(s)/n; N=['slow <1 eV','1 eV-100 keV','0.1-10 MeV','10-100 MeV','>100 MeV','prompt photons','photons >1 us']; rows=[]
for c,nm in enumerate(N):
    m=s['cls'][:n]==c; one=float(s['w'][:n][m].mean()*len(s)/n); k=q['src']==c; rows.append(dict(source=nm,events=int(m.sum()),records=int(k.sum()),up_per_pulse=float(w[k].sum()),err=float(np.sqrt((w[k]**2).sum())),weight_of_one=one,limit95_if_none=3*one))
R=pd.DataFrame(rows); R.to_csv('face.csv',index=False); print(n,'events'); print(R.map(lambda v:v if isinstance(v,str) else f'{v:.3g}').to_string()); print(pd.DataFrame({a:q[a] for a in('pdg','E','t','x','y','uz','src')}).to_string())
