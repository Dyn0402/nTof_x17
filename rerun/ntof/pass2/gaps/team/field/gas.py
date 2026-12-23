"""Water of A, C, D from v_ang and E=700 V/gap on Magboltz 90/10; series A->B->C->D means w_D >= w_C."""
import glob,json,re,numpy as np
from scipy.interpolate import RegularGridInterpolator as RG
P='/home/dylan/PycharmProjects/nTof_x17/garfield_sim/results/contam_9010_parts/'; W=[];Q=[]
for f in glob.glob(P+'*.json'):
    m=re.search(r'H2O([\d.]+)\.json',f); 
    if not(m or f.endswith('Ar90_iso10.json')): continue
    d=json.load(open(f)); d=next(iter(d.values())) if len(d)==1 and isinstance(next(iter(d.values())),dict) else d
    if not W: print({k:str(v)[:120] for k,v in d.items()})
    e=np.array([p['E_Vcm'] for p in d['points']],float); v=np.array([p['v_um_per_ns'] for p in d['points']],float); W.append(float(m[1]) if m else 0.); Q.append(np.interp(np.arange(150,400,5.),e,v))
o=np.argsort(W); W=np.array(W)[o]; Q=np.array(Q)[o]; E=np.arange(150,400,5.); ws=np.linspace(0,1.5,1501); G=RG((W,E),Q); print('water',W)
inv=lambda v,g:(lambda y:ws[np.argmin(abs(y-v))])(G(np.c_[ws,np.full(1501,7000/g)]))
for nm,v,gs in (('A',38.34,(28.,28.7,29.4)),('C',29.8,(28.6,29.4)),('D',29.62,(26.1,27.5,28.,29.6)),('D x<0',29.5,(27.1,29.6)),('D x>0',31.4,(24.6,29.6))):
    print(nm,v,' '.join(f'g {g}: E {7000/g:.0f} w {inv(v,g):.3f}% (±.3um/ns {inv(v+.3,g)-inv(v-.3,g):+.3f}) b {(np.log(G([[inv(v,g),7350/g]])[0]/G([[inv(v,g),6650/g]])[0]))/np.log(7350/6650):.2f};' for g in gs))
