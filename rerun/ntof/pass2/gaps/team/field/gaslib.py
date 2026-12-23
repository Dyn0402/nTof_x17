import glob,json,re,numpy as np
from scipy.interpolate import PchipInterpolator as PI
P='/home/dylan/PycharmProjects/nTof_x17/garfield_sim/results/contam_9010_parts/'
E=np.exp(np.linspace(np.log(40),np.log(450),120)); W=[];Q=[]
for f in sorted(glob.glob(P+'*.json')):
    m=re.search(r'H2O([\d.]+)\.json',f)
    if not(m or f.endswith('Ar90_iso10.json')): continue
    d=json.load(open(f)); e=np.array([p['E_Vcm'] for p in d['points']]); v=np.array([p['v_um_per_ns'] for p in d['points']]); W.append(float(m[1]) if m else 0.); Q.append(np.log(np.interp(np.log(E),np.log(e),v)))
o=np.argsort(W); W=np.array(W)[o]; Q=np.array(Q)[o]; _w=PI(W,Q,axis=0)
def v(e,w): return np.exp(np.interp(np.log(e),np.log(E),_w(float(np.clip(w,0,3)))))
def water(vv,e):
    g=np.linspace(0,1.6,641); return float(np.interp(-vv,[-v(e,x) for x in g],g))
