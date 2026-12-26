"""gas.py -- Magboltz Ar/iC4H10 90/10 + water, CERN pressure: v(E, water %) and its inverse.  B: gap 31.12 mm (bench), 700 V.
Pointing slopes under-read the velocity (scattering, extended source); the factor R is measured on A and C, whose angle-scale velocities are 38.3 and 29.8 um/ns (gaps/team/BOARD.md)."""
import json,numpy as np
M=json.load(open('/home/dylan/PycharmProjects/nTof_x17/garfield_sim/results/drift_9010_contam_cern.json'))['mixtures']
K=[('Ar90_iso10',0.),('Ar_iso10_H2O0.3',.3),('Ar_iso10_H2O0.5',.5),('Ar_iso10_H2O1.0',1.)]
from scipy.interpolate import PchipInterpolator as PI
EG=np.arange(0,501,2.); T=np.array([PI([0]+[r['E_Vcm'] for r in M[k]],[0]+[r['v_um_per_ns'] for r in M[k]])(EG) for k,_ in K]); W=np.array([w for _,w in K])
DT=np.array([PI([r['E_Vcm'] for r in M[k]],[r['dT_sqrtcm'] for r in M[k]],extrapolate=True)(np.maximum(EG,40)) for k,_ in K])
GAP=3.112; R=0.958  # slope of calibrated tan against position of late A and C tracks (scale.py)
def curve(w): i=np.clip(np.searchsorted(W,w)-1,0,2); f=(w-W[i])/(W[i+1]-W[i]); return np.exp((1-f)*np.log(T[i][1:])+f*np.log(T[i+1][1:]))
def water(v,E): 
    ws=np.linspace(0,1,201); y=np.array([np.interp(E,EG[1:],curve(w)) for w in ws]); return ws[np.argmin(abs(y-v))]
def vofV(V,w,gap=GAP): return np.interp(np.asarray(V)/gap,EG[1:],curve(w))
def Vofv(v,w,gap=GAP):
    c=curve(w); E=EG[1:]; m=(E<=300); return np.interp(v,np.maximum.accumulate(c[m]),E[m])*gap
if __name__=='__main__':
    print('R',R); 
    for a,v,g in (('A',36.3,2.77),('C',29.65,2.91)): print(a,'water',water(v,700/g))
    v0=33.2/R; w=water(v0,700/GAP); print('B v0',v0,'water',w); print('v at 700,600..100',[(V,round(float(vofV(V,w)),1)) for V in range(50,701,50)])
    print('run_58 style, B water range',water(32.3/R,225),water(33.7/R,225))
