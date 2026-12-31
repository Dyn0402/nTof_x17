"""births: weights to the corrected beam; tables of triggers, neighbour walls and pairs by second arm for: uniform azimuth, old births, corrected births"""
import os,sys; HOME=os.getcwd(); os.environ['EAR2_OLD_BEAM']='0'; C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; sys.path[:0]=[C4]; import numpy as np,pandas as pd; os.chdir(C4); 
from height import BF; os.chdir(HOME)
AX0=(-14.78,-9.51); PO=(10.9,7.0); PN=(7.9,6.1)
def dn(x,z,old): BF.beam.cache_clear(); BF.OLD_BEAM=old; o=BF.dens(x,z); BF.OLD_BEAM=False; BF.beam.cache_clear(); return o
v=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/new/v_B2.csv'); 
def wt(x,z): o=dn(x-AX0[0]-PO[0],z-AX0[1]-PO[1],True); n=dn(x-AX0[0]-PN[0],z-AX0[1]-PN[1],False); return np.clip(n/np.maximum(o,o.max()*1e-3),0,None)
if __name__=='__main__':
    w=wt(v.x_mm.to_numpy(),v.z_mm.to_numpy()); w/=w.mean(); print('weights',np.percentile(w,[1,16,50,84,99]).round(2),'neff',w.sum()**2/(w**2).sum()/len(w))
    a=np.degrees(np.arctan2(v.z_mm+9.51,v.x_mm+14.78)); 
    for nm,q in (('old',None),('new',w)): h=np.histogram(a,np.arange(-180,181,45),weights=q)[0]; print(nm,'azimuth from B side via C(-90) D(0) A(90) to B',(h/h.sum()).round(3),'mean x z',np.average(v.x_mm+14.78,weights=q).round(2),np.average(v.z_mm+9.51,weights=q).round(2))
