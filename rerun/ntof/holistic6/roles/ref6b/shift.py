"""shift.py -- beam centres in n_TOF's (x, z) and in the chamber frame. FLUKA -> chamber: local = R(141.84 deg)(global) [checked: the beam axis (-10.8, 9.86) maps on itself], x_ch = north = -south, z_ch = east.
Also the EAR2.bin source points themselves (fast / slow), as a check that a pinhole image gives the sign. -> shift.csv"""
import numpy as np,pandas as pd,uproot
th=np.radians(141.84); c,s=np.cos(th),np.sin(th)
loc=lambda x,z:(c*(x+25.3840094)-s*(z-10.93994),s*(x+25.3840094)+c*(z-10.93994)); print('beam axis in the hall frame',loc(-10.8,9.86))
# direction only: east = c x - s z ; south = s x + c z ; chamber x = -south, z = east
def turn(x,z,extra=0.):
    t=np.radians(141.84+extra); c,s=np.cos(t),np.sin(t); return -(s*np.asarray(x)+c*np.asarray(z)),c*np.asarray(x)-s*np.asarray(z)
R0='/home/dylan/.claude/jobs/22d6414e/tmp/captrk/src/data/'
f=uproot.open(R0+'ear2_profile_july2021_L19.3.root'); b=f['bands'].arrays(library='np'); v,e=uproot.open(R0+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); ec=np.sqrt(e[1:]*e[:-1]); du=np.log(e[1:]/e[:-1])
def prof(lo0,hi0,pw=0.):
    H=0
    for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
        m=(ec>max(lo,lo0))&(ec<min(hi,hi0)); w=(v*du*ec**pw)[m].sum()
        if w>0: h,x,z=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
    xc=5*(x[1:]+x[:-1]); return H/H.sum(),xc
if __name__=='__main__':
    O=[]
    for n,a in (('fast 14-100 MeV',(1.4e7,1e8,0)),('slow 16-160 meV (3.5-11 ms), 1/v',(.0165,.16,-.5)),('slow 10-20 meV',(.0077,.02,-.5)),('0.1-10 eV',(.1,10,0))):
        H,x=prof(*a); cx,cz=(H.sum(1)*x).sum(),(H.sum(0)*x).sum(); O.append((n,cx,cz,*turn(cx,cz),*turn(cx,cz,180)))
    O=pd.DataFrame(O,columns='band ntof_x ntof_z ch_x ch_z ch180_x ch180_z'.split()); O.to_csv('shift.csv',index=False); print(O.round(2).to_string()); d=O.iloc[0,1:]-O.iloc[1,1:]; print('fast - slow',d.astype(float).round(2).to_dict())
    DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('vx','<f4'),('vy','<f4'),('vz','<f4'),('E','<f4'),('t','<f4'),('w','<f4'),('ij','i1'),('pad','V3')]); d=np.fromfile('/media/ucla/work/ntof_pass2/holistic3/flight/ps/EAR2.bin',DT); d=d[d['ij']==8]
    for n,m in (('fast',(d['E']>.014)&(d['E']<.1)),('slow',(d['E']>1.6e-11)&(d['E']<1.6e-10))): print(n,m.sum(),'source x %.2f z %.2f cm from the EAR2 axis, median height %.1f'%(np.average(d['x'][m]+10.8,weights=d['w'][m]),np.average(d['z'][m]-9.86,weights=d['w'][m]),np.median(d['y'][m])))
