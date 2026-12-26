"""beamfast.py -- fast-beam profile at the capsule from n_TOF's FLUKA phase space through the small collimator, neutrons weighted with flux x sigma(12C(n,p)12B, TALYS-1.6) -> beamfast.npz (per L), and BIF at 19.95 m against PPACMon"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np, glob; from ear2_beam import optical_transport as O; from fold import shapes,E as EF,F
d=[]
for f in sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')):
    x=np.fromfile(f,O.DT); d.append(x[(x['ij']==8)&(x['E']>.0136)&(x['E']<.3)])
d=np.concatenate(d); En=d['E']*1e3; h,b=np.histogram(En,np.geomspace(13.6,300,16),weights=d['w']); phi=np.interp(np.sqrt(b[1:]*b[:-1]),EF,F); r=phi/h; T=shapes()['TALYS-1.6']
w=d['w']*r[np.clip(np.searchsorted(b,En)-1,0,14)]; d['w']=w*np.interp(En,*T); rng=np.random.default_rng(1); src=d[rng.choice(len(d),min(len(d),60000),replace=False,p=None)]; print(len(d),'sources'); out={}
for var in('july2021','survey2017','miss2mm'):
    for L in((19.43,19.475,19.52,19.88,19.95) if var=='july2021' else (19.475,)):
        R=O.transport(src,O.COLLIMATION[var],L,200,rng); s=O.summarise(R); H=np.histogram2d(R[:,0]*10,R[:,1]*10,[np.arange(-45,46)]*2,weights=R[:,4])[0]; out[f'{var}_{L:g}']=H/H.sum(); q=np.hypot(R[:,0],R[:,1]); m=(-.13,0)
        print(var,L,{k:round(float(v),2) for k,v in s.items() if k in('cx_mm','cz_mm','sx_mm','sz_mm','r50_mm','r90_mm','slope_x_per_cm_mrad')},'BIF about pipe axis 1.5,2,3,4 cm',[round(float(R[q<=D/2,4].sum()/R[:,4].sum()),3) for D in(1.5,2,3,4)])
np.savez('beamfast.npz',**out)
