"""flux_compare.py -- EAR2 flux versions and detectors one by one: neutrons per 7e12 p per band, ratio to the published file, and the 12B fold.
 dump_optical = n_TOF phase-4 FLUKA dump (599 runs x 100,000 p) through ear2_Phase4_Capture apertures, isotropic in the 5 deg dump cone.  -> flux_bands.csv, dump_flux.npz"""
import sys,glob,os; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic2/yield']
import numpy as np,uproot,pandas as pd
W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; FX=W+'in/flux/'
from ear2_beam import optical_transport as O
C4=[(0,0,7.582,10.),(0,0,8.582,10.),(0,0,15.132,3.5),(0,0,17.032,1.84),(0,0,17.632,1.34),(0,0,17.832,1.26),(0,0,17.932,1.17),(0,0,18.032,1.09),(0,0,18.132,1.09)]
e=np.geomspace(1e-3,1e9,1201); dl=np.log(e[1:]/e[:-1]); ec=np.sqrt(e[1:]*e[:-1])
H=lambda f,k:uproot.open(FX+f)[k].to_numpy()[0]
def dump():
    if not os.path.exists(W+'dump_flux.npz'):
        fs=sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')); d=np.concatenate([np.fromfile(f,O.DT) for f in fs]); d=d[d['ij']==8]; P=len(fs)*1e5
        px=d['x']+10.8; pz=d['z']-9.86; py=d['y']/100.; rng=np.random.default_rng(3); A=np.zeros(len(d)); n=60; R0=1.09; L0=18.132; OM=2*np.pi*(1-O.FLUKA5) if hasattr(O,'FLUKA5') else 2*np.pi*(1-0.996194698091746)
        for k in range(0,len(d),100000):      # aim at the last aperture (defining one), weight = its solid angle
            s=slice(k,k+100000); m=len(px[s]); r=R0*np.sqrt(rng.random((m,n))); a=2*np.pi*rng.random((m,n)); qx,qz=r*np.cos(a),r*np.sin(a); ok=np.ones((m,n),bool)
            for cx,cz,D,R in C4[:-1]:
                f=((D-py[s])/(L0-py[s]))[:,None]; ok&=(px[s][:,None]*(1-f)+f*qx-cx)**2+(pz[s][:,None]*(1-f)+f*qz-cz)**2<=R*R
            A[s]=ok.mean(1)
        w=d['w']*A*np.pi*(R0/100)**2/(L0-py)**2/OM*7e12/P; E=d['E']*1e9
        h=np.histogram(E,e,weights=w)[0]; h2=np.histogram(E,e,weights=w*w)[0]
        # angular check: is the emission flat in the cone?
        for lo,hi in((1e-3,1),(1,1e5),(1e5,1e7),(1e7,1e8),(1e8,1e10)):
            m=(E>=lo)&(E<hi); c=d['vy'][m]; q=np.histogram(np.degrees(np.arccos(np.minimum(c,1)))**2,np.linspace(0,25,6),weights=d['w'][m])[0]; ax=np.average(d['vx'][m],weights=d['w'][m]); az=np.average(d['vz'][m],weights=d['w'][m]); print(f'{lo:.0e}-{hi:.0e} eV: dN per equal solid angle 0..5 deg',(q/q.mean()).round(3),'mean slope x z',round(float(ax),4),round(float(az),4),'n',m.sum())
        np.savez(W+'dump_flux.npz',h=h,h2=h2)
    z=np.load(W+'dump_flux.npz'); return z['h']/dl,np.sqrt(z['h2'])/dl
C=pd.read_csv(W+'canv.csv'); c=lambda i:C[C.id==i].v.to_numpy()
def mg(k):
    v,b=uproot.open(FX+'MGAS_flux_EAR2.root')[k].to_numpy(); q=np.concatenate([[0],np.cumsum(v*np.log(b[1:]/b[:-1]))]); return np.diff(np.interp(np.log(e),np.log(b),q))/dl
s5=H('Simulations_Phase4_EAR2_500BDP.root','h_Flux').reshape(1200,5).mean(1); do,de=dump()
F={'published file':H('Final_evaluated_flux_Phase4_EAR2.root','h_flux_ear2'),'preliminary May 2023':H('Preliminary_evaluated_flux_Phase4_EAR2.root','h_flux_ear2'),'PPAC 235U Apr 2023 abs':c(3),'PPAC 235U Apr 2023 norm':c(7),'uMGAS 235U Apr 2023 abs':c(0),'uMGAS 235U LI May 2022':mg('MGAS_Flux_EAR2_Low_Intensity_U5'),'SiMon2 abs':c(27),'n_TOF FLUKA+transport 2023':s5,'dump 4.5.1 optical (ours)':do}
if __name__=='__main__':
    from fold import shapes; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); S=shapes(); os.chdir(W); ref=F['published file']
    B=[(1e-3,.1),(.1,1),(1,1e3),(1e3,1e5),(1e5,1e6),(1e6,2.7e6),(2.7e6,5e6),(5e6,1.36e7),(1.36e7,2e7),(2e7,3e7),(3e7,5e7),(5e7,1e8),(1e8,2e8),(2e8,1e9)]; rows=[]
    for n,y in F.items():
        y=np.nan_to_num(y); r=dict(version=n)
        for lo,hi in B:
            m=(ec>=lo)&(ec<hi); r[f'{lo:.3g}-{hi:.3g}']=(y*dl)[m].sum()
        for k in('TALYS-1.6','ENDF/B-VIII.0','G4-INCL','Binary<30<Bertini'):
            sg=np.interp(ec/1e6,*S[k],left=0,right=S[k][1][-1]); r['fold '+k]=(y*sg*dl).sum()
        rows.append(r)
    R=pd.DataFrame(rows).set_index('version'); R.to_csv(W+'flux_bands.csv'); pd.set_option('display.width',250); print(R.T.map(lambda v:f'{v:.3g}').to_string()); print((R/R.iloc[0]).T.round(2).to_string())
    m=(ec>1.36e7)&(ec<1e8); print('dump stat err 13.6-100 MeV',np.sqrt(((de*dl)[m]**2).sum())/(do*dl)[m].sum())
