"""geom.py -- carbon column seen by the fast beam (at/mb averaged over the beam) for a posed capsule: CFRP wrap profile (STEP, as DetectorConstruction.cc), attenuation on the way up, and its scan over pose, beam offset, beam width, wrap thickness -> geom.csv"""
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
S=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]); RA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5])
SG=np.array([-29.5,-28,-26,-24,-22,-20,20,22,24,26,28,30,32,34,36,38,40,44,50.7]); RG=np.array([0,6,8,9.165,9.798,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75])
z=np.load('beamfast.npz'); g=np.arange(-28,28.01,.5); X,Z=np.meshgrid(g,g,indexing='ij'); DY=.25
def prof(key,y,wid,off):     # density per mm2 at height y (mm about 19.475 m), centred on its own mean
    H=z[key]; c=np.arange(-44.5,45); mx=(H.sum(1)*c).sum(); mz=(H.sum(0)*c).sum(); s=wid*(1+.0345*y/100); return map_coordinates(H,[(X-off[0])/s+mx+44.5,(Z-off[1])/s+mz+44.5],order=1)/s**2
def column(ax=-.0815,az=.0973,off=(6.,0.),key='july2021_19.475',wid=1.,wrap=.9,att=True,full=False):
    """capsule at the origin, axis slopes ax, az (dx/dy, dz/dy), beam axis at off (mm).  returns C atoms per mb averaged over the beam, CFRP path mm, height profile"""
    ys=np.arange(-40,57,DY)+DY/2; T=np.ones_like(X); tot=0; h=[]; ry=0
    n=(1+ax*ax+az*az)**.5
    for y in ys:
        # distance to the tilted axis and coordinate along it
        s=(ax*X+y+az*Z)/n; r=np.sqrt(np.maximum(X**2+y*y+Z**2-s*s,0)); ra=np.interp(s,S,RA,left=-1,right=-1); rg=np.interp(s,SG,RG,left=-1,right=-1); rc=np.where(ra>=0,ra+wrap*(ra>0),-1); cf=(r<rc)&(r>=ra); al=(r<ra)&(r>=rg); he=r<rg
        d=prof(key,y-35,wid,off); w=(d*cf*(T if att else 1)).sum()*.25*DY; tot+=w; h.append(w)
        if att: T=T*np.exp(-DY/10*(cf*1.55*.6022*(.8968/12.011*.85+.0826/16*1.05+.0207*.45)+al*2.699/26.98*.6022*1.25+he*.0627/3.016*.6022*.6))   # removal = non-elastic + 0.5 elastic, barn at 20-25 MeV
    nC=tot/10*1.55*.8968/12.011*.6022*1e-3   # at per mb
    return (nC,tot,np.array(h),ys) if full else (nC,tot)
if __name__=='__main__':
    R=[]; add=lambda n,**k:R.append(dict(case=n,**dict(zip(('nC_per_mb','cfrp_mm'),column(**k)))))
    add('pose, central'); add('no attenuation',att=False); add('centred, upright',ax=0,az=0,off=(0,0)); add('centred, upright, no att (last round)',ax=0,az=0,off=(0,0),att=False)
    pf=pd.read_csv('/media/dylan/data/x17/sept26_prelim/capsule_b12/pose_fit.csv'); pf=pf[(pf.tilt==1)&(pf.chi2<27)]
    for r in pf.itertuples(): add(f'pose beam_dx {r.beam_dx} dz {r.beam_dz} y {r.y_c} chi2 {r.chi2:.0f}',ax=r.ax,az=r.az,off=(r.beam_dx,r.beam_dz))
    for w in(.93,1.07): add(f'beam width x{w}',wid=w)
    add('flight path 19.95 m',key='july2021_19.95'); add('survey2017 collimator',key='survey2017_19.475'); add('miss2mm',key='miss2mm_19.475')
    for w in(.8,1.0): add(f'wrap {w} mm',wrap=w)
    R=pd.DataFrame(R); R['rel']=R.nC_per_mb/R.nC_per_mb[0]; R.to_csv('geom.csv',index=False); print(R.to_string()); print('12B per pulse at fold 2.28e7 mb n:',2.283e7*R.nC_per_mb[0])
    d=1.; print('CFRP mass g',sum(np.pi*((np.interp(s,S,RA)+.9)**2-np.interp(s,S,RA)**2) for s in np.arange(-34.9,51,.1))*.1*1.55e-3)
