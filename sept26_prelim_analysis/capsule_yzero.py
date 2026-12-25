"""capsule_yzero.py -- is the zero of the chambers' y the middle of the plastic bars (+-150 mm, centred on the chamber)?  Tracks extrapolated to the plastic must stop at both ends of the bars.
The same estimator on the Geant4 12B tracks with the capsule as drawn and 33 mm lower; and the late source height per run group and ToF.  -> yzero.csv, stability.csv"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd; from scipy.optimize import curve_fit; from scipy.special import erf
from concurrent.futures import ProcessPoolExecutor as PP
from sept26_prelim_analysis import capsule_b12 as B,capsule_profile as Q,capsule_pose as P,capsule_tof as CT
def density(v,s): return np.histogram(s*v,np.arange(60,220,2.))[0].astype(float)
def edge(hd,ht):
    """Shift of the data's bar end against the model's: data = (linear) x model density moved by o, 100-190 mm from the middle."""
    x=np.arange(61,219,2.); m=(x>100)&(x<190); best=[]
    for o in np.arange(-50,50.1,1.):
        t=np.interp(x-o,x,ht)[m]; A=np.c_[t,t*(x[m]-150)/50,np.ones(m.sum())]; w=1/np.sqrt(hd[m]+(.03*hd[m])**2+1); c=np.linalg.lstsq(A*w[:,None],hd[m]*w,rcond=None)[0]; best.append((((hd[m]-A@c)*w)**2).sum())
    b=np.array(best); k=b.argmin(); return np.arange(-50,50.1,1.)[k],b[k]/(m.sum()-4)
def one(a):
    d=pd.read_parquet(B.OUT/f'late_{a}.parquet'); d=d[(d.ms>=25)&d.wall]; pl=218.2 if a!='D' else 220.2; ext=lambda p,h:p+(p-h)/P.D_PLANE*(pl-35.1); rng=np.random.default_rng(1); L=B.lib(a); rows=[]
    vd=ext(d.p0_y,d.hgt).to_numpy()
    for lab,dy in (('capsule as drawn',0.),('capsule 33 mm lower',-33.)):
        t=Q.tracks(a,L,rng); t['v']+=dy; c=Q.cols(a,t); vt=ext(c.p0_y,c.hgt).to_numpy(); (u,cu),(l,cl)=edge(density(vd,1),density(vt,1)),edge(density(vd,-1),density(vt,-1)); rows.append(dict(arm=a,model=lab,top_shift=u,bottom_shift=-l,zero=(u-l)/2,chi2_top=cu,chi2_bottom=cl))
    d=pd.read_parquet(B.OUT/f'late_{a}.parquet'); d=d[d.wall]; o=[]
    for r,g in d[d.ms>=40].groupby('run'):
        if len(g)>4000: e=P.estimators(g,per_height=False); o.append(dict(arm=a,run=r,n=len(g),x=e['x_cross'],x_err=e['x_err'],y=e['y_cross'],y_err=e['y_err']))
    return rows,o
if __name__=='__main__':
    with PP(3) as p: Z=list(p.map(one,'ACD'))
    R=pd.DataFrame(sum([z[0] for z in Z],[])); S=pd.DataFrame(sum([z[1] for z in Z],[])); R.to_csv(B.OUT/'yzero.csv',index=False); S.to_csv(B.OUT/'stability.csv',index=False); print(R.round(2).to_string()); print(S.groupby('arm').agg(runs=('run','size'),x=('x','median'),x_sd=('x','std'),y=('y','median'),y_sd=('y','std'),ymin=('y','min'),ymax=('y','max')).round(2).to_string())
