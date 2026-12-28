"""predict.py -- PREDICTION, written before the final ratio: 12B atoms per nominal pulse in the B4C disc, the plate (outline of holder.json), film and clear ring, against the disc centre; fast 12C(n,p) and slow 11B(n,g) -> f/pred_map.csv, f/pred.json
measured: geometry (holder), sigma 11B; calculated: beam density (n_TOF profile at 19.6 m), FOLD (EAR1 activation x flux file); 0.98 of flux.py applied to the fast part here; slow part from b11ng (flux.per_pulse holds its own factor)"""
import io,contextlib,json,numpy as np,pandas as pd,uproot,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/fastdata')
with contextlib.redirect_stdout(io.StringIO()): import beamden as B
from matplotlib.path import Path
from ear2_beam import flux
J=json.load(open('/media/ucla/work/ntof_pass2/holistic3/holder/holder.json')); OL=np.array(J['plate']['outline_xz']); C0=np.array([-24.1,1.3]); NA=.60221
L=19.65-.045; DF=B.dens(L,(0,0),1.,0.); X,Z=B.GX,B.GZ; dA=.16
f=uproot.open(B.D+'ear2_profile_july2021_L19.75.root'); b=f['bands'].arrays(library='np'); n,e=flux.per_pulse(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30)); H=0
for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
    w=n[(c>max(lo,2e-3))&(c<min(hi,1.))].sum()
    if w>0: h,x,_=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
x=10*(x[1:]+x[:-1])/2
from scipy.ndimage import map_coordinates
DS=map_coordinates(H/H.sum(),[(X-x[0])/(x[1]-x[0]),(Z-x[0])/(x[1]-x[0])],order=1)/(x[1]-x[0])**2; DS/=DS.sum()*dA
F98=.98*B.FOLD*1e-3   # b n -> atoms per (atom/b)
def nC(g): return g/12.011*NA    # g/cm2 carbon -> atoms/b (6.022e23*1e-24)
def geo(cx,cz,D=60.5,web=0.,ax=(0,0)):
    """beam fractions with the disc centre at (cx,cz) from the pipe axis"""
    r=np.hypot(X-cx,Z-cz); p=Path(OL-C0+[cx,cz]).contains_points(np.c_[X.ravel(),Z.ravel()]).reshape(X.shape); plate=p&(r>32.5); disc=r<D/2; ring=(r>D/2)&(r<32.5)
    return {k:(DF*m).sum()*dA for k,m in dict(disc=disc,plate=plate,ring=ring).items()}|dict(slow=(DS*disc).sum()*dA)
def atoms(g,t=2.45,cp=.135,cr=.10): return dict(disc=F98*nC(.1370*t/2.5)*g['disc'],plate=F98*nC(cp+.006)*g['plate'],ring=F98*nC(cr)*g['ring'],b11=S11*g['slow'])
S11=75.5; EQ=1.06   # atoms, whole slow beam (b11ng.py, 9.09 mb); EQ: equivalent amplitude as exp(-t/29.14) at t=0 for 6-20 ms (slowtime.py: 79.7/75.5)
if __name__=='__main__':
    print('fast atoms, whole beam on 2.45 mm:',round(F98*nC(.137*.98),1),' centroids fast',((DF*X).sum()*dA).round(1),((DF*Z).sum()*dA).round(1),'slow',((DS*X).sum()*dA).round(1),((DS*Z).sum()*dA).round(1))
    R=[]
    for d in np.arange(10,42.1,2):
        for a in (150,180,210,90,270): g=geo(d*np.cos(np.radians(a)),d*np.sin(np.radians(a))); q=atoms(g); R.append(dict(d=d,ang=a,**{'f_'+k:v for k,v in g.items()},**q,fast=q['disc']+q['plate']+q['ring']))
    R=pd.DataFrame(R); R.to_csv('f/pred_map.csv',index=False); print(R[R.ang==180].round(3).to_string())
    for nm,d in(('photo 21',21.),('478 keV 31.4',31.4)):
        q=R[R.ang==180]; v={k:float(np.interp(d,q.d,q[k])) for k in('disc','plate','ring','b11','fast','f_slow')}; s=v['b11']*EQ; print(nm,{k:round(x,2) for k,x in v.items()},'EXPECT amplitude: ratio 1 ->',round(v['fast']+s),' ratio 1.97 ->',round(1.97*v['fast']+s))
