"""lscan.py -- factors against height L of the capsule above the target centre: share of a slow beam on the 20 mm bore and on the Al/CFRP (centred and at the adopted offset), 12B in the wrap (code of ref_yield/fold_own.py)"""
import numpy as np,pandas as pd,io,contextlib
src=open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic2/roles/ref_yield/fold_own.py').read().split("W=[]")[0].replace(".to_csv('fold_own.csv',index=False)",".shape")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
z=np.load('beam/profile_july2021.npz');e=z['edges_cm']*10;x=(e[1:]+e[:-1])/2;fx=np.linspace(-.4,.4,5)
X,Z=np.meshgrid(np.add.outer(x,fx).ravel(),np.add.outer(x,fx).ravel(),indexing='ij')
def share(band,L,off,r0,r1,cen=False):
    if L==19.65: return (share(band,19.6,off,r0,r1,cen)+share(band,19.7,off,r0,r1,cen))/2
    H=z[f'{band}_{L:g}'];H=np.kron(H/H.sum(),np.ones((5,5))/25);mx,mz=((H*X).sum(),(H*Z).sum()) if cen else (0,0)
    r=np.hypot(X-mx+off[0],Z-mz+off[1]);return H[(r>=r0)&(r<r1)].sum()
R=[]
OFF={'(10.9-1.7,7.0-1.5)':(-.02,.115,(9.2,5.5)),'(10,4.5)':(-.02,.111,(10,4.5)),'(12,6)':(-.01,.13,(12,6)),'(10.9,7.0)':(-.015,.125,(10.9,7.0)),'(6,0)':(-.082,.097,(6,0))}
for L in(19.5,19.6,19.65,19.7,19.75,19.95):
    d=dict(L=L,bore_centred=share('beam',L,(0,0),0,10,True))
    d['bore_fast_centred']=share('fast',L,(0,0),0,10,True)
    for n,(ax,az,o) in OFF.items(): d['bore'+n]=share('beam',L,o,0,10); d['ring'+n]=share('beam',L,o,10,11.5); d['B12'+n]=column(ax,az,o,L0=L if L!=19.5 else 19.475)*AT*FOLD*ATT
    R.append(d)
R=pd.DataFrame(R).set_index('L');R.to_csv('lscan.csv');print(R.round(3).T.to_string());print((R/R.loc[19.5]).round(3).T.to_string())
