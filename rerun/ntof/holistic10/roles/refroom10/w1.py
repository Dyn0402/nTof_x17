"""w1: is .96 inside the stored weights? weight*N per decade against bare and corrected flux, own integration"""
import sys,numpy as np,pandas as pd,uproot,glob
H='/media/ucla/work/ntof_pass2/'
v,e=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy()
n=v*np.log(e[1:]/e[:-1]); c=np.sqrt(e[1:]*e[:-1]); k=np.where(c<=.1,.96,.98); 
def I(a,b,q): C=np.r_[0,np.cumsum(q)]; return np.diff(np.interp(np.log([a,b]),np.log(e),C))[0]
def subs(p,pre):
    J={}
    for l in open(p):
        f=l.split()
        if len(f) in(7,8) and f[1].isdigit() and f[0].startswith(pre): J[f[0]]=(int(f[1]),float(f[3]),float(f[4]),f[-1])
    return J
for lab,sub,pre,npz in(('ROOM1227 nph soft',H+'holistic3/room/condor/nplate.sub','nph_',H+'holistic8/soft/mc_3He.npz'),('ROOM1227 nph hard4',H+'holistic3/room/condor/nplate.sub','nph_',H+'holistic4/hard/mc_3He.npz'),('ROOM1231 h',H+'holistic10/room10/condor/prod.sub','h_',H+'holistic10/room10/cache/new_3He_141.npz'),('ROOM1231 n',H+'holistic10/room10/condor/prod.sub','n_',H+'holistic10/room10/cache/new_none_171.npz')):
    J=subs(sub,pre); N={}
    for t,(m,a,b,o) in J.items(): N[(a,b)]=N.get((a,b),0)+m
    z=np.load(npz); wu=np.unique(z['w']); print(lab,'keys',list(z.keys())[:16],'jobs',len(J))
    for (a,b),m in sorted(N.items()):
        w=I(a,b,n)/m; wc=I(a,b,n*k)/m; g=wu[np.argmin(abs(np.log(wu/wc)))]; print(f'   {a:g}-{b:g} eV N {m}  stored*N {g*m:.4e}  bare {w*m:.4e}  corrected {wc*m:.4e}  stored/bare {g/w:.4f}')
for f in('dec_nph',):
    d=pd.read_parquet(H+f'holistic5/chain/{f}.parquet'); print(f,d.columns.tolist()); print(d.groupby('lo').w.unique() if 'lo' in d else np.unique(d.w))
