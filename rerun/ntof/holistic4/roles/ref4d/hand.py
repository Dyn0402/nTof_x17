"""3He(n,g) captures by hand: file flux once, analytic opacity, own beam-cylinder MC."""
import numpy as np,uproot,pandas as pd
R='/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/'
v,e=uproot.open(R+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); L=19.65; mn=939.565e6; c=299792458.
nb=v*np.log(e[1:]/e[:-1]); E=np.sqrt(e[1:]*e[:-1]); nb=nb*np.where(E<=.1,.96,.98); t=L/(c*np.sqrt(2*E/mn))*1e3
print('E at 8,12,26,76 ms [meV]',[round(1e3*.5*mn*(L/(x*1e-3)/c)**2,3) for x in (8,12,26,76)])
import glob; print(glob.glob(R+'*'))
f=uproot.open(glob.glob('/tmp/xs_g4/src/data/ear2_profile*')[0]) if glob.glob('/tmp/xs_g4/src/data/ear2_profile*') else None
n3=.0627/3.016*.60221
rng=np.random.default_rng(9)
if f:
    H,xe,ze=f['prof_006'].to_numpy(); H=np.clip(H,0,None); k=rng.choice(H.size,200000,p=(H/H.sum()).ravel()); i,j=np.unravel_index(k,H.shape); x=10*(xe[i]+rng.random(len(k))*(xe[1]-xe[0])); z=10*(ze[j]+rng.random(len(k))*(ze[1]-ze[0])); r=np.hypot(x-10.9+.0,z-7.0)
    # capsule axis 10.9, 7.0 from beam axis; gas radius 10.8 mm, straight part 50 mm, no tilt
    lean=0; fr=(r<10.8).mean(); print('beam share through a straight bore r=10.8 at offset (10.9,7):',fr,'; sign flipped',(np.hypot(x+10.9,z+7)<10.8).mean(),'centred',(np.hypot(x,z)<10.8).mean())
else: fr=.312
fr=.3124
tot=0
for (lo,hi),lv in zip(((1,8),(8,12),(12,26),(26,76)),(None,.2169,.5475,.8504)):
    m=(t>=lo)&(t<hi)
    # fractional bin edges: interpolate in log t
    T=L/(c*np.sqrt(2*e/mn))*1e3; w=np.clip((np.minimum(np.log(T[:-1]),np.log(hi))-np.maximum(np.log(T[1:]),np.log(lo)))/(np.log(T[:-1])-np.log(T[1:])),0,1); n=(nb*w); s=5333*np.sqrt(.0253/E); P=1-np.exp(-n3*5.*s); a=(n*P).sum()*fr; g=a*55e-6/5333; cap=g*1.67926571e18/7e12; print(lo,hi,'n/pulse %.3g (bin centres %.3g) absorbed %.3g ngamma %.3g captures %.1f live %s'%(n.sum(),nb[m].sum(),a,g,cap,None if lv is None else round(cap*lv,1))); tot+=0 if lv is None else cap*lv
print('live captures',tot)
