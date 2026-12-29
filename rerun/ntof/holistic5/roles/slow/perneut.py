"""perneut.py -- data alone: 478 keV counts, soft, step and hard pulses divided by the neutrons of the flux file that arrive in the same time bin (L = 19.66 m), relative to 3.6-7 ms; the same for Geant4 (its own clock, 19.50 m). -> perneut.csv"""
import numpy as np,pandas as pd,sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
nf,ef=flux.per_pulse(); C=np.r_[0,np.cumsum(nf)]; N=lambda t0,t1,L: np.diff(np.interp(np.log([(72.2985*L/(t*1e3))**2 for t in(t1,t0)]),np.log(ef),C))[0]
O=pd.read_csv('mon.csv'); good=['A1','A2','B2','C1','D1']; R=[]
for (a,b),g in O[O.bar.isin(good)].groupby(['t0','t1']):
    for rr in(1.,1.5,2.): d=(g.data-rr*g.side).sum(); s=np.sqrt((g.edata**2+rr**2*g.eside**2).sum()); R.append(dict(t0=a,t1=b,cls=f'478 W/S {rr}',n=N(a,b,19.66),d=d,e=s))
R=pd.DataFrame(R)
for k,g in R.groupby('cls'): x=(g.d/g.n*1e6).to_numpy(); m=(g.t0>3.5)&(g.t0<6); print(k,'per 1e6 neutrons',x.round(0),'rel',(x/x[m].mean()).round(3),'stat',(g.e/g.d).round(3).to_list())
Z=np.load('/media/ucla/work/ntof_pass2/holistic4/moder/cube.npz'); T=Z['T']; nd=np.array([N(a,b,19.66) for a,b in zip(T[:-1],T[1:])]); ng=np.array([N(a,b,19.50) for a,b in zip(T[:-1],T[1:])]); print('T',T,'\nneutrons per bin data clock',nd.round(0),'clock 19.50/19.66',(ng/nd).round(3))
for p in('none','B4C','3He'):
    E='E_3He' if p=='3He' else 'E_none'
    for n,(u,v) in dict(soft=(0,3),step=(3,6),hard=(8,24)).items():
        s=lambda k,i=0:Z[k][i][:,:,u:v].sum((0,2)); d=(Z[f'D_{p}_0'][:,:,u:v].sum((0,2))-s(E))/nd; g=(s(f'H_{p}')+s(f'N_{p}'))/ng; k=slice(3,5); print(p.ljust(5),n.ljust(5),'data-edge/neutron',(d/d[k].mean()).round(2),'G4',(g/g[k].mean()).round(2),'ratio',(d/g).round(2))
