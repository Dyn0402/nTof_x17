"""c2.py -- c1/d2 again with the thinner fibre (1.2 mm) for decays in the capsule; prediction of the short part with this efficiency; its fit"""
from c1 import *
import c1,d2,json
S=np.r_[DW[:,0],DB[:,0],DY[:,0]]; eS=np.r_[DW[:,1],DB[:,1],DY[:,1]]
new=tm('al_w12',d='sim/'); old=tm('al_cap'); print('28Al in the capsule, walls .5-1.2 / bars 1-3 per 1000: 2 mm %.1f / %.1f, 1.2 mm %.1f / %.1f'%tuple(1e3*q for h in(old,new) for q in(h[0][3:7].sum(),h[0][14:18].sum())))
for m in(c1,):
    for kw,kb,key in((1.05,1,'w'),(1,1.05,'b')): D[key][:,0]=(tm('al_w12',kw,kb,'sim/')[0]-new[0])*n0[0]/.05
    A0[:,0]=new[0]*n0[0]; V0[:,0]=new[1]*n0[0]
print('Geant4 total walls .5-1.2 %.0f, bars 1-3 %.0f -> data/G4 %.2f %.2f, ratio %.2f'%(A0[iw][3:7].sum(),A0[ib][2:6].sum(),638/A0[iw][3:7].sum(),372/A0[ib][2:6].sum(),638/A0[iw][3:7].sum()/(372/A0[ib][2:6].sum())))
allp=[list(range(len(K)))]; two=grp(faces)
for l,kw in(('no nuisances',dict(nw=0,nb=0)),('scales',{}),('scales + 15 % eff',dict(ne=.15))): solve(allp,lab='one, '+l,**kw); solve(two,lab='two, '+l,**kw)
solve(grp(faces+[0]),ne=.15,lab='faces + capsule, 15 %')
d2.lim('3He',lab='limit default'); d2.lim('3He',ne=.3,nc=.2,nw=.06,nb=.05,lab='limit worst'); d2.lim('3He',ne=.3,nc=.2,nw=.06,nb=.05,d=3.84,lab='limit worst, 97.5')
Tm={'m':tm('bp_w12',d='sim/')[0],'coil':tm('bp_coil')[0],'F':tm('f_w12',d='sim/')[0],'N':tm('n_w12',d='sim/')[0],'C10':tm('c10_cap')[0]}; W3=lambda h:h[1:10].sum()
MX={'INCL':dict(m=1392+20,coil=61,F=328+41,N=225+20,C10=20),'Binary, share .47':dict(m=2307*.47+191,coil=218*.47+27,F=27,N=55,C10=109),'Binary, share .32':dict(m=2307*.32+191,coil=218*.32+27,F=27,N=55,C10=109),
 'data-based low (TENDL m, F, N)':dict(m=450,coil=30,F=204,N=42),'data-based mid (g 1880, share .32)':dict(m=885,coil=60,F=212,N=42,C10=60),'data-based high (g 2040, share .47)':dict(m=1811,coil=120,F=330,N=120,C10=109)}; out={}
for k,m in MX.items():
    f=sum(Tm[q]*n for q,n in m.items()); a=(S*f/eS**2).sum()/(f*f/eS**2).sum(); ch=((S-a*f)/eS)**2; out[k]={q:float(round(W3(Tm[q])*n,1)) for q,n in m.items()}; print(f'{k:38s} walls .3-2 {W3(f):4.0f}',out[k],f'| bars .5-3 {f[12:18].sum():.0f} (data {S[12:18].sum():.0f}), 3-9 {f[18:20].sum():.1f} | scale {a:.2f}+-{1/np.sqrt((f*f/eS**2).sum()):.2f} chi2 w {ch[iw].sum():.0f} b {ch[ib].sum():.0f} y {ch[iy].sum():.0f} | unscaled {(((S-f)/eS)**2).sum():.0f}')
for k in Tm: f=Tm[k]; a=(S*f/eS**2).sum()/(f*f/eS**2).sum(); ch=((S-a*f)/eS)**2; print(k,'alone: decays %.0f chi2 w %.0f b %.0f y %.0f'%(a,ch[iw].sum(),ch[ib].sum(),ch[iy].sum()))
json.dump(out,open('c2.json','w'),indent=1)
