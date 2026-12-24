"""Absolute 12B yield in the capsule's CFRP from the EAR2 flux and the n_TOF integral measurement (Zugec 2014: int sigma/E dE = 36+-5 mb), and the vertex library."""
import numpy as np, uproot
ns={}; src=open('indep.py').read(); a=src.index('# ---- geometry'); b=src.index('# ---- cross sections'); exec('import numpy as np\n'+src[a:b],ns); region=ns['region']
rng=np.random.default_rng(3); n=60000; xz=rng.normal(0,8.92,(n,2)); ys=np.arange(-37,51,.2)+.1; path=np.zeros(n); V=[]
for i,y in enumerate(ys):
    m=region(np.c_[xz[:,0],np.full(n,y),xz[:,1]])==2; path[m]+=.2; V.append(np.c_[xz[m,0],np.full(m.sum(),y),xz[m,1]])
V=np.concatenate(V); V=V[rng.permutation(len(V))[:200000]]; open('g4/cfrplib.csv','w').write('volume,x_mm,y_mm,z_mm\n'+''.join(f'He3Cap_CFRP,{x:.3f},{y:.3f},{z:.3f}\n' for x,y,z in V))
gc=path.mean()/10*1.55*.8968; print('mean CFRP path per beam neutron (mm)',path.mean(),' carbon g/cm2',gc,' mean y',V[:,1].mean())
f=uproot.open('/home/dylan/CLionProjects/MX17_Full_Geant/data/Final_evaluated_flux_Phase4_EAR2.root')
for k in f.keys():
    o=f[k]; print(k,o.classname,getattr(o,'member',lambda x:'')('fTitle'))
h=f['h_flux_ear2']; v,e=h.to_numpy(); c=np.sqrt(e[1:]*e[:-1]); print('axis',e[0],e[-1],'title',h.member('fXaxis').member('fTitle'),'|',h.member('fYaxis').member('fTitle')); 
for E in (.01,.025,.1,1,1e6,1e7,1.4e7,2e7,5e7,1e8,3e8): i=np.searchsorted(e,E)-1; print(f'{E:9.3g} eV  flux value {v[min(i,len(v)-1)]:.4g}')
du=np.log(e[1:]/np.maximum(e[:-1],1e-9)); m=(c>1.4e7)&(c<1e8); th=(e[:-1]>=1e-3)&(e[1:]<=2.); 
print('mean value 14-100 MeV',np.average(v[m],weights=du[m]),'sum v*du thermal window',(v*du)[th].sum())
nB=gc/12.011*.6022*.989*36e-3*np.average(v[m],weights=du[m]); print(f'12B per nominal pulse in the capsule CFRP: {nB:.0f}  (+-14 % cross section, +-20 % flux shape, +-15 % beam profile)')
