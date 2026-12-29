"""t2: residual per beam neutron vs energy; hard/soft of the residual; H and non-H parts of G4 in time."""
from lib import *
np.set_printoptions(linewidth=220,precision=2,suppress=True)
T=np.array([.7,1.01,1.3,1.7,2.2,2.8,3.6,4.6,5.5,6.5,8,9.5,11,13,15,17.5,19.95]); E=[1,1.75,3,7]; Lf=19.45
En=5.2276e-3*(Lf/T)**2  # eV, T in ms -> v=L/T m/ms=km/s
phi=np.array([ana.npulse(En[i+1],En[i]) for i in range(len(T)-1)])/1e5
print('T   ',T); print('E eV',En.round(4)); print('beam n 1e5',phi)
ES=dict(none='E_none',B4C='E_none',**{'3He':'E_3He'}); K={}
for per in('none','B4C','3He'):
    D,V=cube(per,T,E); D,V=D.sum(0),V.sum(0); D0=cube(per,T,E,sub=False)[0].sum(0); x=loadmc(per); b=bars(x); q=b[:,3].astype(int); h=(x['kind'][q]==1)&(x['Z'][q]==1)
    H=lambda m:np.histogram2d(b[m,1],b[m,0],(T,E),weights=b[m,2])[0]; Hv=np.histogram2d(b[:,1],b[:,0],(T,E),weights=b[:,2]**2*4)[0]
    e=bars(loadmc(ES[per])); G=np.histogram2d(e[:,1],e[:,0],(T,E),weights=e[:,2])[0]; Gv=np.histogram2d(e[:,1],e[:,0],(T,E),weights=e[:,2]**2*4)[0]
    MH,MN=H(h),H(~h); R=D-MH-MN-G; er=np.sqrt(V+Hv+Gv); K[per]=(D,MH,MN,G,R,er)
    print('==',per); print('12B part hard',(D0-D)[:,2]); print('hard data/phi  ',D[:,2]/phi); print('hard G4nonH/phi',MN[:,2]/phi); print('soft G4 H/phi  ',MH[:,0]/phi); print('R hard/phi     ',R[:,2]/phi); print('  err          ',er[:,2]/phi); print('R soft/phi     ',R[:,0]/phi); print('  err          ',er[:,0]/phi); print('R hard/G4 nonH ',R[:,2]/MN[:,2]); print('R hard/R soft tot(3.6-13)',R[6:13,2].sum()/R[6:13,0].sum(),' G4 nonH',MN[6:13,2].sum()/MN[6:13,0].sum(), 'G4 H hard',MH[:,2].sum())
for p in('B4C','3He'):
    d=K[p][0]-K['none'][0]; print(p,'- none: data hard/phi',d[:,2]/phi,'\n    G4 hard/phi',(K[p][1]+K[p][2]-K['none'][1]-K['none'][2])[:,2]/phi,'\n    data soft/phi',d[:,0]/phi,'\n    G4 soft/phi',(K[p][1]+K[p][2]-K['none'][1]-K['none'][2])[:,0]/phi)
