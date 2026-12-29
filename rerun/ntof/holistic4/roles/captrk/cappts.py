"""cappts.py f1.root ... -- captures in the capsule's aluminium (al_primary_MeV > 0, within 60 mm of the capsule): positions, weights, energies -> cappts.parquet; captures per neutron, height profile"""
import sys,uproot,numpy as np,pandas as pd
L=[];N=0
for f in sys.argv[2:]:
    a=uproot.open(f)['EventTree'].arrays(['cap_x','cap_y','cap_z','weight','neutron_E_eV','al_primary_MeV'],library='pd'); N+=len(a); L.append(a[a.al_primary_MeV>0])
a=pd.concat(L); c=a[(a.cap_y.between(-75,25))&(np.hypot(a.cap_x+15.2,a.cap_z+8.1)<22)]; c.to_parquet(sys.argv[1]); w=c.weight; print('neutrons',N,'Al captures',len(a),'in capsule',len(c),'per neutron',w.sum()/N,'w',w.min(),w.max())
y=c.cap_y+35; print('height rel. to drawn centre: mean %.1f median %.1f'%(np.average(y,weights=w),np.median(y))); print(np.histogram(y,np.arange(-40,61,10),weights=w/w.sum())[0].round(3)); print('x,z mean',np.average(c.cap_x,weights=w),np.average(c.cap_z,weights=w))
