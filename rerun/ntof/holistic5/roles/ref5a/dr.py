"""dr.py -- test 3: ratios 3He/none and B4C/none against time, data over Geant4 (cube.npz of moder: tube law, 12B removed; own raw counts agree, raw.py). Kapton corrections as option; edge with lead or none."""
import numpy as np,pandas as pd
Z=np.load('/media/ucla/work/ntof_pass2/holistic4/moder/cube.npz'); T=Z['T']; C=dict(none=.84,B4C=.83,**{'3He':.97}); W=dict(soft=(0,3),step=(3,6),low=(0,6),hard=(8,24)); R=[]
s=lambda k,i,u,v:(Z[k] if i is None else Z[k][i])[:,:,u:v].sum((0,2)); mg=[(0,1),(1,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9)]; ag=lambda x:np.array([x[a:b].sum() for a,b in mg])
for w,(u,v) in W.items():
  for ed in('lead','nolead'):
    O={}
    for p in C:
        E=('E_3He' if p=='3He' else 'E_none') if ed=='lead' else 'E_nopb'; d,vd=ag(s(f'D_{p}_0',None,u,v)),ag(s(f'V_{p}_0',None,u,v)); g=ag(s(f'H_{p}',0,u,v)+s(f'N_{p}',0,u,v)); vg=ag(s(f'H_{p}',1,u,v)+s(f'N_{p}',1,u,v)); e,ve=ag(s(E,0,u,v)),ag(s(E,1,u,v)); m=g*C[p]+e; O[p]=(d/m,np.sqrt(vd/d**2+(vg*C[p]**2+ve)/m**2),d,m)
        R.append(dict(win=w,edge=ed,what=p,**{f'{T[a]:.1f}':x for (a,b),x in zip(mg,d/m)}))
    for a,b in(('3He','none'),('B4C','none'),('3He','B4C')):
        r=O[a][0]/O[b][0]; er=r*np.hypot(O[a][1],O[b][1]); R.append(dict(win=w,edge=ed,what=f'{a}/{b}',**{f'{T[x]:.1f}':y for (x,_),y in zip(mg,r)})); R.append(dict(win=w,edge=ed,what='  +-',**{f'{T[x]:.1f}':y for (x,_),y in zip(mg,er)}))
        k=slice(3,8); wt=1/er[k]**2; mu=(wt*r[k]).sum()/wt.sum(); print(w,ed,a,b,'5-20 ms mean %.2f chi2 %.1f/4'%(mu,(wt*(r[k]-mu)**2).sum()),'late/early %.2f'%(r[6:8]@wt[3:5]/wt[3:5].sum()/(r[3:5]@wt[:2]/wt[:2].sum())))
R=pd.DataFrame(R); R.to_csv('dr.csv',index=False); print(R.round(2).to_string())
