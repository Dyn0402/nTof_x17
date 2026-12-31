"""h9: hard pulses in the nine time bins of the page, data after 12B / Geant4 11.4.1 with weights for 11.4.3 -> hard_time.csv"""
import numpy as np,pandas as pd
exec(open('m4.py').read().split("D={(l,s)")[0]); T=[1.008,1.6,2.5,3.6,5,7,9,11,14,20]; o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; O=[]
F=dict(none=('new_none_171','new_E_none_42','none'),B4C=('new_B4C_224','new_E_none_42','pre'),**{'3He':('new_3He_141','new_E_3He_24','pre')})
for p,(a,b,per) in F.items():
    g=v=0
    for f,pp in((a,per),(b,'none' if 'none' in b else per)): d=run(f+'.npz',pp); d=d[d.hard]; w=d.w*d.l3; g=g+np.histogram(d.t,T,weights=w)[0]; v=v+np.histogram(d.t,T,weights=w*w)[0]*NR
    d=o['d_'+p][:,j].sum(1); dv=o['v_'+p][:,j].sum(1); r=d/g; print(p,g.sum(),d.sum()/g.sum(),[round(d[i:k].sum()/g[i:k].sum(),2) for i,k in((0,3),(3,5),(5,9))],[round(d[i:k].sum()/g[i:k].sum()*(v[i:k].sum())**.5/g[i:k].sum(),2) for i,k in((0,3),(3,5),(5,9))])
    for k in range(9): O.append(dict(target=p,lo=T[k],hi=T[k+1],x=(T[k]*T[k+1])**.5,data=d[k],g4=g[k],ratio=r[k],err=r[k]*(dv[k]/d[k]**2+v[k]/g[k]**2)**.5))
O=pd.DataFrame(O); O.to_csv('hard_time.csv',index=False); print(O.pivot(index='lo',columns='target',values=['ratio','err']).round(2).to_string())
