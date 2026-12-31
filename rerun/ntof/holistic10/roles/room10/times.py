"""times.py -- hard pulses (3-7 MeV, eight bars) in the nine time bins of the page's chart captures/hard, data after 12B / new Geant4 -> hard_time.csv ; soft 1-1.75 MeV the same"""
import numpy as np,pandas as pd,ana10 as A
T=[1.008,1.6,2.5,3.6,5,7,9,11,14,20]; o=np.load('../../holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; R=[]; M={}
for s,per in(('none','none'),('B4C','B4C'),('3He','3He'),('E_none','none'),('E_3He','3He')):
    x=A.load('new',s); acc=[]
    for i in range(0,9,3):          # the labels of ana10 are rounded: three bins at a time, one by one
        for k in range(i,i+3): A.WIN=(T[k],T[k+1]); d=A.obs(x,per,nr=4); acc.append(d[f'hard {T[k]:.0f}-{T[k+1]:.0f} ms'])
    M[s]=np.array(acc)
for p in('none','B4C','3He'):
    e='E_3He' if p=='3He' else 'E_none'; g=M[p]+M[e]; d=o['d_'+p][:,j].sum(1); v=o['v_'+p][:,j].sum(1); r=d[:9]/g[:,0]
    for k in range(9): R.append(dict(target=p,lo=T[k],hi=T[k+1],x=(T[k]*T[k+1])**.5,data=d[k],g4=g[k,0],ratio=r[k],err=r[k]*(v[k]/d[k]**2+g[k,1]/g[k,0]**2)**.5))
    print(p,'data',d.sum(),'g4',g[:,0].sum(),d.sum()/g[:,0].sum())
R=pd.DataFrame(R); R.to_csv('hard_time.csv',index=False); print(R.pivot(index='lo',columns='target',values=['ratio','err']).round(2).to_string())
