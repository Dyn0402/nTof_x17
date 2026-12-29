"""delay.py -- Geant4 clusters by delay between the direct arrival of the beam neutron and the pulse: how much of each time bin comes from neutrons that wandered? -> delay.csv"""
import numpy as np,pandas as pd,os; H='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'; T=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95]); R=[]
for p,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    y=np.load(f'/media/ucla/work/ntof_pass2/holistic4/hard/mc_{p}.npz',allow_pickle=True); q0=y['p']; x={k:np.r_[y[k],y[k]] for k in('t','E0','w','kind','Z','x','y','z')}; x['e']=np.r_[q0[:,0],q0[:,1]]
    ms=x['t']/1e6; E=x['E0']; tof=72.2985*19.5/np.sqrt(E)*1e-3; d=ms-tof
    for n,(a,b) in dict(soft=(1,1.75),step=(1.75,2.5),hard=(3,7)).items():
        q=(x['e']>=a)&(x['e']<b); h=np.histogram(ms[q],T,weights=x['w'][q])[0]; print(p,n,'all',h.round(0))
        for c in(.3,1.,2.,4.): k=q&(d>c); g=np.histogram(ms[k],T,weights=x['w'][k])[0]; print('   delay >',c,'ms: share',(g/h).round(2)); R.append(dict(per=p,win=n,cut=c,**{f't{t}':v for t,v in zip(T[:-1],g/h)}))
        print('   E0>2 eV share',(np.histogram(ms[q&(E>2)],T,weights=x['w'][q&(E>2)])[0]/h).round(2))
pd.DataFrame(R).to_csv('delay.csv',index=False)
