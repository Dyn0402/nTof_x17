"""pairt.py -- wall-plastic time difference (raw tof) against time since the flash; loss outside the window; bunches without a flash time -> pairt.csv"""
import numpy as np,pandas as pd,sys; from load_util import *; R=[]
_e=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/scint/edges_final.csv'); WE=_e[_e.kind=='wall'].T_mV.to_numpy().reshape(4,4); SL=np.array([14,20,25,32,42,79.]); C={}
for r in(224545,224566,224580,224602,224625,224645,224670,224703):
    T=np.load(f'/media/dylan/data/x17/holistic2/lifetime/red/lt_{r}.npz')['T']; d=np.load(f'/media/dylan/data/x17/holistic2/lifetime/ev/{r}.npz')['dtc']; T=T[T['t']>14]; a=(T['id']>>4).astype(int); g=(T['id']>>2&3).astype(int); b=(T['id']>>1&1).astype(int); E=E_of(a,b,T['p']); k=(E>3.3)&(E<7.5)&(T['w']>=WE[a,g]); x=np.abs(T['dt']-d[a]); s=np.digitize(T['t'],SL)-1
    for c in(0,1):
        for j in range(5):
            q=k&((T['id']&1)==c)&(s==j); C[c,j]=C.get((c,j),0)+np.array([(x[q]<5).sum(),(x[q]<12).sum(),(x[q]<38).sum(),(x[q]<62).sum()])
for j in range(5):
    n=C[0,j]-C[1,j]; print(f'{SL[j]:.0f}-{SL[j+1]:.0f} ms: pairs in 38 ns {n[2]}, outside 5 ns {1-n[0]/n[2]:.4f}, outside 12 ns {1-n[1]/n[2]:.4f}, between 38 and 62 ns {(n[3]-n[2])/n[2]:.5f} +- {C[0,j][3]**.5*0+max(n[3]-n[2],1)**.5/n[2]:.5f}'); R.append(dict(t0=SL[j],t1=SL[j+1],n38=n[2],out5=1-n[0]/n[2],out12=1-n[1]/n[2],out38_62=(n[3]-n[2])/n[2]))
pd.DataFrame(R).to_csv('pairt.csv',index=False)
