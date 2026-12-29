"""c0.py -- closure of corr.py without a correction; sensitivities to simple gain and offset functions; mV of the cuts; wall edge"""
from corr import *; import pandas as pd
setE(corrected(None)); print('bins equal to the published reduction:',np.abs(base.H-OR).max()); r0=both('no correction')
R=[('none',)+r0]
for T in(5,10,20,40):
    g=lambda i,E,t:-1.*np.exp(-(t-20)/T); setE(corrected(g)); R.append((f'gain -1 % at 20 ms, T={T}',)+both(f'corrected for gain -1 % at 20 ms, T = {T} ms'))
for T in(10,40):
    g=lambda i,E,t:-1.*np.exp(-(t-20)/T)/mV_of(i//2,i%2,E)*100; setE(corrected(g)); R.append((f'offset -1 mV at 20 ms, T={T}',)+both(f'corrected for offset -1 mV at 20 ms, T = {T} ms'))
pd.DataFrame(R,columns='what tau1 tau33 tau25 c1 c33 c25'.split()).to_csv('sens.csv',index=False)
_e=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/scint/edges_final.csv'); print('plastic edge / mV at 3.3 and 2.5 MeV:',[(round(x,0),round(mV_of(j//2,j%2,3.3)),round(mV_of(j//2,j%2,2.5))) for j,x in enumerate(_e[_e.kind=='plastic'].T_mV)])
W=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/scint/edges_final.csv'); WM=W[W.kind=='wall'].edge_MeV.to_numpy().reshape(4,4); k=(EV['E']>3.3)&(EV['E']<7.5)
for lo,hi in((20,25),(25,32),(42,79)): q=k&(EV['t']>=lo)&(EV['t']<hi); u=EV['W'][q]/WM[I[q]//2,EV['g'][q]]; print(lo,hi,'d ln N / d ln (wall gain) = %.3f'%((u<1.05).mean()/.05*1.),end=' ; ')
print()
