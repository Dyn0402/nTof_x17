"""c1tau.py -- half-life fits (ref4c's h4b.py) with the cosmic spectrum of every bar scaled by the beam/off gain: factor 1 (as in ref4c), GB of holistic2, own c1gain; adopted window and high-energy samples, all bars / C1 alone. -> c1tau.csv"""
import sys,os; R=os.getcwd()+'/'; sys.path.insert(0,R+'../ref4c'); from h4b import *; import pandas as pd; sys.path.insert(0,R+'../halflife'); from load_util import mV_of,E_of; O=[]
G0=np.ones(8); G2=np.array([1.035,.99,1.005,1.0225,1.1033,1.01,.9875,1.0225]); g=pd.read_csv(R+'c1gain.csv'); G3=g[g.handle=='time constant >8 MeV, all'].set_index('bar').g.loc['A1 A2 B1 B2 C1 C2 D1 D2'.split()].to_numpy(); GC=G0.copy(); GC[4]=1.1; OF0=B.OFF.copy(); D0=B.data
def off(G): return np.stack([np.histogram(E_of(i//2,i%2,G[i]*mV_of(i//2,i%2,B.zo.E[B.zo.i==i].to_numpy())),B.EB)[0] for i in range(8)]).astype(float)
for lab,G in(('none',G0),('C1 only 1.10',GC),('GB holistic2',G2)):
    of=off(G); 
    if lab=='none': print('check',np.abs(of-OF0).max())
    B.OFF[:]=of; B.data=D0; S=[('adopted 3.3-7.5, captures cancelled, 20 ms',dict(t=(20,79))),('same, 16 ms',dict(t=(16,79))),('same, 25 ms',dict(t=(25,79))),('4.1-7.5',dict(t=(20,79),E=(4.1,7.5))),('5.1-7.5',dict(t=(20,79),E=(5.1,7.5))),('3.3-7.5 pure 12B from 32 ms',dict(t=(32,79),tail=False)),('> 8 pure',dict(t=(20,79),E=(8.,13.),tail=False)),('> 9 pure',dict(t=(20,79),E=(9.,13.),tail=False))]
    for n,k in S: o=fit(**k); O.append(dict(gain=lab,fit=n,tau=o['tau'],e=o['err'],chi2=o['chi2'],ndf=o['ndf']))
    for i,b in((4,'C1'),(0,'A1'),(3,'B2')):
        B.OFF[:]=0; B.OFF[i]=of[i]; B.data=lambda **k:D0(**{**k,'bars':[i]}); o=fit(t=(20,79),E=(8.,13.),tail=False,a8=11.3/8,ea=1.6*.4); O.append(dict(gain=lab,fit='> 8 pure '+b,tau=o['tau'],e=o['err'],chi2=o['chi2'],ndf=o['ndf'])); B.OFF[:]=of; B.data=D0
O=pd.DataFrame(O); O.to_csv(R+'c1tau.csv',index=False); pd.set_option('display.width',200); O['x']=O.tau.map('{:.2f}'.format)+'+-'+O.e.map('{:.2f}'.format)+' '+O.chi2.map('{:.0f}'.format)+'/'+O.ndf.astype(str); print(O.pivot(index='fit',columns='gain',values='x').to_string())
