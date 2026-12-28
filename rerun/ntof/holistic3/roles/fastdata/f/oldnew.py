"""oldnew.py -- wall counts per 10B capture: role early's sb4c (Geant4 11.3.2 neutrons, disc r 25 mm at y=0) against my 478 keV gammas (11.4.3, disc at y=-45)"""
import numpy as np,pandas as pd,io
d=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/early/sim/sb4c_1_nsingles.csv',header=None,names='arm g0 g1 g2 g3 p0 p1 E t vol proc first'.split()); n=int(open('/media/ucla/work/ntof_pass2/holistic/early/sim/sb4c_1_n.txt').read()); b=(d.vol=='Slab')&(d.proc=='neutronInelastic')
TH=[.05,.1,.15,.2,.25,.3,.35,.45,.6]; f=lambda X:[ (X>t).sum() for t in TH]
print('old, events',n,'rows',len(d),'from slab',b.sum()); print('old per neutron x1e3',np.round(np.array(f(d.loc[b,['g0','g1','g2','g3']].to_numpy()))/n*1e3,2)); print('  bars p0,p1',np.round(np.array(f(d.loc[b,['p0','p1']].to_numpy()))/n*1e3,2))
for t in('G31a','G21a'):
    x=np.fromfile(f'f/sim/{t}_light.f32','f4').reshape(-1,29); m=int(open(f'f/sim/{t}_n.txt').read()); print(t,'per gamma x1e3',np.round(np.array(f(x[:,[17,20,23,26]]))/m*1e3,2)); print('  bars',np.round(np.array(f(x[:,[3,10]]))/m*1e3,2)); print('  mean v of wall hits',np.round((x[:,[19,22,25,28]].sum()/x[:,[17,20,23,26]].sum()),1),'per arm',[round(float((x[x[:,1]==a][:,[19,22,25,28]].sum()/x[x[:,1]==a][:,[17,20,23,26]].sum())),1) for a in range(4)])
