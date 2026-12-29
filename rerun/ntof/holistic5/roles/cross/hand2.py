"""hand2.py -- second hand case: electrons through the capsule. Lines whose middle point lies < 6 mm from the axis, against Highland with liner 2 x .5 mm Al, wrap 2 x 1.46 mm CFRP (1.5 g/cm3), 21.6 mm 3He of .0627 g/cm3, and the .0036 of windows, cathodes, air and gas."""
from xs import *
J=pd.read_parquet('cache/sim.parquet'); J=J[(J.part=='in')&~J.odd]; P=lambda c,i:J['g'+c+i]+J['p'+c+i]/J['pz'+i]*(-9.51-J['gz'+i])
z0=-9.51; X=(P('x','1')+P('x','2'))/2; Y=(P('y','1')+P('y','2'))/2; cx=-14.78-.0489*(Y+35); J=J[((X-cx).abs()<6)&(Y.between(-60,-10))]
xc=2*.05/8.897+2*.146/(41.7/1.5)+2.16*.0627/(94.32*.75); print('x/X0 capsule %.4f (Al %.4f, fibre %.4f, helium %.4f)'%(xc,2*.05/8.897,2*.146/(41.7/1.5),2.16*.0627/(94.32*.75))); XX=xc*1.06+.00361
for lo,hi in ((4,5),(6,7),(8,10)):
    q=J[(J.ke_in>lo)&(J.ke_in<hi)]; k=np.abs(np.concatenate([(q[f'p{c}1']/q.pz1-q[f'p{c}2']/q.pz2).to_numpy() for c in 'xy'])); T=q.ke_in.mean()-.9; p=np.sqrt(T*T+2*T*.511); b=p/(T+.511); print(f'{lo}-{hi} MeV n={len(q)} Geant4 68% {1e3*np.percentile(k,68.27):.0f} mrad; Highland {13.6e3/(b*p)*np.sqrt(XX)*(1+.038*np.log(XX/b**2))*1.04:.0f} mrad (energy after ~.9 MeV loss); cut |tan| < .5 truncates')
