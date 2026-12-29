"""c2d.py -- (1) scale of the early run 224457 against production 224570 at 5-7 and 7-9 MeV, same target; (2) common gain that makes data/Geant4 flat above 3 MeV; (3) 7-9 ratio against time; (4) missing pulses 7-9 with gain errors; (5) muon check of response at 7-9 MeV"""
from c2c import *; from scipy.optimize import brentq
print('(1) gain factor of the early run that gives the production count at 5-7, 7-9 MeV (same rate per proton)')
Dp=data('prod'); R=[]
for i,b in enumerate(BARS):
    o=[]
    for lo,hi in((3,5),(5,7),(7,9)):
        s=f(lo,hi); tgt=Dp[0][i,s].sum()
        def g(x): n,Q=cnt('3He',b,E,T0,T1,x); return (n/Q-Dp[2][i]*.9)[s].sum()-tgt
        o.append(brentq(g,.8,1.25))
    R.append(o)
R=np.array(R); print(pd.DataFrame(R,index=BARS,columns=['3-5','5-7','7-9']).round(3).T.to_string()); print('mean',R.mean(0),'rms',R.std(0,ddof=1),'without C2 D1 D2',R[[0,1,2,3,4]].mean(0),R[[0,1,2,3,4]].std(0,ddof=1))
base={s:sim(s) for s in KEY} if 'KEY' in globals() else {s:sim(s) for s in('none','B4C','3He','E_none','E_3He','E_nopb')}
print('(2) common gain with a flat ratio 3-11 MeV'); s=f(3,11)
for p in PS:
    for ed in(ED[p],'E_nopb'):
        m=(base[p][0]+base[ed][0])[:,s].sum(0); vm=(base[p][1]+base[ed][1])[:,s].sum(0); O=[]
        for g in np.arange(.94,1.14,.005):
            d=data(p,gb=[g]*8); y=d[0][:,s].sum(0); v=d[1][:,s].sum(0)
            A=1.5
            for _ in range(20): w=1/(v+A*A*vm+(.01*y)**2); A=(w*y*m).sum()/(w*m*m).sum()
            O.append((g,((y-A*m)**2*w).sum(),A))
        O=np.array(O); k=O[:,1].argmin(); ok=O[O[:,1]<O[k,1]+1,0]; print(p,ed,'g %.3f (%.3f-%.3f) chi2 %.1f/6 A %.2f; chi2 at g=1 %.1f A %.2f'%(O[k,0],ok.min(),ok.max(),O[k,1],O[k,2],O[abs(O[:,0]-1).argmin(),1],O[abs(O[:,0]-1).argmin(),2]))
print('(3) against time: 3-7 and 7-9 with lead')
for t0,t1 in((T0,3),(3,6),(6,10),(10,T1)):
    G={x:sim(x,t0=t0,t1=t1) for x in('none','B4C','3He','E_none','E_3He')}
    for p in PS:
        d=data(p,t0=t0,t1=t1); r=[]
        for n in('3-7','7-9'): q=WN[n]; a=(G[p][0]+G[ED[p]][0])[:,q].sum(); va=(G[p][1]+G[ED[p]][1])[:,q].sum(); x=d[0][:,q].sum(); r+=[x/a,x/a*np.sqrt(va/a**2+d[1][:,q].sum()/x**2)]
        print('%.0f-%.0f ms'%(t0,t1),p,np.array(r))
print('(4) data - Geant4 at 7-9 MeV per 7e12 p, lead / no lead, for gain .975, 1, 1.025')
for p in PS: print(p,[tuple(round((data(p,gb=[g]*8)[0]-base[p][0]-base[ed][0])[:,WN['7-9']].sum(),1) for ed in(ED[p],'E_nopb')) for g in(.975,1.,1.025)])
