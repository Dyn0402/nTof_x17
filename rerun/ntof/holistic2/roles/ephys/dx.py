"""dx.py -- item 5: D with the x view alone (dwave/xonly.csv, live treatment, odd acquisitions) against A and C capsule tracks per own trigger, each relative to its value after 30 ms -> dx.csv"""
from lib import *
x=pd.read_csv('../dwave/xonly.csv'); x=x[x['mode']=='live']; L=x[x.lo>=30]; dl=np.average(L.net,weights=L.nD); r=pd.read_csv('rate.csv'); r=r[r.sel=='own_capsule']; O=[]
for q in x[(x.lo>=8)&(x.lo<30)].itertuples():
    v=[]
    for a in 'AC':
        f=lambda lo,hi:(lambda z:z.n.sum()/(z.own_trig*z.acc).sum())(r[(r.arm==a)&(r.lo>=lo)&(r.hi<=hi)]); v.append(f(q.lo,q.hi)/f(30,74))
    O.append(dict(lo=q.lo,hi=q.hi,D=q.net/dl,e=q.enet/dl,A=v[0],C=v[1],D_over_AC=q.net/dl/np.mean(v),e_ratio=q.enet/dl/np.mean(v),spread_AC=abs(v[0]-v[1])/np.mean(v)/2,background_over_signal=q.fbg/q.net))
O=pd.DataFrame(O); O.to_csv('dx.csv',index=False); print(O.round(3).to_string())
