"""geo_only.py -- arm ratios of the simulation with one common edge for all arms (geometry + pose only), then with scint's edges. Posed (b12m)."""
from cells import *
for e in (2.8,3.2,3.6,4.0):
    s,_=sim(np.full((4,2),e),np.full((4,4),.285)); t=s.sum((1,2)); print('common plastic edge',e,'MeV  arms A-D /mean',(t/t.mean()).round(3),'total/1000 decays',(1e3*t.sum()).round(1),'bars/mean',(s.sum(2)/s.sum(2).mean()).round(3).tolist())
print('scint edges plastic',EP.round(2).tolist()); print('wall',EW.round(3).tolist())
