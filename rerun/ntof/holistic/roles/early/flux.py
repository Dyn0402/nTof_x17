"""flux.py -- rates per pulse and per neutron of the beam (Ph4 flux, 7e12 p) against neutron energy: hydrogen step, hard singles, triggers; and the 478 keV light of the B4C runs = arrival of the beam at the target -> flux.csv"""
from times import *; import importlib.util
sp=importlib.util.spec_from_file_location('ylib',D+'../yields/lib.py'); y=importlib.util.module_from_spec(sp); sp.loader.exec_module(y)
T=pd.read_csv(D+'times.csv'); S=T.groupby(['cfg','t0','t1'])[['H','hard','low']].sum().reset_index(); S['Nb']=[y.Nn(E_of_t(b),E_of_t(a)) for a,b in zip(S.t0,S.t1)]; S['E']=[E_of_t((a*b)**.5) for a,b in zip(S.t0,S.t1)]
P=S.pivot(index='t0',columns='cfg'); O=pd.DataFrame(dict(E=P['E']['3He'],Nbeam=P['Nb']['3He']))
s10=3837*np.sqrt(.0253/O.E); O['B4C_abs']=1-np.exp(-2.19e22*.25*s10*1e-24)
O['g478']=P['low']['B4C']-.27*P['low']['3He']; O['g478_per_abs']=O.g478/(O.Nbeam*O.B4C_abs)*1e3
b12=lambda n:n*(np.exp(-O.index/29.14)-np.exp(-O.index*2**.5/29.14))
for c in('3He','B4C','none'): O[c+'_H/N']=P['H'][c]/O.Nbeam*1e3; O[c+'_hard/N']=P['hard'][c]/O.Nbeam*1e3
O['H/478']=P['H']['3He']/O.g478*O.B4C_abs*10; O['hard/478']=P['hard']['3He']/O.g478*O.B4C_abs*10
O.to_csv(D+'flux.csv'); pd.set_option('display.width',250); print(O[:18].round(4).to_string())
