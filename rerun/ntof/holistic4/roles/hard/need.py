"""need.py -- what the missing pulses require: captures per pulse and mass of each element near chambers/walls. 3He, 8 bars, after the beam edge: 580 +- 60 hard counts (3-7 MeV, 1-20 ms). Efficiencies: Geant4 hard per capture by place; thermal fluence at walls 80, plastics 66 n/cm2 (1/v equivalent, simroom). -> need.csv"""
from lib import *; import json
FA=pd.read_csv(H3+'xs/cap/factors.csv').set_index('Z'); N=580.; eff={'capsule or chambers':5.5e-3,'walls':6.4e-3,'frame':4.5e-3,'on the bars':28e-3}
sig=dict(Cl=(17,33.5,35.45),Al=(13,.231,26.98),Fe=(26,2.56,55.85),Cu=(29,3.78,63.55),Mn=(25,13.3,54.94),Ti=(22,6.09,47.87),Ni=(28,4.49,58.69),Cr=(24,3.05,52.0),K=(19,2.1,39.1),S=(16,.53,32.06),N=(7,.0747,14.0)); R=[]
for pl,e in eff.items(): print(pl,'captures of Al type needed per pulse: %.0f'%(N/e))
for el,(z,s,A) in sig.items():
    r=FA.loc[z,'hard_right_per1e3']/FA.loc[13,'hard_right_per1e3']; m=lambda e,F:N/(e*r)/(F*s*1e-24*6.022e23/A)/1000
    R.append(dict(el=el,hard_rel_Al=r,kg_chambers=m(5.5e-3,80),kg_walls=m(6.4e-3,80),kg_on_bars=m(28e-3,66)))
R=pd.DataFrame(R); R.to_csv('need.csv',index=False); print(R.round(2).to_string())
for s in('npn','b4n','nph'):
    C=json.load(open(H3+f'ref3/room2/cap_{s}.json')); d=defaultdict(float)
    for k,v in C.items(): d[k.split('|')[0]]+=v
    print(s,{k:round(v) for k,v in d.items()})
