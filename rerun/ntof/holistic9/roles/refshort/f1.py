"""f1.py -- fig1_refshort.json: same keys as short9/fig1_short9.json, with the efficiency for 1.2 mm of fibre and the height with the zero from tracks"""
from c1 import *; import json
o=json.load(open('../short9/fig1_short9.json')); T={k:tm(f,d=d)[0] for k,f,d in(('m','bp_w12','sim/'),('F','f_w12','sim/'),('N','n_w12','sim/'),('coil','bp_coil','../short9/sim/'),('C','c10_cap','../short9/sim/'))}
o['walls']={'INCL':(1412*T['m']+61*T['coil']+369*T['F']+245*T['N']+20*T['C'])[iw].tolist(),'Binary, isomer share .47':((2307*.47+191)*T['m']+(218*.47+27)*T['coil']+27*T['F']+55*T['N']+109*T['C'])[iw].tolist()}
o['height']['bp_cap']=T['m'][iy].tolist(); o['short_height']=DY[:,0].tolist(); o['short_height_err']=DY[:,1].tolist(); o['short_walls']=DW[:,0].tolist(); o['short_walls_err']=DW[:,1].tolist(); o['al28_place']={'note':'short9 values, not confirmed place by place; two places 1.9 (1.3-2.5) and .5-.8'}
json.dump(o,open('fig1_refshort.json','w')); print({k:round(sum(v[1:10])) for k,v in o['walls'].items()})
