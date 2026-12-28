from meas import *
C=cam('0515_081914503'); f=1400/600
g=lambda x,y:(700+x/f,1020+y/f)
for n,x,y in (('upper block, outer top corner',177,170),('upper block, top edge inner',385,150),('lower block outer top corner',178,340),('lower block top edge, inner',470,315),('lower block small inner',690,340),('disc rim a',240,545),('disc rim b',405,715),('sector seam outer',405,715),('sector seam inner',540,555),('upper rim far',200,70),('seam2',690,345)):
    print(n,np.round(hit(C,g(x,y),'y',-1445)), 'r=%.0f'%np.hypot(*(hit(C,g(x,y),'y',-1445)[[0,2]]-[25,20])))
print('valve body corners at y=-1330'); 
for n,x,y in (('act far left',395,140),('act near left',390,235),('act right near',540,240),('act right far',535,145),('plate top',575,120),('plate bottom',595,250)): print(n,np.round(hit(C,g(x,y),'y',-1330)))
import json
for p in json.load(open('model/out/parts_all.json')):
    if p['id']=='pile_lipe_disc_up': print(p['poly'],p.get('note'))
