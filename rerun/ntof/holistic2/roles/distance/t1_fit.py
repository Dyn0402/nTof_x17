import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1lib import *
for nm in ['','_nomap']:
  for ro in ['AD','CD','AB','CB','DA','DC']:
    e=load(ro,nm=nm); base=(e.a>.05)&(e.a<.95)&(abs(e.ry)<60)&(abs(e.rz)<80)
    for lab,c in [('.15-.45',(e.txt>.15)&(e.txt<.45)),('.15-.3',(e.txt>.15)&(e.txt<.3)),('.3-.45',(e.txt>.3)&(e.txt<.45)),('.45-.7',(e.txt>.45)&(e.txt<.7)),('|xr|<170',(e.txt>.15)&(e.txt<.45)&(abs(e.xr)<170)),('xr>170',(e.txt>.15)&(e.txt<.45)&(abs(e.xr)>170)),('dy>0',(e.txt>.15)&(e.txt<.45)&(e.dy>0)),('dy<0',(e.txt>.15)&(e.txt<.45)&(e.dy<0))]:
        q=e[base&c&(abs(e.dy/e.L)<2.0)]
        if len(q)<40: continue
        f=solve(q,y0free='dy' not in lab); print(ro,nm or 'map',f'{lab:9s}',{k:round(v,3) for k,v in f.items()},'<L>',round(q.L.median()))
