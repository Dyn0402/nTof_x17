# measurements in 0211_095657292 on planes of known z; camera moved by its errors for the size error
from meas import *
import copy
n='0211_095657292'; k=1.765; g=lambda x,y:(900+x/k,300+y/k)
rng=np.random.default_rng(1)
def M(name,uv,ax,v,dv=20,sig=(11,14,31)):
    C=cam(n); X=hit(C,uv,ax,v); S=[]
    for i in range(200):
        D=copy.copy(C); d=C.ray(*uv); c=C.c+rng.normal(0,sig); j='xyz'.index(ax); S.append(c+d*(v+rng.normal(0,dv)-c[j])/d[j])
    print(f'{name:42s}',np.round(X).astype(int),'+-',np.round(np.std(S,0)).astype(int))
M('panel top right',g(412,903),'z',-2330); M('panel bottom right',g(410,1062),'z',-2330); M('panel top left(hidden)',g(160,896),'z',-2330)
for dz in (-2084,-2150,-2250): M(f'bubbler tray front top right z{dz}',g(414,1152),'z',dz); M(f'bubbler tray front bottom right z{dz}',g(414,1213),'z',dz)
M('bubbler back rim right (at wall)',g(400,1123),'z',-2386)
for nm,y in (('basket cables top',474),('basket cables bottom',497),('basket wire top',462),('basket wire bottom',514)): M(nm,g(400,y),'z',-1085)
C=cam(n)
import json
for p in json.load(open('model/out/parts_all.json')):
    if p['id'] in('photo_top_ew_n','photo_top_ew_s','room_tray1_cables','room_tray2_cables','room_tray3_cables','photo_wire_tray'): print(p['id'],p.get('size_err_mm'),p.get('pos_err_mm'),p.get('note'))
print('brackets of the lowest tray')
for uv in ((455,630),(675,632)): M('bracket tip',uv,'z',-1930,dv=60)
