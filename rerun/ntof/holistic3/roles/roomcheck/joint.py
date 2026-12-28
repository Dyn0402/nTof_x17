# the same points in new and July photos: cylinder bore, cradle corner, gas panel
import os
from meas import *
from PIL import Image
from pathlib import Path
Q=photo.poses()
def camj(n):
    photo.PH=Path('../photos'); s=photo.small(n).size; photo.PH=Path('ph'); return photo.Cam(Q[n],s)
M,F=cam('0515_081914503'),cam('0211_095657292'); J1,J2,J3=camj('0717_090050496'),camj('0810_073843910'),camj('0810_072340927')
b=[(M,(420,670)),(J1,(1646,1005))]
print('cameras',[np.round(c.c) for c in (M,J1,J2)])
print('bore, May + 17 July',tri(b)); 
print('bore ray 17 July on z=',{z:np.round(hit(J1,(1646,1005),'z',z)) for z in (2370,2467,2560,2650)})
print('bore ray May on z=',{z:np.round(hit(M,(420,670),'z',z)) for z in (2370,2467,2560,2650)})
print('cradle corner: May',np.round(hit(M,(511.4,741.5),'y',-1510)),' 10 Aug',np.round(hit(J2,(1207.6,1044.8),'y',-1510)),' tri',tri([(M,(511.4,741.5)),(J2,(1207.6,1044.8))]))
for nm,C,tr,br,tl in (('Feb',F,(1133.4,811.6),(1132.3,901.7),None),('10 Aug',J3,(966,239),(916.5,393.8),(721.7,210))):
    a,b_=hit(C,tr,'z',-2330),hit(C,br,'z',-2330); print('panel',nm,'top right',np.round(a),'bottom right',np.round(b_),'length',round(np.linalg.norm(a-b_)))
print('tray corner Aug, front z -2084',np.round(hit(J3,(890.7,479),'z',-2084)),'Feb',np.round(hit(F,(1134.6,952.7),'z',-2084)),'tri',tri([(J3,(890.7,479)),(F,(1134.6,952.7))]))
print('panel tr tri',tri([(J3,(966,239)),(F,(1133.4,811.6))]),'br',tri([(J3,(916.5,393.8)),(F,(1132.3,901.7))]))
