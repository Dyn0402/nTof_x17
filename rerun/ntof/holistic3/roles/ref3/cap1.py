import cv2,glob,numpy as np
from ba5 import *
b=np.load('b6_skip.npz'); u=proj(b['c'][1:2],b['pp'][1:2],float(b['f']),b['k'],np.array([[-14,-32,-4.]]))[0][0]; print(u)
im=cv2.imread(glob.glob('../photos/2026-12-26_zip/*081056955*')[0]); x,y=int(u[0]),int(u[1]); r=80
c=im[y-r:y+r,x-r:x+r]; c=cv2.resize(c,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC); c=np.clip(255*(c/200.)**.6,0,255).astype(np.uint8)
for g in range(0,160,20): cv2.putText(c,str(x-r+g),(g*6,14),0,.45,(255,255,0),1); cv2.putText(c,str(y-r+g),(4,g*6+5),0,.45,(0,255,0),1)
cv2.imwrite('_cap_081056955.png',c)
