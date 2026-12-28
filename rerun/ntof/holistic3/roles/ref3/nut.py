import cv2,glob
from capfit import *
c,pp,f,k=load('skip'); X=np.array([[1.5,509,65.]]); O=[]
for i in (1,2,3):
    u,z=proj(c[i:i+1],pp[i:i+1],f,k,X); u=u[0]; print(i,u,z); im=cv2.imread(glob.glob(f'../photos/2026-12-26_zip/*20260722_{N[i]}*')[0]); r=320
    x,y=int(u[0]),int(max(r,u[1])); C=im[y-r:y+r,x-r:x+r]; C=cv2.resize(C,(960,960),interpolation=cv2.INTER_CUBIC) if C.size else np.zeros((960,960,3),np.uint8)
    for g in range(0,2*r,80): cv2.putText(C,str(x-r+g),(int(g*1.5),14),0,.45,(0,0,255),1); cv2.putText(C,str(y-r+g),(4,int(g*1.5)+5),0,.45,(0,0,255),1)
    cv2.imwrite(f'_nut{i}.png',C)
