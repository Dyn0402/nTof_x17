import numpy as np,sys,cv2,glob
sys.argv=['x']; from ba3 import *
Z='/media/ucla/work/ntof_pass2/holistic3/photos/2026-12-26_zip/'
b=np.load('ba_tight.npz'); c,f,k=b['c'],b['f'],b['k']
def ortho(i,y,s=0.4,R=320):
    im=cv2.imread(glob.glob(Z+f'*20260722_{N[i]}*')[0]); g=np.arange(-R,R,s); xx,zz=np.meshgrid(g,g)
    X=np.c_[xx.ravel(),np.full(xx.size,y),zz.ravel()]; p=proj(np.repeat(c[i:i+1],len(X),0),np.full(len(X),f[i]),k,X)[0].reshape(*xx.shape,2).astype(np.float32)
    return cv2.remap(im,p[...,0],p[...,1],cv2.INTER_AREA)
if __name__=='__main__':
    for y in (220,):
        L=[ortho(i,y) for i in (0,2,3)]
        for i,o in zip((0,2,3),L):
            for q in range(0,1600,125): cv2.putText(o,str(int(-320+q*.4)),(q,14),0,.45,(0,0,255),1); cv2.putText(o,str(int(-320+q*.4)),(0,q+5),0,.45,(0,0,255),1)
            cv2.imwrite(f'_ortho_{N[i]}_{y}.png',o)
