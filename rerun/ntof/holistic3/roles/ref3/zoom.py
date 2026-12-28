from ortho import *
def patch(i,y,x0,z0,w,n=480):
    im=cv2.imread(glob.glob(Z+f'*20260722_{N[i]}*')[0]); gx=x0+(np.arange(n)+.5)/n*w; gz=z0+(np.arange(n)+.5)/n*w; xx,zz=np.meshgrid(gx,gz)
    X=np.c_[xx.ravel(),np.full(xx.size,y),zz.ravel()]; p=proj(np.repeat(c[i:i+1],len(X),0),np.full(len(X),f[i]),k,X)[0].reshape(n,n,2).astype(np.float32)
    o=cv2.remap(im,p[...,0],p[...,1],cv2.INTER_CUBIC)
    for q in range(0,n,60): cv2.line(o,(q,0),(q,6),(0,0,255),1); cv2.line(o,(0,q),(6,q),(0,0,255),1); 
    for q in range(0,n,120): cv2.putText(o,f'{x0+q*w/n:.0f}',(q+2,18),0,.45,(255,255,0),1); cv2.putText(o,f'{z0+q*w/n:.0f}',(8,q+5),0,.45,(0,255,0),1)
    cv2.putText(o,N[i],(330,470),0,.5,(255,0,255),1); return o
if __name__=='__main__':
    W=60; C={'Al':(-250,200),'Ar':(195,195),'Dt':(205,-250),'Db':(210,205),'Cl':(-240,-280),'Cr':(230,-280),'Bt':(-270,-265),'Bb':(-265,190)}
    for grp in (['Al','Ar','Dt','Db'],['Cl','Cr','Bt','Bb']):
        rows=[np.hstack([patch(i,220,C[g][0],C[g][1],W) for i in (0,1,2,3)]) for g in grp]; cv2.imwrite('_z_'+grp[0]+'.png',np.vstack(rows))
