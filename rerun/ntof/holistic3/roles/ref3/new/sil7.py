"""Silhouettes by colour threshold: length, widths/length profile. Scale free."""
import cv2,numpy as np,json
B={'0301_121418926':(1820,1480,350,640,62),'0511_174424572':(1450,1462,170,320,62),'0517_154341600':(2080,1230,150,360,75)}
def prof(m,flip=False):
    y,x=np.nonzero(m); p=np.c_[x,y].astype(float); c=p.mean(0); w,v=np.linalg.eigh(np.cov((p-c).T)); u=v[:,1]*(1 if v[1,1]<0 else -1)*(1); 
    if flip: u=-u
    n=np.array([-u[1],u[0]]); s=(p-c)@u; t=(p-c)@n; lo,hi=s.min(),s.max(); L=hi-lo+1; W=[]; C=[]
    for f in np.arange(.025,1,.05):
        q=t[abs(s-lo-f*L)<max(1,.006*L)]; W.append(np.ptp(q)+1); C.append((q.max()+q.min())/2)
    return L,np.array(W),np.array(C)
if __name__=='__main__':
    print('frac  ',np.arange(.025,1,.05).round(3).tolist()); ov=[]
    for k,(x,y,w,h,th) in B.items():
        im=cv2.imread(k+'.jpg')[y:y+h,x:x+w]; g=cv2.GaussianBlur(im,(0,0),1.5).max(2)
        for T in (th-8,th,th+10):
            m=(g<T).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((7,7))); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9))); n,l,st,_=cv2.connectedComponentsWithStats(m); j=1+st[1:,4].argmax(); m=(l==j).astype(np.uint8); cc,_=cv2.findContours(m,0,1); m=cv2.drawContours(m*0,[max(cc,key=len)],0,1,-1); L,W,C=prof(m); print(k,T,'L',round(L),'W/L*97',(W/L*97).round(1).tolist())
            if T==th: o=im.copy(); cv2.drawContours(o,cv2.findContours(m,0,1)[0],-1,(0,255,0),1); ov.append(cv2.copyMakeBorder(o,0,640-h,0,10,0))
    cv2.imwrite('_sil.png',np.hstack(ov))
