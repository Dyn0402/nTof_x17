from capfit import *
for tag in ('skip','std'):
    cam=load(tag); A=edges(); x,r,y,t,D,a=fit(cam,A); 
    for i in range(4):
        o=[]
        for lo,hi in ((-57,-47),(-47,-37),(-37,-27),(-27,-17)):
            q=[D[(a==i)&(A[:,1]==z)&(y>lo)&(y<hi)] for z in (0,1)]; o.append(round(float(q[0].mean()+q[1].mean()),2) if min(map(len,q))>1 else None)
        v=[z for z in o if z]; print(tag,N[i],'left+right width mm by height',o,'mean',np.mean(v).round(2) if v else None)
