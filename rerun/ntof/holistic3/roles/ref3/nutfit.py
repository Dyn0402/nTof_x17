from capfit import *
O=[(2,-10,[(580,130),(600,300),(622,480)]),(2,50,[(437,130),(468,350),(497,570)]),(2,110,[(250,150),(283,300),(320,500)]),
   (3,-10,[(685,200),(657,380),(635,510)]),(3,50,[(620,290),(590,450),(565,610)]),(3,110,[(433,300),(418,450),(403,600)]),(3,170,[(330,200),(325,350),(313,480)])]
o0={2:(673,762),3:(1528,978)}
for tag in ('skip','std'):
    c,pp,f,k=load(tag); a=[];uv=[];th=[]
    for i,t,p in O:
        for x,y in p: a.append(i);uv.append((o0[i][0]+x/1.5,o0[i][1]+y/1.5));th.append(t)
    a=np.array(a);uv=np.array(uv);th=np.radians(th); d=rays(c[a],pp[a],f,k,uv); o=c[a,3:]
    def geo(x):
        P=np.array([x[0],525,x[1]]); u=np.array([x[2],1,x[3]]); u/=np.linalg.norm(u); e1=np.array([1,-u[0]/u[1],0]);e1/=np.linalg.norm(e1); e2=np.cross(e1,u)
        q=P+x[5]/np.sqrt(3)*(np.cos(th+x[4])[:,None]*e1+np.sin(th+x[4])[:,None]*e2); n=np.cross(d,u); L=np.linalg.norm(n,axis=1); D=((q-o)*n).sum(1)/L; t=np.einsum('ni,ni->n',q-o,d); return D*f/t,t
    for use in ('both',2,3):
        m=np.ones(len(a),bool) if use=='both' else a==use
        s=least_squares(lambda x:np.r_[geo(x)[0][m],(x[4]/.5)],[0,65,0,0,0,24.],x_scale=[1,1,.02,.02,.02,1],loss='soft_l1')
        J=s.jac; cov=np.linalg.pinv(J.T@J); print(tag,use,'axis',s.x[:2].round(1),'slope',s.x[2:4].round(3),'phase',np.degrees(s.x[4]).round(1),'AF',s.x[5].round(2),'+-',np.sqrt(cov[5,5]).round(2),'(per px) rms',np.sqrt((geo(s.x)[0][m]**2).mean()).round(2),'depth',geo(s.x)[1].mean().round())
