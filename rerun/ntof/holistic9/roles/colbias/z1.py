from b1 import *
from c1 import nohole,line
P=P[P.P.between(3,9)]; f=lambda z,u:line(z.x.to_numpy(float),z.y.to_numpy(float),cen(u.to_numpy(float)))
for a in 'ACD':
    d=data(a); d=nohole(d[d.E.between(3,9)],a); d=d.assign(u=d.x_local-L[a]*d.tanx,x=d.x_local,y=d.y_local); r={}
    p=P[P.a==a].assign(x=lambda z:z.xm,y=lambda z:z.ym); p=nohole(p,a,True); p['u']=p.xm-L[a]*p.tur
    dx=(lambda z:f(z,z.u)[0][1])
    S={'all, old beam':p,'light fibre':p[p.smp.str[:4]=='draw'],'heavy fibre':p[p.smp.isin(['A2_1','meas_1','meas_2'])],'pubd B2':p[p.smp.isin(['pubd_1','B2_1'])],'corrected beam':p.sample(len(p),replace=True,weights=p.wt.clip(0),random_state=1)}
    S={k:(dx(v),f(v,v.u)[1]) for k,v in S.items()}; 
    for n,k in(('|x|<60',lambda z:z.x.abs()<60),('y<-40',lambda z:z.y<-40),('y>-40',lambda z:z.y>-40),('E<5',lambda z:(z.E if 'E' in z else z.P)<5),('E>5',lambda z:(z.E if 'E' in z else z.P)>5)):
        s=f(p[k(p)],p[k(p)].u); q=f(d[k(d)],d[k(d)].u); r[n]='%.1f+-%.1f'%((q[0][1]-s[0][1])*L[a]/100,np.hypot(q[1],s[1])*L[a]/100)
    D_=dx(d); print(a,'data',round(D_,2),'| source farther than simulated, mm:',{k:'%.1f+-%.1f'%((D_-v)*L[a]/100,e*L[a]/100) for k,(v,e) in S.items()},r)
