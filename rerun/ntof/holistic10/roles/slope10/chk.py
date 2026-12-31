from p1 import *
B=[0,20,45,60,80,100,150,250,900]
print('c2 hist',np.histogram(s.c2.abs(),B)[0]); print('ring selection count c1<20',len(s))
q=w[w.arm1.isin(list('ACD'))]; q=q[q.c1.abs()<20]; print('trigger tracks: ru1 quantiles',q.ru1.quantile([.05,.25,.5,.75,.95]).round(3).tolist(),'rh1',q.rh1.quantile([.05,.25,.5,.75,.95]).round(3).tolist())
print('c2 against ru2*dn2:'); x=s; print(np.corrcoef(x.c2.abs(),(x.ru2*x.dn2).abs())[0,1]); print(pd.DataFrame(dict(arm=x.arm2,c2=x.c2,ru=x.ru2*x.dn2,tl=x.tl2,cl=x.cl2,ul=x.ul2,p0x=x.p0_x2,p0z=x.p0_z2,dx=x.d_x2,dz=x.d_z2,h2=x.h2,rh=x.rh2)).head(12).round(2).to_string())
